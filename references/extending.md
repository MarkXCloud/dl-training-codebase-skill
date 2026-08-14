# Extending the codebase

Worked examples, not specifications. Take the shape and the reasoning; match the
surrounding code's actual conventions.

The extension mechanism, for every component type, is the same three steps:

1. Write a Python file next to its siblings.
2. Export it from that package's `__init__.py`.
3. Import it in your config and assign it to the contract attribute.

There is no registration, no decorator, no entry point, no string name. If you
find yourself adding one, re-read the smells in `SKILL.md`.

Adding one component is one file and one config line. Resist the pull to also
introduce a base class for it, refactor its existing siblings into a common
shape, or generalize it for a second case nobody has asked for.

---

## Add a dataset

Subclass the upstream dataset when one exists — you keep its download and
caching logic and only change what you need. The dataset owns its `collate_fn`
as a `@staticmethod`, because how to batch samples is a property of what the
samples *are*.

```python
# dataset/CIFAR10.py
import torch, torchvision
from typing import Tuple, Any, List

__all__ = ['CIFAR10']

class CIFAR10(torchvision.datasets.CIFAR10):
    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        """CIFAR10 adapted to albumentations' keyword-call transform API."""
        image, target = self.data[index], self.targets[index]
        if self.transform is not None:
            image = self.transform(image=image)['image']   # not transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return image, target

    @staticmethod
    def collate_fn(batch: List[Tuple]):
        batch = list(zip(*batch))
        return torch.stack(batch[0]), torch.stack(batch[1])
```

For nested or ragged targets (detection boxes, variable-length sequences), the
`collate_fn` is where that lives — return a tuple/list/dict of whatever shape
the model's `forward` accepts. The training loop only ever does `for x, y in
loader: model(x)`, so any structure works as long as the model agrees.

Note the `transform(image=...)` keyword call: albumentations pipelines are
keyword-called and return a dict. This is the only reason the subclass exists.

---

## Add a loss

Subclass the PyTorch loss, set `name`, return a dict.

```python
# modelings/losses/ClsLoss.py
class ClsBCEWithLogits(nn.BCEWithLogitsLoss):
    name = 'BCEWithLogits'

    def forward(self, input: Tensor, target: Tensor) -> dict:
        return dict(loss=F.binary_cross_entropy_with_logits(
            input, target, self.weight, pos_weight=self.pos_weight,
            reduction=self.reduction))
```

Multi-term losses need no change anywhere else — the loop backprops
`loss_dict['loss']` and logs the whole dict:

```python
class DetectionLoss(nn.Module):
    name = 'DetectionLoss'

    def forward(self, outputs, targets) -> dict:
        l_cls = ...
        l_box = ...
        return dict(loss=l_cls + 5.0 * l_box, loss_cls=l_cls, loss_box=l_box)
```

`loss_cls` and `loss_box` now appear in W&B automatically, because
`reduce(loss_dict)` reduces every key.

The loss is an `nn.Module` and the loop calls `loss_fn.train()` /
`loss_fn.eval()` — so a loss with buffers, EMA state, or train-only terms works
without special-casing.

---

## Add a metric

```python
# evaluation/accuracy.py
class Accuracy(_Evaluator):
    def __init__(self, topk=(1,)):
        self._buffer_pred, self._buffer_label = [], []
        self.topk = topk

    def add_batch(self, pred, label) -> None:
        self._buffer_pred.append(pred.cpu())      # .cpu() — do not hold GPU memory
        self._buffer_label.append(label.cpu())

    @torch.no_grad()
    def compute(self) -> dict:
        pred = torch.cat(self._buffer_pred, dim=0)
        label = torch.cat(self._buffer_label, dim=0)
        assert len(pred) == len(label), \
            f"nums of data mismatch, pred has length {len(pred)} while label has length {len(label)}"

        maxk = max(self.topk)
        _, pred = pred.topk(maxk, 1, True, True)
        correct = pred.t().eq(label.view(1, -1).expand_as(pred.t()))
        num = label.shape[0]

        res = {f"accuracy@top{k}": correct[:k].float().sum().div_(num).item()
               for k in self.topk}
        self._buffer_pred, self._buffer_label = [], []   # reset — required
        return res
```

Four requirements:

- `add_batch` moves tensors to CPU. Buffering a full epoch of GPU tensors OOMs.
- `compute` **resets the buffers**. Forgetting this makes every epoch include all
  previous epochs and produces a metric curve that mysteriously flattens.
- Returned values are Python floats, not tensors — they go straight into
  `json.dump` and the tracker.
- Key names are stable and match `saver_config.monitor`.

`add_batch` receives *already-gathered* tensors from all ranks; see
`references/distributed.md`.

---

## Add a scheduler

Most of the time you do not need a file — compose PyTorch's schedulers directly
in the config. Write a class only when the composition repeats:

```python
# optim/scheduler/WarmUpCosineDecay.py
class WarmUpCosineDecay(torch.optim.lr_scheduler.SequentialLR):
    def __init__(self, optimizer, start_factor: float, warmup_iter: int, T_max: int):
        super().__init__(
            optimizer=optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=start_factor,
                                                  total_iters=warmup_iter),
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                           T_max=T_max - warmup_iter),
            ],
            milestones=[warmup_iter])
```

Assign it to `iter_scheduler` or `epoch_scheduler` depending on its step
frequency, and remember `epoch_scheduler.step_with_optimizer = False`.

---

## Add a gradient clipper

Two abstract methods, one of which is `__repr__` — because the clipper's repr is
what gets logged into the tracker config, so a self-describing object beats
threading its parameters through the launcher.

```python
class GradClipper(metaclass=ABCMeta):
    @abstractmethod
    def clip(self, *args, **kwargs): ...
    @abstractmethod
    def __repr__(self): ...

class NormClipper(GradClipper):
    def __init__(self, parameters, max_norm, norm_type):
        self.parameters, self.max_norm, self.norm_type = parameters, max_norm, norm_type

    def clip(self):
        return torch.nn.utils.clip_grad_norm_(self.parameters, self.max_norm,
                                              norm_type=self.norm_type)

    def __repr__(self):
        return f"Gradient clip by {self.norm_type}-norm, max norm: {self.max_norm}"
```

Clipping is applied inside the accelerator's `backward`, after
`unscale_gradients()` and only when gradients actually sync:

```python
if self.gradient_state.sync_gradients and self.grad_clipper is not None:
    self.unscale_gradients()
    self.grad_clipper.clip()
```

Both conditions matter. Clipping scaled gradients under AMP clips the wrong
magnitude; clipping on non-sync steps under gradient accumulation clips partial
gradients.

---

## Add a tracker

Implement the `accelerate` `GeneralTracker` protocol and pass the instance in
`log_with=`. This one prints a table per epoch and dumps a JSON at the end:

```python
class SysTracker(GeneralTracker):
    name = "sys"
    requires_logging_directory = False
    main_process_only = True
    _buffer = []

    @on_main_process
    def __init__(self, logdir: Path):
        super().__init__()
        self.logdir = logdir

    @property
    def tracker(self):
        return SysTracker._buffer

    @on_main_process
    def store_init_configuration(self, values: dict): ...

    @on_main_process
    def log(self, values: dict, step: Optional[int] = None):
        table = Table(*[Column(header=k, justify='center', header_style="bold magenta")
                        for k in values.keys()], title="Metrics")
        table.add_row(*[f"{v:.6f}" for v in values.values()], style='cyan')
        console.print(table, justify="center")
        values.update({'step': step})
        SysTracker._buffer.append(values)

    @on_main_process
    def finish(self):
        with open(self.logdir / 'result.json', "w") as f:
            json.dump(SysTracker._buffer, f)
```

Because `log` receives whatever dict you pass to `accelerator.log`, everything
must be JSON-serializable and format-able as a float. When building the *init*
config dict, coerce paths and objects to strings (`{k: str(v) for k, v in ...}`)
— non-serializable values in the tracker config are a common startup crash.

Create the log directory before the tracker writes to it.

---

## Add a subcommand

Write a function in the launcher and add it to `__all__`. `fire` exposes it
automatically; parameters become flags with the defaults you wrote.

```python
__all__ = ['train', 'val', 'predict', 'info', 'hyper_search']

@torch.no_grad()
def val(config: str, load_from: str, seed=3407, batch_per_gpu=64, num_workers=4):
    ...
```

Import heavy or optional dependencies **inside** the function
(`optuna`, `torchinfo`, `ptflops`, `cv2`), so a missing optional package does not
break `train`.

For evaluation-only commands also set:

```python
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
```

(training uses `benchmark = True` instead — determinism matters more than
throughput when you are reporting a number).
