---
name: dl-training-codebase
description: Build or extend a deep-learning training codebase that stays hackable — executable Python configs holding instantiated objects, duck-typed contracts instead of base classes, distributed complexity pushed out of the training loop, and subclass-and-vendor over wrapper layers. Use when scaffolding a new training repo, adding a dataset/loss/metric/scheduler to an existing one, designing a config system, wiring multi-GPU training, or reviewing training code for accidental framework-building. Also use when the user is frustrated that PyTorch Lightning / MMEngine / HuggingFace Trainer is "too hard to modify".
---

# Hackable deep-learning training codebases

Most training frameworks optimize for *not writing code*. This one optimizes for
*being able to change any line of code*. Every decision below trades some
convenience for the ability to open one file, read it top to bottom, and edit it.

Apply this when the user is building research code they will modify constantly —
not when they need a production training service that many teams configure
without reading.

## The one-paragraph version

The config is a Python file that constructs real objects. The launcher reads a
fixed list of attribute names off that file and runs a plain training loop.
Anything that needs to change upstream behavior subclasses it and copies what it
must. Distributed correctness lives in decorators and two aggregation calls, so
the training loop reads like single-GPU code. There is no registry, no builder,
no plugin system, and no abstract base class with more than two methods.

## 1. Config is executable Python holding instantiated objects

The config file is imported and executed. It assigns **already-constructed
objects**, not strings or dicts that describe objects.

```python
# configs/res50_cifar10.py
import timm, torch
from dataset import CIFAR10
from evaluation import Accuracy

num_classes = 10
model = timm.create_model('resnet50', pretrained=False, num_classes=num_classes)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.02)
metric = Accuracy(topk=(1, 5))
```

Load it with `importlib`, not `exec` and not `__import__`:

```python
def load_module(script_path):
    """Equivalent to `import <script_path>` for an arbitrary .py file."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("module_script", script_path)
    module_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module_script)
    return module_script
```

Why this and not YAML + a registry: the config gets IDE autocomplete and
go-to-definition, arbitrary Python (loops, conditionals, `lambda` transforms,
computed values), and zero glue code between "config says ResNet50" and "a
ResNet50 exists". A new component needs no registration step — you import it.

The cost, which you must accept knowingly: the config is not serializable, not
sendable over a wire, not diffable as data, and not safe to accept from an
untrusted source. Archive it by **copying the file itself** into the run
directory. If the user needs machine-generated or remotely-submitted configs,
this pattern is the wrong choice — say so instead of bolting a serializer on.

## 2. The contract is a list of attribute names, not a base class

The launcher pulls what it needs by name. That name list *is* the interface:

```python
model            = module_loader.model
loss_fn          = module_loader.loss_fn
train_set        = module_loader.train_set
test_set         = module_loader.test_set
optimizer        = module_loader.optimizer
iter_scheduler   = module_loader.iter_scheduler
epoch_scheduler  = module_loader.epoch_scheduler
metric           = module_loader.metric
saver_config     = module_loader.saver_config
```

Write that list down in the README. Nothing enforces it, and nothing should —
a `KeyError`-shaped `AttributeError` at startup is a fine error message, and it
costs zero abstraction. See `references/config-contract.md`.

## 3. Split config vs. CLI by "what to run" vs. "how to run"

- **Config** — what the experiment *is*: model, dataset, augmentation, loss,
  learning rate, schedule, metric, monitored quantity. Changing these makes it a
  different experiment, so they belong in the archived file.
- **CLI** — how this invocation runs: `epoch`, `batch_per_gpu`, `num_workers`,
  `seed`, `resume`, `--wandb`, `--tb`. Changing these does not change what is
  being measured.

Use `fire.Fire()` so a function signature becomes the CLI directly. Do not write
`argparse` boilerplate that duplicates the signature:

```python
def train(config: str, epoch=24, seed=3407, batch_per_gpu=64,
          num_workers=4, grad_step=1, wandb=False, tb=False, resume=''):
    ...
```

`template train configs/res50_cifar10.py --epoch 100 --wandb` just works.

## 4. Loss functions return a dict that always contains `loss`

```python
class ClsCrossEntropy(nn.CrossEntropyLoss):
    name = 'CrossEntropy'

    def forward(self, input: Tensor, target: Tensor) -> dict:
        return dict(loss=F.cross_entropy(input, target, weight=self.weight, ...))
```

Two rules, both load-bearing:

- **Subclass the framework's loss, don't wrap it.** You inherit `reduction`,
  `weight`, `.train()`/`.eval()`, and device movement for free.
- **Always a dict, even for a single term.** The training loop backprops
  `loss_dict['loss']` and logs the whole dict. A three-term loss then needs
  *zero* changes to the loop — it just returns
  `dict(loss=..., loss_cls=..., loss_box=...)`.

## 5. Metrics accumulate then compute; they never reduce per batch

```python
class _Evaluator(metaclass=ABCMeta):
    @abstractmethod
    def add_batch(self, pred, label): ...
    @abstractmethod
    def compute(self): ...
```

`add_batch` buffers to CPU; `compute` produces a `dict` of named scalars and
**resets the buffers**. This is the only correct shape for metrics that are not
averages of per-batch values (mAP, AUC, top-k over the full set) and it costs
nothing for the ones that are.

The returned keys are how the saver identifies the monitored metric
(`monitor='accuracy@top1'`), so name them stably.

## 6. Push distributed complexity out of the training loop

The loop should read like single-GPU code. Achieve that with three mechanisms:

**Rank-0 gating by decorator, at the definition site.**

```python
class MainConsole(Console):
    @state.on_main_process
    def print(self, *args, **kwargs): super().print(*args, **kwargs)

    @state.on_main_process
    def log(self, *args, **kwargs): ...
```

Now every call site is rank-safe. Same for `save_state` and `save_best_model`.

**A shared-`__dict__` singleton** so any module can construct the console and
get the same object without passing it around:

```python
_singleton_dict = dict()

class MainConsole(Console):
    _single_dict = _singleton_dict
    def __init__(self, *args, **kwargs):
        self.__dict__ = self._single_dict
        if not self.initialized:
            super().__init__(*args, **kwargs)

    @property
    def initialized(self):
        return self._single_dict != {}
```

**Exactly two aggregation points**, both explicit:

```python
all_outputs, all_label = accelerator.gather_for_metrics((outputs, label))  # eval
train_loss_dict = reduce(loss_dict)                                        # loss
```

`gather_for_metrics` — not plain `gather` — because it drops the padding samples
the distributed sampler added, which otherwise silently inflates your metrics.

## 7. Subclass and vendor rather than wrap

When you need different behavior from a library class, subclass it and override
the method. When the method is 80 lines and you need to change line 40, **copy
the 80 lines in and change line 40** — with a comment saying where it came from.

```python
class SimplerAccelerator(Accelerator):
    def backward(self, loss, **kwargs):
        ...  # copied from accelerate, plus:
        if self.gradient_state.sync_gradients and self.grad_clipper is not None:
            self.unscale_gradients()
            self.grad_clipper.clip()
```

This is the whole point of the codebase and it runs against the instinct to
avoid duplication. A wrapper layer that intercepts and re-dispatches is *harder*
to read and debug than a copied method, and it breaks in confusing ways when the
upstream class changes. A copied method breaks loudly, in one place, at the
version bump.

Pin the upstream version when you vendor. Note the source in a comment.

## 8. Run artifacts: one timestamped directory, config copied in

```
{project_dir}/{config_stem}/{YYYYmmdd_HH_MM_SS}/
    res50_cifar10.py        # the exact config, copied
    checkpoints/
        checkpoint_0/ ...   # rotated, keep last `total_limit`
    best.pt                 # updated when `monitor` improves
    result.json
```

The saver takes `monitor` (a key from `metric.compute()`) and `higher_is_better`
so "best" is explicit rather than assumed. Resume reads the epoch back out of
the checkpoint directory name.

## Anti-patterns — do not do these

These are the defaults you will drift toward. Each one destroys a specific
property above.

- **Do not add a registry, builder, or `build_from_cfg` layer.** If the config
  can `import` and call the constructor, a registry is pure indirection. This is
  the single most common way this architecture gets ruined.
- **Do not turn the config into a dict of strings** so it can be YAML/JSON
  "later". You lose every benefit of §1 and gain a resolver to maintain.
- **Do not write `if rank == 0` / `if accelerator.is_main_process` inside the
  training loop.** Push it to a decorator on the function being called.
- **Do not use plain `gather` for evaluation.** Use `gather_for_metrics`.
- **Do not write an ABC with more than two abstract methods.** An ABC declares a
  protocol. If you want to share implementation, write a plain function. If your
  base class has `setup`/`before_epoch`/`after_epoch`/`before_step`/... you have
  built a hook framework, which is the thing this design exists to avoid.
- **Do not have losses return a bare tensor.** Always the dict of §4.
- **Do not extract a wrapper/adapter layer to avoid copying code.** Copy it. §7.
- **Do not add a `Trainer` class.** The training loop is 25 lines in a plain
  function. A `Trainer` with overridable methods reintroduces exactly the
  "can't step into it to insert a change" problem.
- **Do not silently reduce metrics per batch and average.** §5.
- **Do not put `epoch`/`batch_size`/`num_workers` in the config file**, or
  model/augmentation choices in the CLI. §3.
- **Do not add a plugin/hook/callback system** because a future task "might need
  it". The extension mechanism is: write a Python file, import it in your config.

## Reference files

- `references/config-contract.md` — the full attribute contract and a complete
  annotated config.
- `references/extending.md` — step-by-step for adding a dataset, loss, metric,
  scheduler, gradient clipper, or tracker.
- `references/distributed.md` — rank-0 gating, gathering, checkpointing, seeding,
  and the mistakes that corrupt metrics silently.
- `references/tradeoffs.md` — what each decision costs and when to choose
  differently.
