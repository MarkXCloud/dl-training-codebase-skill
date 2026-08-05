# Distributed training without polluting the training loop

The goal: the training loop is readable as single-GPU code, and every
distributed concern lives somewhere a reader can find on purpose.

## The whole training loop

```python
for e in range(start_epoch, epoch):
    model.train()
    loss_fn.train()
    for x, y in track(train_loader, description=f'Train epoch {e}',
                      disable=not accelerator.is_local_main_process):
        with accelerator.accumulate(model):
            outputs = model(x)
            loss_dict = loss_fn(outputs, y)
            accelerator.backward(loss_dict['loss'])
            optimizer.step()
            optimizer.zero_grad()
            iter_scheduler.step()
    epoch_scheduler.step()

    train_loss_dict = reduce(loss_dict)
    train_loss_dict = {k: v.item() for k, v in train_loss_dict.items()}

    model.eval()
    loss_fn.eval()
    with torch.no_grad():
        for x, label in track(test_loader, description=f'Test epoch {e}',
                              disable=not accelerator.is_local_main_process):
            outputs = model(x)
            all_outputs, all_label = accelerator.gather_for_metrics((outputs, label))
            metric.add_batch(pred=all_outputs, label=all_label)

    metrics = metric.compute()
    accelerator.log(dict(**metrics, **train_loss_dict,
                         learning_rate=optimizer.optimizer.param_groups[0]['lr']), step=e)
    accelerator.save_state()
    accelerator.save_best_model(metrics, model)
    accelerator.wait_for_everyone()
```

There is exactly one `is_local_main_process` in it, and only to silence duplicate
progress bars. No `if rank == 0`. No `sampler.set_epoch(e)`. No `.module`
unwrapping. Those are handled below.

## Rank-0 gating belongs at the definition site

Decorate the method, not the call:

```python
class MainConsole(Console):
    @state.on_main_process
    def print(self, *args, **kwargs): super().print(*args, **kwargs)

    @state.on_main_process
    def rule(self, *args, **kwargs): super().rule(*args, **kwargs)
```

For methods on the `Accelerator` subclass itself, `PartialState().on_main_process`
needs a small adapter, because the decorator runs at class-definition time when
there is no instance yet:

```python
def on_main_process(self, function=None):
    if function is None:
        if "Accelerator." in self.__qualname__:
            function = self
        else:
            raise ValueError("...must be called with a function on an instantiated Accelerator")

    def _inner(*args, **kwargs):
        return PartialState().on_main_process(function)(*args, **kwargs)
    return _inner

@on_main_process
def save_state(self, output_dir=Path(''), **kwargs): ...

@on_main_process
def save_best_model(self, metric, model): ...
```

The payoff: `console.log(...)` and `accelerator.save_state()` are safe from
anywhere, including inside library code you did not write.

## The console singleton

Every module does `console = MainConsole(color_system='auto', ...)` at import
time and they all share one object, via a shared `__dict__` (the Borg pattern):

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

Why not a module-level global: with a global, import order determines
configuration and a second `Console` created anywhere fights the first over
terminal control (progress bars, live regions). Sharing `__dict__` means late
constructors are no-ops and every module can write the same natural
construction line.

## Gathering: `gather_for_metrics`, never `gather`

```python
all_outputs, all_label = accelerator.gather_for_metrics((outputs, label))
metric.add_batch(pred=all_outputs, label=all_label)
```

The distributed sampler pads the last batch so every rank gets the same count.
Plain `gather` returns those duplicated samples and your accuracy is computed
over a dataset slightly larger than the real one — no error, no warning, just a
wrong number that stays wrong across every run. `gather_for_metrics` truncates
the padding.

Gather **before** `add_batch`, so the metric only ever sees the complete set and
knows nothing about distribution.

## Reducing losses

```python
train_loss_dict = reduce(loss_dict)                        # mean across ranks
train_loss_dict = {k: v.item() for k, v in train_loss_dict.items()}
```

`reduce` handles the whole dict, which is the second payoff of "losses return
dicts": adding a loss term adds it to the logs with no code change.

Note this reduces the *last* batch's loss, not an epoch average. If you need a
true epoch mean, accumulate a running sum inside the loop and reduce that —
don't reduce per step, which adds a collective to every iteration.

## Gradient accumulation and clipping

`with accelerator.accumulate(model):` handles the no-sync context and the step
skipping. Inside `backward`, scale the loss and clip only on sync steps:

```python
if self.distributed_type != DistributedType.DEEPSPEED:
    loss = loss / self.gradient_accumulation_steps
...
if self.gradient_state.sync_gradients and self.grad_clipper is not None:
    self.unscale_gradients()
    self.grad_clipper.clip()
```

DeepSpeed already divides by the accumulation steps in its own `backward`, so
dividing again halves your effective learning rate in a way that is very hard to
notice. Under AMP, clipping without `unscale_gradients()` first clips the scaled
gradient — the clip threshold then means nothing.

## Checkpointing

Saving runs on rank 0 only (via the decorator), rotates by count, and names
directories so the epoch can be recovered:

```python
output_dir = self.project_dir / "checkpoints"
folders = [output_dir / f for f in output_dir.iterdir()]
if total_limit is not None and len(folders) + 1 > total_limit:
    def _inner(folder: Path):
        return list(map(int, re.findall(r"[\/]?([0-9]+)(?=[^\/]*$)", folder.name)))[0]
    folders.sort(key=_inner)          # numeric sort — "checkpoint_10" < "checkpoint_9" lexically
    for folder in folders[: len(folders) + 1 - total_limit]:
        shutil.rmtree(folder)
output_dir = output_dir / f"checkpoint_{self.save_iteration}"
```

Sorting checkpoint directories lexically is a real bug: it deletes
`checkpoint_10` before `checkpoint_9`. Extract the integer and sort on that.

A checkpoint saves model weights, optimizer, schedulers, the AMP `GradScaler`,
and the RNG state of **every** process:

```python
states["random_state"]        = random.getstate()
states["numpy_random_seed"]   = np.random.get_state()
states["torch_manual_seed"]   = torch.get_rng_state()
states["torch_cuda_manual_seed"] = torch.cuda.get_rng_state_all()
torch.save(states, output_dir / f"{RNG_STATE_NAME}_{process_index}.pkl")
```

RNG state is per-process and must be saved per-process, or a resumed run repeats
the same augmentation stream on every rank.

## Best-model saving

Separate from checkpointing: a checkpoint resumes training, `best.pt` is what you
ship. It stores an **unwrapped** `state_dict`, so it loads into a bare model with
no DDP prefix:

```python
@on_main_process
def save_best_model(self, metric, model):
    metric = metric[self.monitor]
    condition = metric > self._metric if self.hib else metric < self._metric
    if condition:
        self._metric = metric
        state_dict = self.get_state_dict(model, unwrap=True)   # unwrap=True
        torch.save(state_dict, f=self.BEST_WEIGHTS)
```

Checkpoints use `unwrap=False` (they are resumed into the same distributed
setup); `best.pt` uses `unwrap=True`. Mixing these up produces `module.`-prefixed
keys that fail to load in `val` and `predict`.

Initialize `self._metric` to `-1` when higher-is-better and a large value when
lower-is-better, so epoch 0 always saves.

## Seeding

```python
set_seed(seed, device_specific=True)
```

`device_specific=True` offsets the seed by rank. Identical seeds across ranks
means every GPU draws the same augmentations, which quietly reduces your
effective data diversity by a factor of `num_processes`.

## Directory creation

Create the run directory on rank 0 *before* anything writes to it — the tracker,
the config copy, and the checkpoint saver all assume it exists:

```python
if self.is_local_main_process:
    saver_config.project_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(src=config, dst=saver_config.project_dir)
```

## Launching

The CLI is a shim over `accelerate launch` — reuse its parser instead of writing
your own distributed launcher:

```python
def main():
    parser = launch_command_parser()
    args = parser.parse_args()
    if args.gpu_ids:
        args.num_processes = len(args.gpu_ids.split(','))
    args.module = True
    args.training_script_args.insert(0, args.training_script)
    args.training_script = "template.main"
    launch_command(args)
```

Every `accelerate launch` flag (`--multi_gpu`, `--mixed_precision`,
`--dynamo_backend`, `--num_processes`) works for free, and the first positional
argument is re-inserted as the config path for `fire` to consume.

Deriving `num_processes` from `--gpu_ids` is a small convenience worth copying:
`--gpu_ids 0,1,3` alone would otherwise still launch one process.
