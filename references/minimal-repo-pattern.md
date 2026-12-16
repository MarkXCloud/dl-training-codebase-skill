# Minimal greenfield repo pattern (illustration)

One compact illustration of how these principles compose when starting a **small
standalone training repo from scratch**. Treat this as an example, not a
mandate: if you are working inside an existing trainer (Ray/FSDP/Megatron/HF),
follow the host repo's structure and apply `code-style.md`,
`abstraction-and-variants.md`, and `silent-failures.md` directly.

---

## 1. Executable Python config + attribute contract

For a small repo with 1–5 researchers who read the code, a plain `.py` config
constructing real objects removes registries, builders, and string dispatch:

```python
# configs/baseline.py
import torch
from models import MyModel
from losses import WeightedLoss
from data import MyDataset
from metrics import ExactMatch

run_name = "baseline_v1"
output_dir = "./runs/baseline_v1"

train_set = MyDataset(split="train")
eval_set = MyDataset(split="val")

model = MyModel(dim=512, num_layers=8)
loss_fn = WeightedLoss(aux_weight=0.1)

lr = 3e-4
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
iter_scheduler = torch.optim.lr_scheduler.LinearLR(
    optimizer, start_factor=0.01, total_iters=200
)
epoch_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=20, eta_min=1e-6
)

metric = ExactMatch()
monitor = "exact_match"     # must match a key returned by metric.compute()
higher_is_better = True
```

The launcher loads the file with `importlib` and reads the expected attributes
**in one block near the top** so missing names fail immediately before any GPU
work:

```python
model = cfg.model
loss_fn = cfg.loss_fn
train_set, eval_set = cfg.train_set, cfg.eval_set
optimizer = cfg.optimizer
iter_scheduler, epoch_scheduler = cfg.iter_scheduler, cfg.epoch_scheduler
metric = cfg.metric
```

Archive the experiment by copying the `.py` file verbatim into `output_dir`, and
log a separate flat dict of primitives (run name, lr, effective batch size,
seed, precision) to your tracker for filtering and comparison.

Keeping `iter_scheduler` (per-step warmup) and `epoch_scheduler` (per-epoch
decay) separate avoids faking step counts; either can be a no-op scheduler when
unused.

---

## 2. Linear training loop

Push rank-0 I/O (`print`, `log`, `save_state`, `save_best`) behind decorators or
helpers so the loop reads top-to-bottom like single-GPU code:

```python
for epoch in range(start_epoch, num_epochs):
    model.train()
    loss_fn.train()
    for batch in train_loader:
        with accelerator.accumulate(model):
            outputs = model(batch["inputs"])
            loss_dict = loss_fn(outputs, batch["targets"])
            accelerator.backward(loss_dict["loss"])
            optimizer.step()
            optimizer.zero_grad()
            iter_scheduler.step()
    epoch_scheduler.step()

    train_logs = {k: v.item() for k, v in reduce_dict(loss_dict).items()}

    model.eval()
    loss_fn.eval()
    with torch.no_grad():
        for batch in eval_loader:
            outputs = model(batch["inputs"])
            preds, targets = accelerator.gather_for_metrics((outputs, batch["targets"]))
            metric.add_batch(preds, targets)

    eval_logs = metric.compute()
    accelerator.log(
        {**eval_logs, **train_logs, "lr": optimizer.param_groups[0]["lr"]},
        step=epoch,
    )
    accelerator.save_state()                  # resumable state (unwrap=False)
    accelerator.save_best(eval_logs, model)   # exported weights (unwrap=True)
    accelerator.wait_for_everyone()
```

---

## 3. Uniform component shapes

- **Dataset owns its `collate_fn`** as a `@staticmethod`, because batching
  (padding, packing, ragged targets) is a property of what the samples are.
- **Loss is an `nn.Module` returning `{"loss": total, ...}`.** Calling
  `loss_fn.train()` / `loss_fn.eval()` supports stateful or train-only terms
  without special-casing, and adding auxiliary terms logs automatically.
- **Metric implements `add_batch(preds, targets)` and `compute() -> dict[str, float]`.**
  Buffer on CPU (or accumulate running statistics), return Python floats, and
  reset internal buffers at the end of `compute()`.
- **Extending any component** is three steps: add a file next to its siblings,
  export it, and import it in the config. No decorators, string names, or
  registries.
