# The config contract

The launcher reads a fixed set of attribute names off the executed config
module. That name list is the entire interface between "an experiment" and "the
training code". Nothing validates it — a missing attribute raises
`AttributeError` at startup, before any GPU work, which is a good enough error.

## Required attributes

| Attribute | Type | Used for |
|---|---|---|
| `model` | `nn.Module` | passed to `accelerator.prepare` |
| `loss_fn` | `nn.Module` returning `dict` | must contain key `loss`; must have `.name` |
| `train_set` | `Dataset` with `.collate_fn` | training dataloader |
| `test_set` | `Dataset` with `.collate_fn` | eval dataloader |
| `optimizer` | `torch.optim.Optimizer` | stepped every iteration |
| `iter_scheduler` | LR scheduler | stepped every **iteration** |
| `epoch_scheduler` | LR scheduler | stepped every **epoch** |
| `metric` | `_Evaluator` | `add_batch` / `compute` |
| `saver_config` | `SaverConfiguration` | run dir, rotation, best-model rule |
| `lr` | `float` | logged only (the optimizer already holds it) |
| `grad_clipper` | `GradClipper` or `None` | applied inside `backward` |
| `wandb_log_name` | `str` | tracker project name |

## Attributes required by specific subcommands

| Attribute | Needed by |
|---|---|
| `img_size` | `info` (MACs/params), `predict` (preprocessing) |
| `classes` | `predict` (index → label name) |
| `num_classes` | conventionally used *within* the config; not read by the launcher |

## Two schedulers, on purpose

Warmup is naturally per-iteration; decay is naturally per-epoch. Rather than
force both into one object with a fake step count, the contract takes two and
steps each at its own frequency. Either can be a no-op:

```python
iter_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=0)
```

Under `accelerate`, a prepared scheduler steps `num_processes` times per
`.step()` call to stay consistent with the effective batch size. For the
epoch-level scheduler that is wrong, so the launcher disables it after prepare:

```python
epoch_scheduler.step_with_optimizer = False
```

This is exactly the kind of one-line correction that a wrapper framework makes
unreachable.

## Complete annotated config

```python
import torch
import torch.nn.functional as F
import timm
import torchvision.transforms as T
import albumentations as A
from albumentations.pytorch import ToTensorV2

from dataset import CIFAR10
from modelings.losses import ClsBCEWithLogits
from evaluation import Accuracy
from template.util.custom_accelerator import SaverConfiguration

# --- tracker -----------------------------------------------------------------
wandb_log_name = "example_project"

# --- shapes and classes ------------------------------------------------------
img_size = (3, 256, 256)          # (C, H, W); `info` and `predict` read this
num_classes = 10
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog',
           'frog', 'horse', 'ship', 'truck')

# --- data --------------------------------------------------------------------
# `transform` is an albumentations pipeline (keyword-called: transform(image=img)).
# `target_transform` is an ordinary callable chain — plain lambdas are fine here,
# which is one of the concrete payoffs of a Python config.
train_set = CIFAR10(
    root='/data/wangzili',
    train=True,
    transform=A.Compose([
        A.Resize(img_size[-2], img_size[-1]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=20, p=0.2),
        ToTensorV2()]),
    # LongTensor -> one-hot (1, C) -> (C,), to match a BCE-style loss
    target_transform=T.Compose([
        lambda x: torch.LongTensor([x]),
        lambda x: F.one_hot(x, num_classes).squeeze(0).to(torch.float32)]),
)

test_set = CIFAR10(
    root='/data/wangzili',
    train=False,
    transform=A.Compose([
        A.Resize(img_size[-2], img_size[-1]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()]),
    target_transform=lambda x: torch.tensor(x),   # metric wants class indices
)

# --- model / loss ------------------------------------------------------------
model = timm.create_model(model_name='resnet50', pretrained=False,
                          num_classes=num_classes)
loss_fn = ClsBCEWithLogits()

# --- optimization ------------------------------------------------------------
lr = 5e-3
optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr, weight_decay=0.02)

iter_scheduler = torch.optim.lr_scheduler.LinearLR(
    optimizer=optimizer, start_factor=0.01, total_iters=0)

epoch_scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer=optimizer,
    schedulers=[
        torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, total_iters=5),
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, eta_min=1e-7, T_max=295),
    ],
    milestones=[5])

grad_clipper = None

# --- evaluation --------------------------------------------------------------
metric = Accuracy(topk=(1, 5))

# --- saving ------------------------------------------------------------------
saver_config = SaverConfiguration(
    automatic_checkpoint_naming=True,
    total_limit=3,                  # keep the 3 most recent checkpoints
    higher_is_better=True,
    monitor='accuracy@top1',        # must be a key returned by metric.compute()
    project_dir='/data/wangzili/runs',
)
```

## Two consistency rules that bite

1. **`monitor` must be a key that `metric.compute()` actually returns.** There is
   no validation; a typo means "best model" is never saved, or a `KeyError` at
   the end of epoch 0. Grep the metric's return dict when you change either.
2. **`target_transform` must match what the loss and the metric each expect.**
   In the example above, training targets are one-hot floats (for BCE) but test
   targets are integer indices (for top-k accuracy). Getting this wrong produces
   a plausible-looking number rather than an error.

## Config archiving

Do not serialize the config. Copy the file:

```python
shutil.copy(src=config, dst=saver_config.project_dir)
```

For the tracker (W&B/TensorBoard), build a *separate* flat dict of primitives —
model name, optimizer defaults, effective batch size, distributed type, mixed
precision, seed. That dict is for searching and comparing runs. The copied `.py`
is the source of truth for reproducing one.
