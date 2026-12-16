# Code writing style and restraint

These conventions optimize for reading a file start-to-finish and seeing the real
algorithm immediately — without wading through validation ceremony, narrating
comments, or unrelated churn.

---

## Cut the decision ceremony

The classic smell: a function with more lines validating inputs than computing.

```python
# Ceremony — restates errors the next line already raises:
def project_hidden(self, hidden: torch.Tensor | None) -> torch.Tensor:
    if hidden is None:
        raise ValueError("hidden must not be None")
    if not isinstance(hidden, torch.Tensor):
        raise TypeError(f"expected Tensor, got {type(hidden)}")
    if hidden.dim() != 3:
        raise ValueError(f"expected 3D tensor, got {hidden.dim()}D")
    return self.fc(hidden)

# Direct — the op fails loudly one line away with the actual shape/type:
def project_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.fc(hidden)
```

Rules of thumb:
- **Do not pre-check conditions that the next line crashes on.** Let PyTorch or
  Python raise the natural error at the failure site.
- **Do not normalize inputs only your own code produces.** If a helper is only
  called from two internal sites with a `list[int]`, do not accept
  `int | tuple | list | Tensor | None` "just in case".
- **Do not wrap code in `try/except` to catch-and-rethrow or log-and-continue.**
  Failing fast with an intact stack trace beats a degraded run every time.
- **Do not invent config dataclasses or wrappers for three scalars.** Pass the
  arguments directly.

The opposite applies where a mistake **does not crash** and instead produces a
plausible wrong number or a delayed hang — those sites earn loud, explicit
checks (see `references/silent-failures.md`).

---

## Comments are load-bearing or absent

A comment earns its line by stating something the code itself cannot express:

1. **Why the obvious alternative fails** — the highest-value comment shape is
   `"not X: X breaks because ..."`, placed anywhere a future reader might be
   tempted to "simplify" the code back into a bug.
2. **An external invariant or constraint** — tensor layout assumptions, upstream
   library quirks, reference paper constants, or why two distant places must
   agree.
3. **A compact ASCII diagram** — for attention masks, sequence packing, ring
   buffers, or sharding layouts where a diagram beats three paragraphs of prose.

```python
# Draft queries are the block only; keys are prefix + block. Bidirectional
# inside the block, causal nowhere else:
#
#             prefix K            block K
#           ┌─────────────────┬───────────┐
#   block Q │ 1 1 1 1 1 1 1 1 │ 1 1 1 1 1 │
#           │ 1 1 1 1 1 1 1 1 │ 1 1 1 1 1 │
#           └─────────────────┴───────────┘
```

```python
# Not gather(): distributed samplers pad the final batch, so raw gather
# silently duplicates tail samples and inflates eval metrics.
all_preds, all_targets = accelerator.gather_for_metrics((preds, targets))
```

Never write:
- **Narration of the next line** (`# compute loss`, `# step optimizer`).
- **PR-review prose** (`# preserves previous behavior`, `# fixed per review`).
  That context belongs in the commit message or PR thread; it rots the moment
  the change merges.
- **Commented-out old experiments.** Delete dead code; git holds the history.

---

## Keep configuration flat and knobs honest

- **A knob you are not sweeping is a constant.** If a published method fixes its
  loss weights to `0.1 * ce + 0.9 * l1 + conf_loss`, write the expression, not a
  nested `loss_weights:` dictionary. Promote a constant to a config key only
  when an experiment actually sweeps it.
- **Keep config keys flat.** A handful of scalars with defaults read at the use
  site beats nested option groups whose fields always travel together.
- **Separate experiment identity from invocation.** What the experiment *is*
  (model architecture, loss formulation, data mix, schedule) belongs in the
  config/recipe. How *this run* executes (resume path, worker count, job name,
  GPU selection) belongs on the CLI or launch script.

---

## Imports live in the branch that needs them

Variant-specific, subcommand-specific, or heavy optional dependencies belong
inside the branch or function that uses them, not at module top:

```python
if method == "dspark":
    from transformers import AutoConfig  # only this arm reads HF config
    ...
```

Two payoffs: the module stays importable when an optional package is absent, and
a reader sees immediately which code path actually depends on what.

---

## Minimal diffs and untouched neighbors

When implementing a feature, variant, or bugfix:

- **Do not rename, restyle, or "improve" adjacent code in passing.** Every line
  in your diff should serve the stated task.
- **Never drive-by edit a sibling experiment.** Existing baseline numbers were
  produced by those exact bytes; even a "harmless" cleanup reopens whether old
  and new runs are comparable and forces reviewers to re-audit untouched paths.
- If you discover a real bug in neighboring code while working on your task,
  handle it in a separate commit with its own justification.

---

## Uniform shapes keep code branch-free

Two small conventions remove large amounts of branching from loops and loggers:

- **Losses always return a `dict[str, Tensor]` containing `'loss'`.** A single-
  term loss returns `{"loss": val}`; a multi-term loss returns
  `{"loss": total, "loss_ce": ce, "loss_kl": kl}`. Training loops backprop
  `loss_dict["loss"]` and reduce/log the entire dict without ever checking how
  many terms exist.
- **Metrics accumulate then finalize (`add_batch` / `compute`).** Keeping state
  and computing at the end gives exact results for corpus-level metrics (F1,
  AUC, pass@k, exact match, token-weighted perplexity) and handles uneven batch
  sizes cleanly. Move buffered tensors off GPU (or accumulate scalar/sufficient
  statistics) and reset buffers inside `compute()` so epochs never bleed into
  one another.
