# Research variants and experiment arms

How to host several concurrent experiments — rival methods, ablation arms, a
baseline — in one codebase without it rotting. The failure mode here is not
framework bloat; it is switch matrices, drifting baselines, and guard ceremony.
Distilled from co-training speculative-decoding draft models (EAGLE-3, DFlash,
DSpark) inside a large RL trainer, where every rule below was learned by
violating it first.

Everything here is principle 7 of `SKILL.md`, developed with worked examples.

---

## The structure is fixed; a variant is a new file

A config switch looks free: `use_confidence_head: true` and both behaviors
coexist. But every line downstream of the switch now has two states, and the
next switch makes it four. The combinations are never all tested, the dead
setting never gets deleted because "someone might compare against it", and six
months later nobody can say which paths still work.

So: the code has exactly one shape — the shape of the experiment actually being
run.

- A knob you are not sweeping is a constant. The official DSpark loss fixes its
  three term weights; we wrote `0.1 * ce + 0.9 * l1 + conf_loss`, not a
  `loss_weights:` dict. When a weight becomes the thing under study, *that*
  experiment adds the knob.
- A mechanism you decided against is deleted, not parked behind a default-off
  flag. Record what was removed and why in the commit message; git can revive
  it if the decision reverses. A trainable-mask variant we cut survives as one
  commit, not as `if self.trainable_mask:` threaded through forward.
- Config stays flat. A handful of scalars as flat keys with defaults read at
  the use site — no nested option groups for values that always travel
  together anyway.

The test: if two settings of a flag mean "the old experiment" and "the new
one", it is not a flag. It is two experiments, and the new one is a new file.

## The second variant subclasses the first

The first implementation stays a complete, single-file, top-to-bottom readable
whole. The second variant *is* a diff against it:

```python
# dflash.py — the complete implementation: block attention, slot weighting,
# loss, weight-mapping entry points. Readable start to finish.
class DFlashDraft(nn.Module):
    ...

# dspark.py — everything DSpark shares with DFlash is inherited; the file
# contains only what makes DSpark DSpark.
from .dflash import DFlashDraft

class DSparkDraft(DFlashDraft):
    def build_head(self):   # adds the confidence head
        ...
    def loss(self, ...):    # the official three-term loss
        ...
```

What we did first, and reverted: extracting a shared `block_draft.py` base for
the two of them. Both files became fragments readable only against an
abstraction invented yesterday, and every base edit required re-verifying both
variants. The base was deleted within days; the subclass layout shipped.

Extract shared machinery when the *third* variant arrives and the sharing is
proven by three real cases — the rule of three, inside your own repo this time.

## Don't touch the neighbor

Adding variant B leaves variant A byte-identical. Not renamed, not
"consistently" restyled, not improved in passing. Two reasons, both hard:

- A's published numbers were produced by A's current bytes. Any edit — however
  obviously harmless — reopens the question of whether old and new runs are
  comparable.
- The review scope should be your file. A diff that touches three variants to
  add one forces the reviewer to re-derive the other two.

If you find a real bug in A while writing B, that is a separate commit with its
own justification and its own re-run of A. Never a drive-by.

## One recipe + one launch script per arm

Each experiment arm is a pair of small files: a frozen recipe (what the arm
*is*) and a launch script (how to run it, plus the overrides that define the
arm relative to the shared base config).

```sh
# run_dspark.sh — the arm is legible on one screen
PP_SIZE=${PP_SIZE:-1}          # swept knob: env var, not a recipe edit
uv run train.py --config recipes/draft_dspark.yaml \
    policy.model.pipeline_parallel_size=${PP_SIZE}
```

- The recipe is frozen once results exist. Sweeps happen through the script's
  env vars / CLI overrides; the recipe another arm inherits is never mutated.
- Two arms differ by `diff run_a.sh run_b.sh` plus `diff recipe_a recipe_b` —
  a comparison you can paste into the paper. No oral tradition of which flags
  were set.
- This is the config-vs-CLI rule at experiment scale: identity in the recipe,
  invocation (job name, resume path, the knob being swept today) in the
  script.

## Reimplementing a published method: the reference is the spec

Adopt the official formulation exactly — loss terms, constants, checkpoint key
layout isomorphic to the reference release. Every "improvement" folded in
during reimplementation is a silent confound: when your acceptance rate
disagrees with the paper, you can no longer tell implementation bug from
modification. Deviations you truly need are recorded in a comment at the
deviation site, not offered as config options.

## Cut the decision ceremony

The symptom: a function with more lines validating than computing.

```python
# Ceremony — restates errors the next lines raise anyway:
if hidden is None:
    raise ValueError("hidden must not be None")
if hidden.dim() != 3:
    raise ValueError(f"expected 3D, got {hidden.dim()}")
fused = self.fc(hidden)

# The call itself fails loudly, one line away, with the same information:
fused = self.fc(hidden)
```

In one of our review cycles, most of the requested changes were deletions —
option ladders and guards written "to be safe" that buried thirty lines of
actual algorithm. Inputs only you produce do not need normalizing; conditions
the next line already crashes on do not need pre-checking.

Loud checks are *owed* where failure would otherwise be silent or land far from
its cause (SKILL.md principle 6). In distributed training that means:

- training on the wrong microbatch's data (rendezvous/stamp mismatches),
- shape errors that broadcast instead of crashing,
- collective-order divergence across ranks, whose symptom is a hang in
  unrelated code minutes later.

Those get explicit, information-dense errors. Everything else gets deleted.

## Imports live in the branch that needs them

Variant-specific or heavy optional dependencies are imported inside the branch
that uses them, not at module top:

```python
if method == "dspark":
    from transformers import AutoConfig   # only this arm reads the HF config
    ...
```

The module stays importable without the optional dependency, and the reader
sees exactly which path needs it.

## Comments under the same razor

Restraint applies to prose too. A comment earns its line by stating what the
code cannot: a constraint, an invariant, or — at any spot that looks wrong but
isn't — why the obvious alternative fails. The highest-value comments in our
draft-model work all have the shape "not X: X breaks because …", written where
a future editor would otherwise "simplify" back to X.

For attention masks, packing layouts, and ring buffers, a small ASCII diagram
beats paragraphs:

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

Never narrate the next line, and never write comments that talk to the
reviewer ("this preserves the previous behavior") — that context is dead the
moment the change merges.
