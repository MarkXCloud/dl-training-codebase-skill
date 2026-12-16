# Abstractions, vendoring, and research variants

Research codebases die in two opposite ways: premature framework-building
(registries, hook lifecycles, shared bases for two cases) and switch-matrix rot
(boolean flags threading through a single file until nobody dares delete
anything). Both come from trying to force separate things through one overly
clever layer.

---

## Indirection must earn its keep

Before introducing a registry, builder, factory, or wrapper class, ask:
*what does this let me do that direct Python import and function calls cannot?*

- A string registry mapping `"rope_v2"` to a class you could import directly
  adds a lookup layer, breaks go-to-definition, and buys nothing unless configs
  must arrive as pure data from an external system.
- An ABC with more than ~2 abstract methods is usually a hook framework in
  disguise. Prefer plain functions or a tiny protocol when you genuinely have
  multiple interchangeable implementations.
- Read required convention attributes/keys together in one block near the top of
  the entry point so misconfigurations fail early and in one place, without
  building a validation layer around a single-consumer internal contract.

---

## Duplication beats the wrong abstraction across library boundaries

When an upstream library class almost does what you need:

1. **Use its real extension point** if one actually fits cleanly.
2. **Subclass and override** if the hook is a clean method boundary.
3. **Copy and edit the method** when the method is 80 lines and you need to
   change line 40. An intercepting wrapper that monkey-patches or re-dispatches
   is harder to read than the copy and fails cryptically on upstream updates.

Vendoring stays maintainable only with four habits:
- **Pin** the upstream package version (not a loose floor).
- **Comment provenance** at the top of the copied unit (library, version,
  symbol, and what changed).
- **Copy the smallest unit** containing your change — one method, not a module.
- **Track vendored sites** in a short checklist (README or module docstring) so
  dependency bumps are mechanical instead of archaeological.

If the team will not keep that discipline, do not start vendoring.

---

## Variants are files, not flags

A config switch looks cheap: `use_confidence_head: true` lets both behaviors
coexist. Every line downstream now has two states; three switches later the file
is an 8-way matrix of half-tested combinations where old settings never get
deleted because "someone might still compare against them."

Keep code fixed to one shape — the shape of the experiment being run:

- **Deleted beats flag-gated.** When you reject a mechanism (say, a trainable
  mask variant), delete it and explain why in the commit message. Git can revive
  it if needed; the live code stays linear.
- **The test:** if two values of a boolean or enum flag mean "the old
  experiment" and "the new experiment," it is not a flag. It is two experiments,
  and the new one belongs in a new file.

---

## The second variant subclasses the first

Keep the first implementation a complete, single-file, top-to-bottom readable
whole. Write the second variant as a concise diff against it:

```python
# dflash.py — complete, self-contained implementation: block attention,
# slot weighting, loss, checkpoint mapping. Readable start to finish.
class DFlashDraft(nn.Module):
    ...

# dspark.py — inherits everything shared with DFlash; contains only what
# makes DSpark distinct.
from .dflash import DFlashDraft

class DSparkDraft(DFlashDraft):
    def build_head(self):   # adds the confidence head
        ...

    def loss(self, ...):    # official three-term loss
        ...
```

Do **not** extract a shared `base_draft.py` for just two variants:
- Both files turn into fragments readable only against an abstraction invented
  yesterday.
- Every tweak to the new base requires re-verifying both variants.

Wait for the **third** real variant before extracting shared machinery (the rule
of three, applied inside your own repo).

And leave the first variant **byte-identical**: adding variant B must not
rename, restyle, or touch variant A.

---

## One frozen recipe + one launch script per arm

At the experiment level, apply the same isolation:

- **One frozen recipe** defines what the arm *is* (model, algorithm, data,
  hyperparameters). Once numbers are recorded, do not mutate a recipe that an
  existing arm depends on.
- **One small launch script** defines how to run the arm and holds only the
  overrides/sweeps relative to the shared base:

```sh
# run_dspark.sh — the arm fits on one screen
PP_SIZE=${PP_SIZE:-1}          # swept knob: env var, not a recipe edit
uv run train.py --config recipes/draft_dspark.yaml \
    policy.model.pipeline_parallel_size=${PP_SIZE}
```

Two arms differ by `diff run_a.sh run_b.sh` plus `diff recipe_a recipe_b` — a
reproducible diff you can audit or paste into a paper, with no oral tradition of
which CLI flags were set.

---

## Reimplementing a published method: the reference is the spec

When reproducing a paper or official codebase, adopt its exact formulation
first — loss terms, constants, masking conventions, and checkpoint key layout.

Every "improvement" folded in during reimplementation is a silent confound: if
your metrics disagree with the paper, you cannot separate an implementation bug
from your modification. Record any unavoidable deviation in a short comment at
the exact site rather than introducing a toggleable config flag.
