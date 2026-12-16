---
name: dl-training-codebase
description: Coding style, writing conventions, and design principles for deep-learning and ML research codebases that stay hackable — across LLMs, RL, multimodal, and vision training. Favors plain Python over framework machinery, minimal diffs over drive-by refactors, duplication over the wrong abstraction, and files over config flags. Use when writing or refactoring training, model, loss, data, or eval code; adding an experimental variant or ablation arm; deciding whether an abstraction, config option, or guard is worth adding; cutting defensive boilerplate and noisy comments; wiring distributed training; or scaffolding a lean training repo.
---

# Hackable DL code: style, conventions, and design

## The bet

Most ML frameworks optimize for *not writing code*. This style optimizes for
*time-to-change*: how quickly you can open a file, understand the exact
execution path, and alter an arbitrary behavior without breaking neighboring
experiments.

Every rule below trades some generality, reuse, and ceremony for readability
and surgical editability. These habits apply equally when writing modules inside
a large trainer (LLM, RL, VLM) and when scaffolding a small standalone repo.
See `references/tradeoffs.md` for where this style stops paying off.

## Writing style and restraint

Codebases rarely start bloated; they accrete one "reasonable" addition at a
time. Apply the first discipline to your own output, not just to the code: stay
**restrained, disciplined, and rule-following** — never reach for a tool or an
abstraction beyond what the request actually needs, and never over-engineer a
task that a straight-line edit would settle.

- **Make the smallest change that satisfies the request.** Adding a loss term
  is one function or class and one wiring line. Do not turn a targeted request
  into a cleanup pass.
- **Work inside the host codebase's conventions.** If the repo already uses
  YAML recipes, Ray workers, FSDP, Megatron, or a registry, follow them. These
  conventions govern the code you write now — they are not a license to migrate
  a repo or deliver unsolicited architecture critiques.
- **Do not abstract for a second case that does not exist.** Write the first
  case concretely. Extract shared machinery only when real siblings justify it.
- **Cut decision ceremony.** Add no plumbing nobody asked for — no dataclass
  for three scalars, no base class with one subclass, no `try/except` around
  code that should crash, no guard ladder restating an error the next line
  already raises, and no defensive normalization of inputs only your own code
  produces.
- **Comments are load-bearing or absent.** State what the code cannot show: an
  invariant, a constraint, or — at any counterintuitive spot — why the obvious
  alternative breaks (`not X: X fails because ...`). Use a small ASCII diagram
  for non-trivial attention masks, sequence packing, or memory layouts. Never
  narrate the next line, and never write comments addressed to a PR reviewer —
  that context dies at merge.
- **Put optional imports in the branch that needs them.** Keep variant-specific
  or heavy optional dependencies imported at their use site so the module stays
  importable without them and the dependency boundary stays obvious.
- **Leave neighboring code untouched.** Adding variant B or fixing bug X must
  not rename, restyle, or "improve" sibling code. Keep diffs scoped to your
  change so baselines remain comparable and review stays focused.
- **Match your explanation to the change.** A 20-line edit does not need a
  design rationale.

Calibration:

| Request | Right-sized | Over-designed |
|---|---|---|
| "add a KL penalty term" | add the term to the loss dict, wire its constant/knob | a `LossRegistry`, a `BaseLoss` ABC, refactoring unrelated losses |
| "add a second draft-model variant" | new file subclassing the first, frozen recipe + launch script | extracting a shared base class for two cases and adding config switches |
| "eval metric looks inflated on 8 GPUs" | point at padding in `gather` vs `gather_for_metrics` (or reduction weighting) | redesigning the evaluator interface |
| "add a custom collator/dataset" | one class or function, wired directly where it is used | a factory, a `DatasetConfig` schema, and dynamic string dispatch |
| "start a lean training repo" | ~6 files, a linear 25-line loop | plugin system, hook lifecycle, config validation framework |

If the request is genuinely underspecified, ask. Do not resolve ambiguity by
building every branch behind flags.

## Design principles

### 1. Indirection must earn its keep

Every layer must answer: *what does this let me do that direct Python cannot?*
A registry mapping `'model_a'` to a constructor you could have imported has no
answer. Neither does a pass-through wrapper or a factory with one product.

Keep configuration flat and close to where it is consumed. In a large shared
trainer, use the host's structured configs with flat keys rather than nested
option trees for values that always travel together. In a small greenfield
research repo, executable Python configs that instantiate real objects delete
the entire config-to-object resolver layer (see `references/minimal-repo-pattern.md`
and `references/tradeoffs.md`).

### 2. Contracts can be conventions

Formalize an interface when multiple independent consumers need to discover it,
or when violations fail late and confusingly — not before. For internal
boundaries with one or two consumers, a short, explicit set of expected
attributes or keys read together near the entry point gives fast failure at
startup without schema boilerplate.

### 3. Duplication beats the wrong abstraction

Across a library boundary: use the library's real extension point when one
fits; subclass when you need a small override; when a method is 80 lines and
you need to change line 40, copy the 80 lines and change line 40. An
intercepting wrapper is harder to read than the copy and breaks mysteriously
when upstream shifts. Make vendoring sustainable: pin the upstream version,
note provenance in a comment, copy the smallest unit, and track what you
vendored.

Inside your own repo: do not invent a shared base class for two cases. Wait for
the third real case before extracting shared structure.

### 4. Keep the core path linear; put plumbing where it can be ignored

The core execution path (training step, rollout/forward pass, eval loop) is the
primary artifact: a reader should follow it top-to-bottom without tracing hook
dispatch. Push boilerplate I/O and rank-0 gating behind names the reader can
trust — decorators (`@on_main_process` on logging/saving) and small single-purpose
helpers — rather than a `Trainer` class with overridable lifecycle callbacks.

### 5. Uniform shapes, so control flow never branches

Spend a little uniformity up front to eliminate special cases everywhere
downstream:

- **Losses always return a dict containing `'loss'`**, even for a single term.
  Adding auxiliary terms (KL, entropy, confidence, box loss) needs zero changes
  to the loop, reduction, or logging.
- **Metrics accumulate state then `compute()` at the end** rather than averaging
  per batch — correct for non-decomposable or uneven-batch metrics (pass@k, F1,
  AUC, mAP, exact match) and trivial for simple means.

### 6. Be explicit exactly where silence corrupts results

Skip validation where failure is already an immediate crash. Spend explicitness
and loud assertions where getting it wrong produces a plausible wrong number or
a delayed hang:

- Shapes that can silently broadcast instead of raising.
- Distributed eval gathering (`gather_for_metrics` vs raw `gather` with sampler
  padding) and uneven-shard loss/token weighting.
- Collective ordering across ranks, microbatch/step rendezvous alignment, and
  keeping rank-0 decorators strictly on I/O (never around collectives).
- Per-rank seed offsets and per-rank RNG state checkpointing.
- Separating resumable training checkpoints (`unwrap=False`) from exported
  inference weights (`unwrap=True`), and explicitly stating `monitor` and
  `higher_is_better` rather than inferring from metric names.

See `references/silent-failures.md` for the full checklist.

### 7. Variants are files, not flags

Research code has one shape: the shape of the experiment actually being run. A
boolean switch doubles the state space of every line downstream; three switches
later nobody knows which combinations still work.

- A knob you are not sweeping is a constant.
- A mechanism you decided against is deleted, not parked behind a default-off
  flag — git remembers it.
- New behavior is a new file. The second variant subclasses the first complete,
  single-file implementation; the first stays byte-identical.
- At the experiment level: one frozen recipe plus one small launch script per
  arm holding only that arm's overrides. Two arms differ by a two-file diff,
  not oral tradition.
- When reimplementing a published method, the reference implementation is the
  spec. Match its loss, constants, and checkpoint layout exactly; record any
  necessary deviation in a comment, not a config flag.

## Smells

Each signals a principle traded away. Apply them to code being written now —
never as a license to audit untouched files:

- A registry, builder, or `build_from_cfg` indirection (1)
- A `Trainer` class, or a hook/callback/lifecycle system (4)
- An ABC with more than ~2 abstract methods — a hook framework in disguise (1)
- A wrapper written to avoid copying ~20 lines, or a base class extracted for
  just two variants (3, 7)
- `if rank == 0` scattered through the core loop (4)
- A loss returning a bare tensor, or a metric averaged per batch (5)
- Config-vs-CLI confusion: experiment identity behind CLI flags, or invocation
  details (`num_workers`, resume path, job name) frozen into the recipe (1, 7)
- A config flag whose two settings mean "the old experiment" and "the new one" (7)
- A diff that renames, restyles, or "improves" a neighboring variant while
  adding yours (7)
- More lines validating inputs than computing, where the next line already
  fails loudly (Style, 6)
- Comments that narrate the next line or talk to a PR reviewer (Style)

## References

Read on demand when working in the corresponding area:

- `references/code-style.md` — cutting decision ceremony, load-bearing comments
  and ASCII diagrams, local imports, flat configs, minimal-diff discipline.
- `references/abstraction-and-variants.md` — files over flags, subclass-first
  variants, vendoring across library boundaries, per-arm recipes, reference
  implementations as spec.
- `references/silent-failures.md` — where explicitness pays off: shape traps,
  distributed gathering/reduction, collectives, seeding, checkpointing.
- `references/tradeoffs.md` — what each choice costs, working inside large
  trainers vs greenfield repos, and when to choose differently.
- `references/minimal-repo-pattern.md` — a compact greenfield illustration of
  executable Python configs, attribute contracts, and a linear 25-line loop.

Treat all reference code as illustration, not specification. Adapt it to the
codebase you are actually in.
