---
name: dl-training-codebase
description: Design principles for deep-learning training code that stays hackable — what to build, what to refuse to build, and how to tell which is which. Favors plain Python over machinery, duplication over the wrong abstraction, and the smallest change that works. Use when scaffolding a training repo, adding a dataset/loss/metric/scheduler, designing a config system, wiring multi-GPU training, adding a second experimental variant or ablation arm, judging whether an abstraction is worth it, or when someone is frustrated that Lightning / MMEngine / HF Trainer is "too hard to modify".
---

# Hackable training codebases

## The bet

Most training frameworks optimize for *not writing code*. This one optimizes for
*time-to-change*: how long it takes to open the codebase and alter an arbitrary
behavior. Everything below trades some convenience, some reuse, and some
generality for that one variable.

That bet pays off for a few researchers iterating hard on a model. It stops
paying as the number of people who use the code without reading it grows. See
`references/tradeoffs.md` before recommending it into the wrong situation.

## Restraint comes first

Frameworks do not start bloated. They accrete, one reasonable-looking addition at
a time. So the first discipline is applied to your own output, not to the code:
stay restrained, disciplined, and rule-following — never reach for a tool or an
abstraction beyond what the request actually needs, and never over-engineer a
task that a straight-line edit would settle.

- **Make the smallest change that satisfies the request.** Adding a loss is one
  class and one config line. That is the whole task.
- **Work inside the host codebase's conventions.** If it already has a registry,
  a `Trainer`, or YAML configs, use them. These principles govern code you are
  writing now — they are not a mandate to migrate someone's repo, and an
  unsolicited architecture critique is noise.
- **Do not abstract for a second case that does not exist.** Write the first case
  concretely. Extract only when you have two real ones in front of you.
- **Do not add plumbing nobody asked for** — no config dataclass for three
  values, no base class with one subclass, no try/except around code that should
  fail loudly, no guard that restates an error the next line raises anyway.
- **Comments are load-bearing or absent.** State the constraint the code cannot
  show; at a counterintuitive spot, say why the obvious alternative fails. A
  non-trivial mask or memory layout earns a small ASCII diagram. Never narrate
  what the next line does, and never address the reviewer — that context dies at
  merge.
- **Match your explanation to the change.** A 20-line edit does not need a design
  rationale.

Calibration:

| Request | Right-sized | Over-designed |
|---|---|---|
| "add focal loss" | one class in the losses file, one config line | a loss registry, a `BaseLoss` ABC, refactoring the existing losses to match |
| "eval accuracy looks too high on 8 GPUs" | point at `gather` vs `gather_for_metrics` | redesign the metric protocol |
| "add a dataset" | subclass, `collate_fn`, import it in the config | a dataset factory and a `DatasetConfig` schema |
| "start a new training repo" | ~6 files, a 25-line loop | plugin system, hook lifecycle, config validation |

If the request is genuinely underspecified, ask. Do not resolve ambiguity by
building every branch.

## Principles

### 1. Indirection must earn its keep

The question for any layer is: *what does this let me do that I could not do by
calling the thing directly?* A registry that maps `'resnet50'` to a constructor
you could have imported has no answer. Neither does a wrapper that forwards every
call, or a factory with one product.

This is why the config is executable Python that constructs real objects rather
than data describing them — `model = timm.create_model('resnet50', ...)`, loaded
with `importlib`. The layer between "config says ResNet50" and "a ResNet50
exists" is deleted, not implemented. Adding a component needs no registration
step; you import it.

The cost is real: the config is not serializable, not machine-generatable, and
unsafe from untrusted input. Archive it by copying the file. If the user needs
configs from a UI or a sweep service, that cost is disqualifying — say so and use
structured configs instead.

### 2. Contracts can be conventions

The launcher reads a fixed list of attribute names off the config module
(`model`, `loss_fn`, `train_set`, `optimizer`, `metric`, …). That list *is* the
interface. Nothing validates it, and an `AttributeError` at startup is a good
enough error message for a contract with one consumer.

Formalize a contract when it has real consumers who need to discover it, or when
violations fail late and confusingly. Not before. Read all the attributes in one
block near the top so failures happen early and together — that is most of the
value a schema would have given you, for free.

### 3. Duplication beats the wrong abstraction, especially across a library boundary

When you need different behavior from a library class, subclass it. When the
method is eighty lines and you need to change line forty, copy the eighty lines
and change line forty.

This is the load-bearing one, and it runs against the instinct to avoid
duplication. A wrapper that intercepts and re-dispatches is harder to read than
the copy, and it breaks confusingly when upstream shifts. The copy breaks
loudly, in one place, at the version bump.

What makes it sustainable rather than reckless: pin the upstream version, note
the provenance in a comment, copy the smallest unit containing your change, and
keep a list of what you vendored. Without that discipline it decays into an
unmaintainable fork — so if the team will not keep it, do not start.

Use the library's real extension point when one actually fits. Vendoring is for
when it does not.

### 4. Put complexity where it can be ignored

Distributed training has irreducible complexity. The choice is where it lives.
Here it lives in decorators (`@on_main_process` on `print`, `log`, `save_state`)
and in an `Accelerator` subclass — so the training loop contains no rank checks,
no sampler epoch calls, no `.module` unwrapping, and reads like single-GPU code.

The general form: push what a reader does not need to understand behind a name
they can trust, and keep what they must reason about in front of them, in
sequence. The 25-line training loop is the artifact. Note the direction — this is
*not* "hide it in a `Trainer` with overridable hooks", which moves complexity to
somewhere the reader must reconstruct it by tracing dispatch.

### 5. Uniform shapes, so the loop never branches

Losses always return a dict containing `loss`, even for a single term. Metrics
always `add_batch` then `compute`. Consequence: adding a three-term loss requires
no change to the training loop or the logging, because the shape did not change.

The taste here is to spend a little uniformity up front to avoid special cases
forever. It is also why metrics accumulate and compute at the end rather than
averaging per batch — that shape is correct for mAP and AUC, and costs nothing
for accuracy.

### 6. Be explicit exactly where silence corrupts results

Most defaults should be quiet. A few must not be, because getting them wrong
produces a plausible number instead of an error:

- `monitor` and `higher_is_better` are stated, not inferred from a metric name.
- `gather_for_metrics`, not `gather` — plain gather keeps the sampler's padding
  and silently inflates every eval number you will ever report.
- Per-rank seed offsets, or all GPUs draw identical augmentations.
- `unwrap=True` for the shipped weights, `unwrap=False` for resumable state.

Verbosity is worth paying where the failure mode is a wrong number rather than a
crash. Elsewhere it is clutter. `references/distributed.md` has the full list.

### 7. Variants are files, not flags

Research code grows variants: a rival method, a second attention scheme, an
ablation arm. The reflex is a switch — `variant: "block"`,
`use_confidence_head: true` — and it is almost always wrong. A switch doubles
the state space of every line downstream of it; three switches later the file
is a matrix of half-tested combinations nobody dares delete. Keep the structure
fixed: the code has one shape, the shape of the experiment actually being run.
A knob you are not sweeping is a constant. A mechanism you decided against is
deleted, not parked behind a flag — git remembers it. New behavior is a new
file.

The second variant subclasses the first, and the first stays a complete,
single-file, readable implementation. Do not extract a shared base for two
cases — that is principle 3 applied inside your own repo. And leave the
neighbor untouched: adding variant B must not rename, restructure, or "improve"
variant A, because A's numbers must stay comparable and the review diff should
be your file only.

At the experiment level the same rule reads: one frozen recipe plus one small
launch script per arm, the script holding exactly the overrides that define the
arm. Two arms differ by a two-file diff, not by an oral tradition of which
flags were set. And when the variant reimplements a published method, the
reference implementation is the spec — adopt its loss, constants, and
checkpoint layout exactly; record deviations in a comment, not a config option.
`references/experiment-variants.md` works through all of this.

## Smells

Each indicates a principle above got traded away. They apply to code being
written now — not as a license to audit code you were not asked about.

- A registry, builder, or `build_from_cfg` layer (1)
- A `Trainer` class, or a hook/callback/lifecycle system (4)
- An ABC with more than about two abstract methods — that is a hook framework
  wearing a protocol's clothes (1)
- A wrapper extracted to avoid copying twenty lines (3)
- `if rank == 0` inside the training loop (4)
- A loss returning a bare tensor; a metric averaged per batch (5)
- Config-vs-CLI confusion: model or augmentation choices behind a flag, or
  `epoch`/`num_workers` frozen into the archived config. What the experiment
  *is* goes in the config; how this invocation runs goes on the CLI.
- A config flag whose two settings mean "the old experiment" and "the new
  one" (7)
- A base class extracted for the second variant, or a diff that "improves" the
  neighboring variant while adding yours (7)
- More lines validating inputs than computing — a guard ladder in front of code
  whose natural failure is already loud and one line away (7)

## References

- `references/config-contract.md` — the attribute contract, an annotated config,
  and the two consistency rules that silently produce wrong numbers.
- `references/extending.md` — worked examples for dataset, loss, metric,
  scheduler, gradient clipper, tracker, subcommand.
- `references/distributed.md` — rank-0 gating, gathering, checkpointing, seeding.
- `references/experiment-variants.md` — several research variants in one
  codebase: fixed structure over switches, variant-subclasses-first, the
  neighbor rule, per-arm recipes, cutting decision ceremony, lean comments.
- `references/tradeoffs.md` — what each decision costs and when to choose
  differently.

Treat the reference code as illustration, not specification. Adapt it to the
codebase you are actually in.
