# dl-training-codebase

A coding-agent skill encoding **writing style, coding conventions, and design
taste** for deep-learning and ML research codebases that stay **hackable** —
across LLMs, RL, multimodal, and vision training.

Most ML frameworks optimize for *not writing code*. This skill optimizes for
*time-to-change*: how quickly you can open a file, read the real execution
path, and modify an arbitrary behavior without dragging along framework
machinery or breaking neighboring experiments.

## Core ideas

### Writing style & restraint (applied first)
- **Restrained, disciplined, rule-following output.** Never reach for extra
  tools or abstractions beyond what the request needs, and never over-engineer a
  straight-line edit.
- **Smallest change that works.** Work inside the host codebase's conventions;
  never turn a targeted task into a repo migration or unsolicited critique.
- **Cut decision ceremony.** Delete guard ladders that restate errors the next
  line already raises, unnecessary dataclasses/ABCs, and defensive normalization
  of internal inputs.
- **Load-bearing comments only.** Explain constraints and why the obvious
  alternative fails (`not X: X breaks because ...`); draw compact ASCII
  diagrams for masks, packing, and memory layouts. Never narrate code or
  address PR reviewers in comments.
- **Local optional imports & untouched neighbors.** Import heavy or
  variant-specific deps in the branch that uses them; leave sibling code
  byte-identical so baselines stay comparable.

### Design taste
- **Indirection must earn its keep.** No registries, factories, or pass-through
  wrappers that do nothing direct Python cannot.
- **Contracts can be conventions.** Formalize schemas/protocols when multiple
  consumers need them or failures are late/confusing — not up front.
- **Duplication beats the wrong abstraction.** Vendor the smallest unit with a
  pinned version and provenance comment instead of fragile wrappers; wait for
  the third variant before extracting a shared base class.
- **Linear core paths.** Keep training/eval loops readable top-to-bottom; push
  rank-0 I/O behind decorators/helpers, never behind `Trainer` lifecycle hooks.
- **Uniform shapes.** Dict-returning losses and accumulate-then-compute metrics
  keep control flow branch-free.
- **Explicit only where silence corrupts results.** Spend assertions on silent
  wrong numbers and hangs (broadcasting traps, distributed padding/reduction,
  collective ordering, per-rank seeding, weight unwrapping), not on obvious
  crashes.
- **Variants are files, not flags.** Keep code fixed to one experiment shape;
  delete rejected ideas (git remembers); subclass the first complete variant
  for the second; give each arm one frozen recipe + one small launch script.

## Install

```sh
# personal skills — available in every project
git clone https://github.com/MarkXCloud/dl-training-codebase-skill.git \
    ~/.claude/skills/dl-training-codebase

# or project-scoped, checked in alongside your code
git clone https://github.com/MarkXCloud/dl-training-codebase-skill.git \
    .claude/skills/dl-training-codebase
```

## When it triggers

Writing or refactoring model, loss, dataset, evaluation, or training loop code;
adding an experimental variant or ablation arm; deciding whether an
abstraction, config flag, or guard is worth keeping; cutting defensive
boilerplate and noisy comments; debugging distributed correctness pitfalls; or
scaffolding a lean greenfield training repo.

## Layout

```
SKILL.md                                # always loaded: style, restraint, principles, smells
references/
    code-style.md                       # cutting ceremony, comments & ASCII diagrams, local imports, diffs
    abstraction-and-variants.md         # files over flags, subclass-first, vendoring, per-arm recipes
    silent-failures.md                  # shape traps, distributed gathering/reduction, collectives, seeding, checkpoints
    tradeoffs.md                        # costs, large host trainers vs greenfield repos, when to choose differently
    minimal-repo-pattern.md             # compact greenfield illustration (Python config contract + linear loop)
```

`SKILL.md` stays short because it enters context on every trigger. Detailed
examples and checklists live in `references/`, loaded on demand.

## Scope

This is a **coding-style and design-judgment** skill, not a manual for any
single repository or modality. Its writing conventions and design taste apply
inside large distributed trainers (PyTorch FSDP, Megatron, Ray/RL, HF) just as
well as in small standalone repos. `references/tradeoffs.md` spells out where
each practice stops paying off.

## Origins

Distilled from Zili Wang's work across standalone training repos
([MarkXCloud/Template](https://github.com/MarkXCloud/Template)) and
large-scale LLM/RL co-training codebases (including speculative-decoding draft
arms such as EAGLE-3, DFlash, and DSpark).

## License

MIT
