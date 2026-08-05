# dl-training-codebase

A [Claude Code](https://claude.com/claude-code) skill for building and extending
deep-learning training codebases that stay **hackable**.

Most training frameworks optimize for *not writing code*. This skill encodes an
architecture that optimizes for *being able to change any line of code* — the
design distilled from [MarkXCloud/Template](https://github.com/MarkXCloud/Template).

## What it encodes

- **Config is executable Python holding instantiated objects** — no registry, no
  builder, no `type: 'ResNet50'` strings. Loaded with `importlib`, archived by
  copying the file.
- **The contract is a list of attribute names**, not a base class.
- **Losses return a dict** that always contains `loss`, so multi-term losses need
  zero changes to the training loop.
- **Metrics accumulate then compute**, never reduce per batch.
- **Distributed complexity lives in decorators and two aggregation calls**, so
  the training loop reads like single-GPU code.
- **Subclass and vendor rather than wrap** — when you need to change line 40 of
  an 80-line upstream method, copy the 80 lines and change line 40.
- **Split config vs. CLI by "what to run" vs. "how to run".**

It also ships a **strong anti-pattern list** — the defaults a model (or a person)
drifts toward that quietly destroy each property above. No registry layer, no
`Trainer` class, no hook system, no `if rank == 0` in the training loop, no ABC
with more than two abstract methods.

## Install

```sh
# personal skills — available in every project
git clone https://github.com/MarkXCloud/dl-training-codebase-skill.git \
    ~/.claude/skills/dl-training-codebase

# or project-scoped, checked in alongside your code
git clone https://github.com/MarkXCloud/dl-training-codebase-skill.git \
    .claude/skills/dl-training-codebase
```

Claude Code picks up any directory under `skills/` that contains a `SKILL.md`
with YAML frontmatter. Verify with `/skills`.

## When it triggers

Scaffolding a new training repo; adding a dataset / loss / metric / scheduler to
an existing one; designing a config system; wiring multi-GPU training; reviewing
training code for accidental framework-building. Also when someone is frustrated
that PyTorch Lightning / MMEngine / HuggingFace Trainer is "too hard to modify" —
that frustration is the problem this architecture exists to solve.

## Layout

```
SKILL.md                        # always loaded: the 8 decisions + anti-patterns
references/
    config-contract.md          # the attribute contract, annotated config
    extending.md                # adding each component type, step by step
    distributed.md              # rank-0 gating, gathering, checkpointing, seeding
    tradeoffs.md                # what each decision costs; when not to use this
```

`SKILL.md` is deliberately short because it enters context on every trigger.
Details live in `references/`, which Claude reads on demand.

## Scope

This is a **methodology** skill, not a manual for one repository. It does not
require the Template repo to be installed — Template's code appears as worked
examples, and every pattern is meant to be applied to whatever codebase you are
actually in.

The design suits one-to-five researchers iterating hard on a model. It degrades
as the number of people who use the code *without reading it* grows —
`references/tradeoffs.md` is explicit about where the line is, and about the
cases where you should choose Hydra, MMEngine, or a real framework instead.

## Credits

Distilled from [Template](https://github.com/MarkXCloud/Template) by Zili Wang,
which is built on [accelerate](https://huggingface.co/docs/accelerate/index),
[timm](https://github.com/huggingface/pytorch-image-models),
[rich](https://github.com/Textualize/rich), and
[fire](https://github.com/google/python-fire).

## License

MIT
