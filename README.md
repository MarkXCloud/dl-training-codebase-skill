# dl-training-codebase

A [Claude Code](https://claude.com/claude-code) skill for building and extending
deep-learning training codebases that stay **hackable**.

Most training frameworks optimize for *not writing code*. This skill encodes an
architecture that optimizes for *being able to change any line of code* — the
design distilled from [MarkXCloud/Template](https://github.com/MarkXCloud/Template).

## The bet

Most training frameworks optimize for *not writing code*. This one optimizes for
*time-to-change*: how long it takes to open the codebase and alter an arbitrary
behavior. The skill is about the judgment calls that follow from that bet — what
to build, what to refuse to build, and how to tell which is which.

## Principles

- **Indirection must earn its keep.** A registry that maps `'resnet50'` to a
  constructor you could have imported has no answer to "what does this let me
  do?". Hence configs that are executable Python constructing real objects.
- **Contracts can be conventions.** A list of attribute names read in one block
  at startup is a fine interface. Formalize when it has real consumers, not
  before.
- **Duplication beats the wrong abstraction**, especially across a library
  boundary. Copy the eighty-line method and change line forty — with a pinned
  version and a provenance comment.
- **Put complexity where it can be ignored** — decorators and a subclass, so the
  training loop stays 25 readable lines. Not behind hooks the reader must trace.
- **Uniform shapes, so the loop never branches.** Losses always return a dict;
  metrics always accumulate then compute.
- **Be explicit exactly where silence corrupts results** — `gather_for_metrics`
  vs `gather`, per-rank seeds, `unwrap` on save. Quiet everywhere else.
- **Variants are files, not flags.** A second research variant subclasses the
  first complete implementation and gets its own frozen recipe + launch script —
  not a config switch. The neighboring variant stays byte-identical so its
  numbers stay comparable.

## Restraint

The skill's first section is applied to Claude's own output, not to your code. It
exists to keep model behavior **restrained, disciplined, and rule-following** —
not tool-abusive, not over-engineered: make the smallest change that satisfies
the request, work inside the host codebase's existing conventions, and don't
abstract for a second case that doesn't exist. It ships a calibration table of
right-sized versus over-designed responses, because a skill full of
architectural principles otherwise tempts a model to turn "add a loss function"
into a refactor.

The smell list (registry layers, `Trainer` classes, hook systems, rank checks in
the loop) is scoped to code being written now — explicitly not a license to audit
a repo nobody asked about.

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
an existing one; designing a config system; wiring multi-GPU training; adding a
second experimental variant or ablation arm; reviewing training code for
accidental framework-building. Also when someone is frustrated
that PyTorch Lightning / MMEngine / HuggingFace Trainer is "too hard to modify" —
that frustration is the problem this architecture exists to solve.

## Layout

```
SKILL.md                        # always loaded: restraint, principles, smells
references/
    config-contract.md          # the attribute contract, annotated config
    extending.md                # worked examples per component type
    distributed.md              # rank-0 gating, gathering, checkpointing, seeding
    experiment-variants.md      # research variants: files over flags, per-arm recipes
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
