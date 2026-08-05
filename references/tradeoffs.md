# Tradeoffs — what each decision costs, and when to choose differently

This architecture is not universally better. It optimizes one variable —
**time to make an arbitrary change** — and pays for it elsewhere. Know the price
before recommending it, and say so out loud when a user's situation makes the
price too high.

## Python configs holding live objects

**Buys:** IDE navigation, arbitrary expressions, no glue layer, no registration
step, one obvious place to look when something is misconfigured.

**Costs:**
- Not serializable. You archive the file, not the state.
- Not machine-generatable in any pleasant way. Sweeps must template text or
  drive the CLI, not build a dict.
- Executing a config executes arbitrary code — unsafe for untrusted input, and
  it means config *import* has side effects (weights download, dataset scan).
- Config load time is real: `timm.create_model` runs before argument validation.
- No schema, so no validation, no autocompleted key names, no "what options
  exist" listing.

**Choose differently when:** configs come from a UI or an automated system;
untrusted users submit them; you need a config diff in a PR review to be
meaningful as data; a config service / experiment DB is in the picture. Then use
structured configs (Hydra/OmegaConf) and accept the resolver layer.

**Middle ground that does not work:** a dict of strings plus `eval`. You get the
costs of both. Pick a side.

## Attribute-name contract instead of a base class

**Buys:** zero-cost interface; a config is a script, not a subclass; adding a new
required attribute is a one-line change in the launcher.

**Costs:** the error surface is `AttributeError` at line 40 of the launcher, not
"config is missing `metric`". No editor completion for the contract. Nothing
stops two configs from disagreeing about what `metric` means.

**Mitigate cheaply, if you must:** read all attributes in one block near the top
of the function (this is why the launcher does that), so failures happen early
and together. Do not upgrade to a `Protocol`/`TypedDict` unless the contract has
grown past ~15 names — at that point it is telling you the launcher does too
much.

## Vendoring upstream code instead of wrapping it

**Buys:** you can change any line. No indirection between the stack trace and the
behavior. Debugging is reading.

**Costs:**
- Upstream fixes do not reach you. Vendored `save_accelerator_state` will not
  gain support for a new backend.
- Version coupling is silent: the copied method calls private-ish helpers
  (`self.gradient_state`, `self._models`, `DistributedType`) that can change
  shape between minor releases.
- The diff against upstream is invisible unless you note it.

**Discipline that makes it sustainable:**
- Pin the upstream version in `requirements`. Not a floor — a pin.
- Comment the provenance at the top of every copied function ("most copy from
  accelerate", plus the version).
- Copy the *smallest* unit that contains your change — one method, not a module.
- Keep a short list of vendored functions in the README so a version bump has a
  checklist.

**Choose differently when:** the upstream code you want to change is under active
churn, or your change is genuinely additive (a hook the library already exposes).
Use the library's extension point when one actually fits — vendoring is for when
it does not.

## No `Trainer` class, no hook system

**Buys:** the training loop is 25 lines you can read in one screen. Changing the
order of operations means editing those lines. Nothing runs that isn't written
there.

**Costs:** every entry point (`train`, `val`, `hyper_search`) repeats the
dataloader construction and prepare block. Real duplication, ~20 lines each.
Multi-task or multi-stage training means more copies of the loop.

**Why the duplication is the right call here:** the three loops are similar today
but diverge on purpose — `val` sets `cudnn.deterministic`, `hyper_search` skips
schedulers and checkpointing. Unifying them means flags, and flags on a shared
loop is how you get back to the thing you were escaping.

**Choose differently when:** you have five or more entry points that genuinely
must stay in lockstep. Then extract *functions* that each do one thing
(`build_loaders(...)`, `prepare_all(...)`) — never a base class with overridable
lifecycle methods.

## Two schedulers in the contract

**Buys:** warmup-per-iteration and decay-per-epoch compose without lying about
step counts.

**Costs:** every config must define both, even when one is a no-op
(`LinearLR(total_iters=0)`). Slightly puzzling for a newcomer. Requires knowing
about `step_with_optimizer = False`.

## Rank-0 gating by decorator

**Buys:** call sites stay clean; safety is a property of the function.

**Costs:** control flow is non-obvious — a function that "does nothing" on rank 1
can confuse someone debugging a hang. Decorated functions must not be relied on
for their return value on non-main ranks. Anything that must run on all ranks
(collectives!) must never be decorated — decorating a function containing a
collective deadlocks the job.

**Rule:** decorate only I/O — printing, logging, file writes. Never decorate
anything that participates in a collective.

## Shared-`__dict__` console singleton

**Buys:** any module constructs it naturally; one terminal owner.

**Costs:** it is a global with an unusual spelling. Two consoles with different
settings silently become one (the first wins). Test isolation requires clearing
`_singleton_dict`.

## Metrics buffering the full epoch

**Buys:** correct for non-decomposable metrics; simple protocol.

**Costs:** memory scales with dataset size × output size. Fine for
classification logits on CIFAR; not fine for per-pixel segmentation outputs over
ImageNet-scale data.

**Choose differently when:** buffering would OOM. Then the metric keeps running
sufficient statistics in `add_batch` (confusion matrix, running sums) and
`compute` finalizes them. The protocol does not change — only the internals.

## `fire` for the CLI

**Buys:** the function signature is the interface; no argparse duplication; new
subcommand = new function.

**Costs:** no help text beyond docstrings, no validation, no mutually-exclusive
groups, type coercion is inference-based (`--resume 0001` may arrive as an int).
Renaming a parameter is a breaking CLI change that nothing flags.

**Choose differently when:** the CLI is a product surface with real users. For
research entry points, the tradeoff is clearly worth it.

---

## When to not use this architecture at all

- **A production training service** many teams configure without reading the
  code. They need schemas, validation, and a stable API — the opposite of "open
  the file and edit it".
- **Very large-scale training** (multi-node 3D parallelism, pipeline schedules,
  custom kernels). The distributed logic stops being something you can hide
  behind `accelerate.prepare`, and you want a framework built around that.
- **A team that will not maintain vendored code.** Without the version-pinning
  and provenance discipline, §"vendoring" decays into an unmaintainable fork.
- **Serving or inference infrastructure.** None of this is about that.

The honest summary: this design is excellent for one-to-five researchers
iterating hard on a model, and it degrades as the number of people who use the
code without reading it grows.
