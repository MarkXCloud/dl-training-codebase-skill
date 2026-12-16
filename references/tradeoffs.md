# Tradeoffs — what each decision costs, and when to choose differently

This style optimizes one variable — **time to understand and safely alter
arbitrary behavior** — and pays for it elsewhere. Be honest about the cost when
a user's situation falls outside its sweet spot.

---

## Working inside a large host trainer vs a greenfield repo

Most of this skill is **coding style and local design judgment**, which applies
everywhere — including large multi-node LLM, RL, and VLM trainers (FSDP,
Megatron-Core, Ray, HF):

- **Always applies:** restraint, minimal diffs, cutting decision ceremony,
  load-bearing comments + ASCII diagrams, local optional imports, leaving
  neighbors untouched, files over switch matrices, subclass-first variants,
  frozen recipes + launch scripts, loud checks at silent-failure sites.
- **Host-dependent:** config format (YAML/Hydra/OmegaConf vs executable Python),
  distributed launcher, checkpoint format, and whether a `Trainer` / worker
  abstraction already exists. Inside an existing large repo, follow its outer
  architecture and apply these conventions to the code you write.

---

## Structured configs (YAML/OmegaConf) vs executable Python configs

### Structured configs (default for shared / large trainers)
- **Buys:** serializable diffs in PR review, sweep/orchestrator compatibility,
  safe ingestion from CLI/UI/job launchers, easy per-arm recipe diffing.
- **Costs:** needs a mapping from config keys to live objects; easy to let
  config trees grow deep and sprout switch flags.
- **Keep them clean:** flat keys, constants for unswept values, frozen recipe
  per arm + small launch script holding overrides.

### Executable Python configs (viable for small greenfield repos)
- **Buys:** IDE navigation, arbitrary expressions, zero registry/resolver layer,
  no registration step to add a component.
- **Costs:** not serializable (archive by copying the `.py` file), poor fit for
  automated sweep services or untrusted input, import-time side effects, no
  schema or key listing.
- **Choose differently when:** configs come from a UI, sweep service, or
  untrusted users, or PR diffs must be reviewed as pure data.
- **Middle ground that does not work:** a dict of strings plus `eval`. You pay
  the costs of both and get the benefits of neither. Pick a side.

---

## Convention-based contracts vs formal schemas

- **Buys:** zero boilerplate; adding a field is a one-line edit; avoids
  premature `Protocol` / `BaseConfig` hierarchies for internal glue.
- **Costs:** errors surface as `AttributeError` / `KeyError` rather than schema
  messages; no autocompletion across module boundaries.
- **Mitigate cheaply:** unpack all expected fields in one block near the top of
  the consumer so failures happen immediately at startup. Upgrade to a typed
  schema (`TypedDict` / `BaseModel` / `Protocol`) once the contract has multiple
  independent consumers or grows beyond ~10–15 fields.

---

## Vendoring upstream code vs wrapping it

- **Buys:** every line is editable; stack traces match the code on disk; no
  fragile interception layers.
- **Costs:** upstream bugfixes and new backend support do not flow in
  automatically; coupling to upstream private helpers can break on minor
  releases.
- **Choose differently when:** the upstream code is churning rapidly, the
  library already provides a clean extension point, or the team will not
  maintain version pins and provenance comments.

---

## Linear loops vs `Trainer` classes and hook systems

- **Buys:** the entire control flow fits on one screen; changing step order is
  editing plain statements; nothing runs behind your back.
- **Costs:** separate entry points (`train`, `eval`, `sweep`) repeat ~20 lines
  of setup/dataloader wiring.
- **Why that duplication often wins:** entry points diverge on purpose (eval
  disables gradients and forces determinism; sweeps skip checkpointing). Merging
  them behind flags recreates the framework you were avoiding.
- **Choose differently when:** five or more entry points genuinely must stay in
  lockstep. Extract single-purpose *functions* (`build_loaders(...)`,
  `prepare_state(...)`) — not a base class with lifecycle callbacks.

---

## Variants as files vs config switches

- **Buys:** each file has one clear execution path; baselines stay byte-identical
  and comparable; dead ideas get deleted instead of accumulating technical debt.
- **Costs:** more files in the directory; true cross-cutting bugfixes in shared
  logic must be applied carefully (or motivate extracting shared helpers once
  three real variants prove the boundary).
- **Choose differently when:** you are shipping a single production model with
  well-defined, independently tested user-facing options (e.g., an inference
  server's CLI flags), not running competing research hypotheses.

---

## Full-epoch metric buffering vs streaming statistics

- **Buys:** exact computation for non-decomposable metrics with trivial code.
- **Costs:** CPU memory grows with `dataset_size * output_size`. Fine for scalar
  predictions or small logits; not fine for huge per-token vocab distributions
  or high-res dense maps.
- **Choose differently when:** buffering would OOM — accumulate running
  sufficient statistics inside `add_batch` and finalize in `compute` without
  changing the two-method interface.

---

## When not to apply this style at all

- **A multi-team production training platform** configured by users who never
  read the implementation. They need schemas, strict input validation, stable
  versioned APIs, and backward-compatible flags — the exact opposite of "open
  the file and edit it."
- **Public SDKs or serving/inference infrastructure** with untrusted inputs and
  external compatibility guarantees.

Summary: this style excels when a small group of researchers or engineers owns
and reads the code they run, and iterates hard on models and algorithms. As the
ratio of blind users to code readers grows, gradually trade hackability for
formal contracts and validation.
