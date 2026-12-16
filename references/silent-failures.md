# Being explicit where silence corrupts results

Skip defensive checks when a bug crashes immediately on the next line. Spend
explicitness, assertions, and careful conventions wherever a mistake produces a
**plausible wrong number** or a **delayed distributed hang**.

---

## 1. Tensor shapes that silently broadcast

PyTorch's broadcasting turns many rank/dimension bugs into valid math with
nonsense semantics:
- `(B,)` added to or subtracted from `(B, 1)` produces `(B, B)` instead of
  raising.
- Masking a `(B, T, V)` logits tensor with a `(B, T)` vs `(B, 1)` mask, or
  dividing by a scalar token count instead of per-sequence length.
- Mismatched loss target representations (e.g., class indices vs one-hot floats,
  or shifted vs unshifted next-token labels).

Assert exact shapes at these boundaries — especially right before masking,
weighting, loss computation, or cross-entropy shifts.

---

## 2. Distributed evaluation padding and uneven-shard weighting

- **Use `gather_for_metrics`, never raw `gather`**, when a distributed sampler
  pads the final batch to equalize lengths across ranks. Raw `gather` keeps the
  duplicated tail samples and silently inflates or skews every reported eval
  number with zero warnings.
- **Weight reductions by valid items/tokens, not by rank or batch count.**
  Averaging per-rank mean losses when ranks hold different numbers of unmasked
  tokens (variable-length sequences, packed batches, masked RL prompts) silently
  biases the gradient and logged loss. Sum numerators and denominators across
  ranks, then divide.
- **Gather before `metric.add_batch`** (or reduce exact sufficient statistics)
  so metric implementations stay single-process and distribution-agnostic.
- **Do not `all_reduce` logs every step** unless required; if you report a
  single-step loss at epoch end, know whether it is the last batch or an epoch
  mean — and if you need an epoch mean, accumulate locally and reduce once.

---

## 3. Collective ordering, rendezvous, and rank-0 gating

- **Decorate only I/O with rank-0 guards** (printing, tracker logging, file
  writes, checkpoint saves). Never put `@on_main_process` or `if rank == 0:`
  around code that calls or transitively triggers a collective (`all_reduce`,
  `barrier`, `all_gather`, FSDP state-dict gathering) — doing so deadlocks the
  job.
- **Keep rank-0 gating at the definition site**, not scattered through the core
  training loop. Wrapping `log()`, `print()`, and `save_best()` keeps the loop
  readable while making call sites safe everywhere.
- **Guard cross-rank / async handoffs loudly.** In pipeline-parallel, actor-
  learner, or async RL setups, assert microbatch IDs, step stamps, or weight
  versions at rendezvous points. Training on stale or mismatched microbatches
  produces subtle convergence degradation rather than a crash.

---

## 4. Gradient accumulation, AMP scaling, and clipping

- **Clip gradients only on sync steps, and only after unscaling.** Under AMP,
  clipping before `unscale_gradients()` clips the scaled values, making the
  `max_norm` threshold meaningless. Under gradient accumulation, clipping on
  non-sync microbatches clips partial gradients.
- **Do not double-divide by accumulation steps.** Backends like DeepSpeed divide
  by `gradient_accumulation_steps` inside their own `backward`; dividing again
  silently shrinks your effective learning rate.
- **Check scheduler step frequency under wrappers.** Some distributed wrappers
  (e.g., `accelerate.prepare`) multiply scheduler `.step()` calls by
  `num_processes`. For epoch-level schedulers or manually synchronized step
  counters, disable that multiplier explicitly or your schedule finishes
  `world_size`× too early.

---

## 5. Seeding and per-rank RNG state

- **Offset seeds per rank** (`seed + rank` or `set_seed(seed, device_specific=True)`).
  Identical seeds across GPUs cause every rank to draw identical random
  augmentations, dropout masks, or sampling noise, silently shrinking effective
  data diversity by `world_size`.
- **Save and restore RNG state per process** (Python `random`, NumPy, CPU torch,
  CUDA torch) in resumable checkpoints; otherwise resuming replays duplicate or
  correlated randomness across ranks.

---

## 6. Checkpoints, exported weights, and metric monitoring

- **Separate resumable state from exported weights.** Resumable checkpoints keep
  distributed wrappers, optimizer/scheduler states, `GradScaler`, and per-rank
  RNG (`unwrap=False` or distributed checkpoint format). Shipped/eval weights
  store clean unwrapped `state_dict` keys (`unwrap=True`, no `module.` or
  wrapper prefixes).
- **Sort checkpoint directories numerically, not lexically.** Lexical sorting
  orders `checkpoint_10` before `checkpoint_9`, causing rotation logic to delete
  your newest checkpoints first.
- **State `monitor` and `higher_is_better` explicitly.** Never guess direction
  from metric names (`loss` vs `reward` vs `accuracy` vs `perplexity`). Verify
  that `monitor` exactly matches a key returned by `metric.compute()`.
- **Create the run output directory on rank 0 before tracker/saver init**, and
  synchronize before any rank writes into it.
- **Be explicit about determinism in eval commands.** Set
  `cudnn.benchmark = False` and `cudnn.deterministic = True` (and fixed
  generation temperature/seeds) when reporting evaluation numbers, while keeping
  throughput-oriented defaults for training.
