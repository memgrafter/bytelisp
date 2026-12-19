# ByteLisp v5.1 execution protocol

ByteLisp v5.1 keeps the 33-symbol grammar and all v5 defaults. It lets a caller decide which writes persist after a resource stop, which silent inputs become visible and which messages count as targets. These choices can change a training row even when the source and seed stay fixed. A separate protocol version and a replay digest make the choices reproducible.

The [v5 specification](PROPOSAL_V5.md) defines the inherited VM. The [executable catalogue](examples/frontier_v51_mutations.py) gives the programs, inputs and expected answers. The [tests](tests/test_bytelisp_v51.py) check both backends, including state and telemetry.

## Language boundary

| Version | Body | With F | Change |
|---|---:|---:|---|
| v4.1 | 32 | 33 | 256 slots, persistent rounds |
| v5 | 32 | 33 | Optional finite input, indexed unfold, private setup and packing |
| v5.1 | 32 | 33 | Transactional trajectories, role routing, bounded images and telemetry |

The v5.1 body is `_0,xyz$:^vAD'+-.!=?<*UHN@X%>WRCB`. The sole other byte is the terminator `F`. `version_spec` gives the active arities. The legacy `ARITY` map stays unchanged. The parser still pads missing operands with `_`, including under quote. Computed applications of inactive opcodes evaluate to NIL. Existing entry points retain their default versions. Use `--v5.1` on the CLI or `version="v5.1"` for ordinary execution, Numba batches, instrumented reference runs and persistent rounds.

## Protocol and replay

Both modules export `EpisodeSpec`, `RAMSnapshot`, `run_transition`, `pack_batch` and `interact_batch`. A spec defaults to v5.1. Passing `version="v5.1"` directly to `pack_batch` also selects this protocol. Omitting both keeps the existing v5 packer. Keyword overrides accept the field names below and the v5 aliases `steps`, `row_steps`, `pairs`, `expose`.

```python
from bytelisp_numba import EpisodeSpec, pack_batch, run_transition

s = EpisodeSpec(turns=2, transition_commit="commit_on_halt",
                empty_event_policy="retain_public_input",
                input_schedule=([0,7], [1], [0,3], [1]))
row, = pack_batch(["?=,0AW0,R0"], [0], spec=s)
assert list(row["out"]) == [0,7,1,7,0,3,1,3]
assert row["ends"] == [2,4,6,8]
assert list(row["mask"]) == [0,0,0,1,0,0,0,1]

_, base = run_transition("W0'^$")
r, fork = run_transition("!R0,", buffer=[7], snapshot=base)
assert r["out"] == bytes([8]) and base == fork
```

### State and resource contract

* `run_transition` forks a single VM call from a supplied snapshot or empty RAM and returns the profiled result and the next immutable snapshot. It takes the actual call seed and optional buffer. Row setup, scheduling and row budgets belong to the batch APIs.
* Each row starts fresh. `prelude=None` consumes no seed. A supplied initialization program executes once privately, including its commas, with ordinary RNG and no finite buffer. Charge its steps and pairs. Failure to halt or fit its retained graph prevents body execution. The resulting image seeds every trajectory. Every `turns` attempts (default 1), restore that image. Silent turns count. History, output history for `B`, cursor, control and bindings are turn-local. `scratch_slots=()` optionally lists RAM addresses whose writes are readable locally but restored on return. No slots are reserved.
* `commit_partial` carries completed RAM writes across output, step and pair stops. `commit_on_halt` and `rollback_on_resource_limit` are equivalent for the four current VM stops. Both keep the old image on any resource stop. All policies keep already emitted output, draw progression and work accounting. A full output cap counts as a resource stop even if the next instruction would halt.
* Compact reachable pairs after restoring scratch slots, including saved quoted code. Canonicalize equal subtrees and drop unreachable cells. If the candidate exceeds `retained_state_budget=16384` distinct cells, discard **all** its writes under every policy and flag `state_capped` independently of the VM stop. A row keeps only the base and current images per role, without saving arenas per turn. Retained graph storage is bounded independently of K. Compaction and reconstruction can cost O(budget + current arena size) per turn. Physical memory also includes source, temporary values, row bytes and per-attempt logs.
* Defaults are T=4095 row bytes, cap=256 output bytes per call, `row_step_budget=1048576`, `turn_step_budget=65536`, `pair_budget=65536`. Each call gets at most the remaining row work. Prelude and failed or discarded calls count. The reference uses a stack evaluator and immutable Python pairs. Numba executes each call with the compiled arena VM and compacts directly from its arena. Scheduling, policy and digesting run on the host in both. The original fast parallel v5 path remains available. No throughput gain is assumed.

### Input and events

`input_source="auto"` selects a finite input when supplied or the random comma stream. For `pack_batch`, `"finite_buffer"` requires a schedule and `"random"` requires its absence. Supply one shared `input_schedule` of buffers or per-row `buffers[row][attempt]`. A finite buffer holds up to 255 bytes. By default its entire contents are public, including unvisited addresses. Byte zero is true. Comma returns NIL at EOF. `B__` reads length and `B_i` indexes without advancing. Only successful comma reads enter `trace`. Without a buffer the public input is that trace. `C` draws never enter it. `indexed=False` and `emit_last=False` retain ordinary semantics. The examples enable both for finite kernels unless indicated.

`empty_event_policy="skip"` omits silent attempts. On the example above v5 gives [1,7,1,3]. With `retain_public_input`, queue complete public inputs, each with its own attempt and boundary, until an answer fits. Pending records can span a trajectory reset. Drop an unpaired suffix. Never split inputs. An ordinary answer may be truncated to the remaining positive capacity. Default `expose_inputs=True, mask_inputs=True` gives input mask 0, target mask 1. Disabling exposure omits input. Disabling masking supervises it. Random rows stop after `4 * turns` consecutive silent attempts, or after one silent attempt with `turns=1` and no comma or coin draw. Finite schedules end at exhaustion or budget.

`interact_batch(environments, agents, seeds, spec=..., initial_inputs=...)` runs one K-turn trajectory per row. The environment starts from its own `prelude`, the agent from `agent_prelude`. The first environment input is empty or the corresponding supplied private start message. Environment output becomes agent input, and the agent's action is the next environment input. Each role gets a separate snapshot and SplitMix64 seed stream. The body or environment starts from the row seed reduced mod 2⁶⁴. The agent starts from that seed XOR `0xD1B54A32D192ED03`. Each invocation including a supplied prelude takes the next stream output as its seed. Roles share the row work budget, never a RAM table or RNG cursor. No code can inspect another role's diagnostics.

The initial message must fit `message_limit` (1–255, default 255). Each emitted message is capped at `min(cap, message_limit)`. Empty messages still route. `observable_roles=("environment","agent")` controls visibility independently of routing. `supervised_roles=("agent",)` controls target masks. A complete visible exchange must fit atomically. Context-only exchanges follow the empty-event policy. Only exchanges with a supervised message flush pending context. The environment and agent use the same version and resource policy.

### Diagnostics

* `out`, `mask`, `role_ids` and `event_ids` align by byte. Role IDs 0/1 are public input/body, 2/3 environment/agent. Event IDs are consecutive from zero. `ends` are exclusive offsets. `attempts` and `n_inputs` align by event. Ordinary input and answer form one event. Each visible interaction message is a separate event, so two can share an attempt. `stats.episodes` counts retained events, including input-only writes. Inputs/outputs count context/answer bytes by layout. `supervised_bytes` counts actual mask ones.
* `telemetry.sources` records source length and SHA-256 up to the first F, plus caller attribution. `body_origin` and `agent_origin` default to unspecified and `prelude_origin` to supplied. Use natural only with known discovery provenance. All examples here are handwritten. `executions` identifies private setup and role, stop, commit, steps, pairs, retained cells, eval calls/depth, branch and coin counts, and finite positions. Reads before the first local write are matched to committed prior-turn or prelude writers, with resets and scratch restoration respected. Counts are distinct addresses per call. They do not establish causal dependence. The tests also remove persistence and change private laws under fixed seeds.
* `input_coverage` counts distinct finite positions visited per call divided by total finite input bytes. `complete_transition` is the fraction of committed body/role calls that halted. Undefined ratios are None. `frontier_diagnostics` in the demo takes the historical population frequencies and median steps from the cross-analysis definition and returns X/Y alongside behavioral probes. No trained-population coordinates are inferred from handpicked programs.
* `replay_digest` is SHA-256 over the protocol contract digest and entire result before adding the digest, using sorted compact JSON and hex byte strings. The contract covers the events/1 tag, effective spec, seed, source identities and schedule/start message. Replay with the same sources, arguments and telemetry schema. Changing a diagnostic field also changes the digest. Diagnostics and hashes are audit data and must stay outside learner inputs.

## Class 1 measurements

Each cell gives **source bytes / logical steps**. These are executable upper bounds conditional on a fixed interface. No claim of shortest possible source is made. The first seven legacy witnesses use seed 0 and five successful random commas with a literal count of five. The v5.1 programs receive those exact bytes as a finite buffer. Both quines reproduce their own full sources. Host parameters, F and schedule are excluded.

| Computation | v4.1 | v5.1 |
|---|---:|---:|
| Sequential map | 8 / 25 | 5 / 22 |
| Prefix sum | 13 / 50 | 10 / 47 |
| Sum | 18 / 46 | 14 / 42 |
| XOR | 18 / 46 | 14 / 42 |
| Horner, base two | 22 / 66 | 18 / 62 |
| Stack reverse | 18 / 56 | 12 / 50 |
| Zero count | 20 / 56 | 16 / 52 |
| Exact quine | 41 / 150 | 15 / 58 |

On [3,1,4,1,5] the scan `UB__W0+R0,` emits [3,4,8,9,14]. Appending `+0R0` with last-only emission returns just 14. Both use five dynamic pairs. These spellings also work with the v5 execution options.

| Further native witnesses | v5.1 bytes / steps | Verified behavior |
|---|---:|---|
| Indexed identity | 7 / 32 | [3,1,4,1,5] |
| Neighbor XOR | 13 / 62 | [1,7,0,1,1] |
| Balanced parentheses | 30 / 75 and 67 | Accept 0011, reject 0110. Exhaustive through length ten |
| Counting sort | 27 / 1598 | [255,3,0,3] → [0,3,3,255] |
| Nested stochastic evaluator | 22 / 23 at seed 0 | Depth 2, seeds 0 and 1 yield 2 and 1 |
| Toffoli / Fredkin | 12 / 22 and 15 / 22 | Each truth table and all eight inverse round trips |
| Obstacle paths / XOR | 17 + 4 setup / 246 each | Five grid rows, reset after four, changed recurrence by one edit |

The demo also checks both difference transforms and inverses, repeated calls to a row-specific function, vector sums and observable installs. The grid program `UB__W$?=,0+R$Rv$0` reads above and left in RAM. With setup `W0^0` its five answers are [1,1,1], [1,2,3], [1,0,3], [1,1,4], [1,1,1].

## Class 2 measurements

Source costs below separate the private program from the mutable body or bodies. Sharing a setup of L bytes over m distinct bodies adds L/m bytes per body before protocol costs. All costs are for the finite tasks in the demo. v4.1 has no native closed-loop or event protocol, so no fictitious legacy step counts are assigned.

| Witness | Setup + body bytes | Measured steps and interpretation |
|---|---:|---|
| Active design | 19 + 25 environment + 34 controller | 85–92. Fixed policy chooses 2 from [0,2]. Replies 2,3,4,5 imply held-out answers 7,8,14,15 for x=7 |
| Cumulative library | 0 + 47 | 111. Silent installs of increment and its double application, query 7 → 9, replace increment with decrement, query 7 → 5 |
| Self-modifying policy | 5 + 14 | 52. Feedback replaces executable RAM, yielding 4,2,6 on the three probes |
| Finite mixture | 21 + 47 | 168. Exact integer posterior weights for three deterministic programs |
| Signaling | 6 + 20 sender + 13 receiver | 154 and 153 at seeds 0 and 1. Calibration reveals the row's bit convention, then private coins and preceding feedback determine targets |
| Identification | 0 + 14 | 45. Prefer constant zero while consistent, switch to identity at [1,1], retain it at [0,0] |
| Reversible circuits | 0 + 12 or 15 | Reapply the gate to its full output. All binary triples recovered |

The active environment samples x, x+1, 2x or 2x+1 uniformly via `W0CC'$'^$C'+$$'^+$$`. Query 0 distinguishes two groups, query 2 distinguishes all four. The verified record at seed 0 is [0,2,2,5,7,15] with mask [0,0,1,0,0,1]. The fixed controller uses the observed reply in its predictor. The signaling convention is programmed and calibrated. Neither example demonstrates spontaneous emergence or a trained learner.

The mixture restricts the prior to `0`, `$` and `^$` applied to an argument. With alphabet size A their relative weights are A,A,1. Each observation multiplies a surviving weight by its exact-match indicator. On [0,0], [1,1], [0,0] the predictive mass of 1 at input 1 is 1/2, 1, 1. ByteLisp emits the unnormalized weights and the demo checks normalization with exact fractions. This finite library omits all other hypotheses and assumes realizable data.

## Mutation and prior cost

The uniform generator still samples 33 symbols including `F`. A particular sequence of L sampled symbols has mass `33^(-L)`. A forced terminator costs nothing. The demo reuses the v5 single-character mutation operator. For body lengths 1–63, insertion, deletion and substitution each have probability 1/3. Insertion samples 32 letters and substitution samples 31 alternatives at a uniformly chosen site. The empty body permits only insertion. At the 64-byte cap the generator chooses substitution or deletion.

Directed paths replay the choices through that same algorithm and compare both VMs on every intermediate. One path grows `,` into `UB__,` and then `UB__W0+R0,`. Changing `+` to `X` turns the prefix sum into a prefix XOR. Deleting `R` from the sum removes feedback. Other paths extend an indexed map into a neighbor rule and introduce a coin inside a nested evaluator. The demo also wraps expressions, splices a donor into a persistent vector update, and extends a quoted increment into a silent public install followed by a call on the next turn. These last steps change structure or execution settings and are reported separately from single edits.

Three operators run independently with NumPy seed 20261218, 128 proposals per parent, body cap 64. The six shared parents are the sum scan, neighbor XOR, nested stochastic evaluator, Dyck recognizer, obstacle sweep and the conditional `?B__0+D$,`. Same-arity substitution selects uniformly among eligible sites then peers. The only ternary operator is the conditional, so its root has no eligible peer. Crossover picks a uniform donor from those same parents, a uniform eligible recipient subtree and a uniform different fitting donor interval. Only complete intervals qualify.

Each proposal runs on [3,1,4,1,5], [0,255,1], [1,0,1,0] at seeds 0,1,2 with indexed unfold, last-only emission, T=32, 256 steps and 64 pairs. Outputs count distinct triples of byte strings across all draws, including capped and empty. Productive means all three halt with nonempty answers. Depth counts productive proposals reaching evaluation depth two or greater on at least one probe. Shape counts productive proposals matching parent lengths on all probes. Hit counts include repeated proposals.

| Operator | Draws | Bodies | Outputs | Productive | Depth | Shape |
|---|---:|---:|---:|---:|---:|---:|
| `one_edit` | 768 | 584 | 110 | 564 | 59 | 406 |
| `same_arity` | 768 | 466 | 77 | 641 | 91 | 600 |
| `crossover` | 768 | 568 | 118 | 605 | 78 | 573 |

Same-arity substitution preserved the most output shapes. Crossover reached the most distinct output triples. These observations describe the six selected neighborhoods. They do not establish a training benefit or population-wide discovery rate.

## Reproduction

From the v5.1 worktree, with the existing interpreter and Numba installed, run

```sh
python -m pytest -q
python examples/frontier_v51_mutations.py
```
