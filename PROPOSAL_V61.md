# ByteLisp v6.1 experimental · writable memory

**Can an earlier public byte change a later answer through program-written RAM?** This release makes the question executable. All nine [handwritten witnesses](examples/frontier_v61_mutations.py) pass the paired test. A reader of an environment-supplied byte fails it. Spontaneous discovery and training benefit remain open.

## Design

The [v6 language](PROPOSAL_V6.md) is unchanged. `version_spec("v6.1") == version_spec("v6")`, including the order of all 33 body symbols and `F`. No new symbols, reserved addresses or fold semantics. An ordinary `J` accumulator is local to the expression. A program can persist the result with `W`. Both interpreters and the CLI accept v6.1. Existing entry points keep their prior version defaults.

| Observed obstacle | v6.1 intervention |
|---|---|
| A private `W0,` gives a free source of variation | Isolate setup by default. Explicit preload experiments retain independent writer attribution. |
| Unvisited finite bytes consume context, silent writes lose their inputs, dense rows get more targets | Pack accessed positions, retain silent context within a trajectory, offer a separate matched reward mask. |
| Address coordination and a clean first halt are difficult to discover | Support multi-write schedules, compare partial carry with rollback and replay short mutation paths. |
| Reads, syntax and even working folds can overstate useful memory | Pair earlier-input changes with independent suppression and reset controls. Compare actual later VM output. |

## Public API

The same calls work with `bytelisp` and `bytelisp_numba`. The latter executes the compiled VM for each transition. Both share scheduling, transaction policy, classification and hashing.

```python
from bytelisp_numba import EpisodeSpec, diagnose_memory, pack_batch, run_transition

p = "?=,0AW,,R,"
s = EpisodeSpec(version="v6.1", turns=3, prelude="W0,", target_budget=1,
                input_schedule=([0, 4, 37], [0, 9, 82], [1, 4]))
row, = pack_batch([p], [0], spec=s)
assert list(row["out"]) == [0, 4, 37, 0, 9, 82, 1, 4, 37]
assert row["ends"] == [3, 6, 9]
assert row["reward_mask"] == bytes(8) + b"\x01"
assert row["snapshots"]["body"].program_slots == (4, 9)
d = diagnose_memory(p, spec=s, change_turn=0, replacement=[0, 4, 38])
assert d["useful_writable_memory"]
assert not diagnose_memory(p, spec=s, change_turn=1)["useful_writable_memory"]

_, ram = run_transition("AW0,", buffer=[7], spec=s)
r, _ = run_transition("R0", snapshot=ram, spec=s)
assert r["out"] == bytes([7]) and r["cross_turn_reads"] == [0]
```

### State and packing

* `EpisodeSpec(version="v6.1")` defaults to two attempts per trajectory, `retain_public_input`, `prelude_mode="isolated"`, `input_exposure="accessed"` and the inherited `commit_partial`. Set `turns=3` for write/write/query, 4 for two queries, or 1 for independent calls. Silent calls still advance the turn. New trajectories restore the role's base image and discard unanswered pending context. Only a later answer in that trajectory can flush a silent prefix. A final partial trajectory can contribute answers.
* Both private preludes execute once with the usual seeds, work limits and failure checks. Isolation records a setup digest and starts the role with empty RAM. `prelude_mode="preload"` explicitly restores the private image, including on resets. There is no implicit initializer. `run_transition` is one call from a caller-supplied snapshot. Supply `reset_base` for a nonempty reset image. Row setup belongs to the batch APIs.
* Partial carry retains completed writes on step, pair and output stops. `commit_on_halt` and `rollback_on_resource_limit` discard them. A full output cap is a stop. Scratch addresses revert on return. A retained graph overflow always rolls back the transaction. Emitted bytes and spent work survive rollback.
* Finite buffers reach the VM intact. By default the public prefix contains each successfully visited position once in source order, including indexed `B` access. `B__` reads length alone and contributes no positions. This can hide lengths and indices or reveal access patterns. Choose `input_exposure="full"` for full public data. Random commas still expose their trace. `expose_inputs=False` omits the prefix. Inputs are masked unless `mask_inputs=False`. Only ordinary output can be truncated to fit `T`.
* `interact_batch` retains full routed messages and atomic exchanges. Role visibility and supervision govern packing. Each role has its own base and writer identities. Both intervention flags apply to both roles. Reset leaves message routing intact, so interaction alone cannot establish RAM dependence.
* `target_budget=B` selects the first B mask ones in a separate `reward_mask`. With no budget it copies `mask`. Use this view and divisor B for a matched-target reward. Short rows receive no duplication or rescaling to their actual count. Inspect `reward_targets`, `target_shortfall` and `supervised_bytes`. Context and work limits remain hard. This library supplies accounting and masks only. External learner loss and reward code are unchanged.

### Provenance and counterfactuals

Snapshots carry disjoint `program_slots` and `prelude_slots`, including writes of NIL. Untagged externally supplied values have unknown provenance. `snapshots` contains each executed role's last post-policy image, even for an unpacked attempt. Per-call `prelude_reads` and `cross_turn_reads` classify reads before a local write. `local_reads` tracks reads after a local write. Both can contain the same address. `program_reads` is the union of local and cross-turn program reads. Aggregate counts sum distinct addresses per nonprivate call. `distinct_program_written_slots` counts role/address pairs touched, including scratch or rolled-back writes. Committed, partial, rolled-back and suppressed write-turn counts distinguish their outcomes. Partial commits are included in committed turns.

`diagnose_memory(program, inputs, seed=0, change_turn=0, replacement=..., target_turn=..., spec=...)` takes one finite trajectory, either directly or via the spec. Indices start at zero. Without a spec it infers K. Default perturbation flips the last byte's low bit. Supply a different buffer explicitly for an empty turn. The default target is the last turn.

Each of three modes runs the original and perturbed schedule with the same private setup and per-call seeds. The target buffer stays fixed.

1. Baseline must produce different target outputs.
2. `suppress_writes=True` evaluates both operands and returns the value while skipping every nonprivate store, including within nested code. The two target outputs must now agree.
3. `reset_between_turns=True` restores the same base before each call. The target outputs must agree here too.

The helper reports the three checks, `conclusive`, `useful_writable_memory` and all six replays under `trials`. Missing or capped targets make the result inconclusive and prevent a positive. Earlier capped turns follow the requested policy. The probe compares raw outputs before packing, independent of `T` and reward masks. A positive establishes a causal effect for that perturbation. It does not establish correctness on new inputs. A negative can miss a different address or input-dependent branch.

Rows hash the effective contract under `ByteLisp/events/2`, including source identities, schedule and seed, then the full result including masks, writer metadata and final images. Probe digests cover the contract, executions, answers and final snapshot. Keep diagnostics private. Historical v5.1/v6 rows retain their events/1 fields and digests.

## Executable checks

| Witness | Observed result |
|---|---|
| Silent register | Store 37, retrieve 37 |
| Two addresses, four turns | Store 37 at 4 and 82 at 9, retrieve both in order |
| Two three-turn probes | Query 4 gives 37, query 9 gives 82. Perturbing the unqueried value has no effect |
| Conditional overwrite, rollback and partial carry | A completed overwrite returns 73 on query. At output cap 2 the strict policy preserves 21 and partial carry returns 73 |
| Indirection | Store 4 → 9 and 9 → 82, then `RR,` yields 82 |
| Two fold updates and a query | `?=,0AW0JvB__R0+D$,R0` accumulates [3,1] and [4,1,5] to 14 |

With a preloaded byte, only the last program in this directed insertion chain passed on [1,37] then an empty query.

```text
R0 → ,R0 → 0,R0 → W0,R0 → AW0,R0 → ,AW0,R0 → ?,AW0,R0
```

All 320 single substitutions of the prepared arithmetic precursor `?=,0A+0,R0` yielded one causal hit, `?=,0AW0,R0`. Editing the read address and then the write address reached `?=,0AW,,R,`. Only the final program passed the nonzero-key probe. Grafting the fold into the write's value operand restored earlier-input dependence after a second update. The standalone fold and the overwrite-only parent failed that probe.

### Open experimental questions

Does isolating setup increase genuine retrieval under a learned generator? Does accessed-only exposure preserve enough information for indexed tasks? Does the first-B reward view bias selection toward early targets? Do partial writes favor capped emitters? These directed examples measure local reachability and implementation parity. They provide no training or throughput measurements.

### Reproduction

```sh
python -m pytest -q
python examples/frontier_v61_mutations.py
```
