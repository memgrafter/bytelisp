"""ByteLisp v6.1 protocol, causal controls and complete Python/Numba replay equality."""
from dataclasses import replace
import random

import pytest

import bytelisp as bl
import bytelisp_numba as nb
from examples import frontier_v61_mutations as demo

both = demo.both
V = "v6.1"


def spec(**kw):
    return bl.EpisodeSpec(version=V, **kw)


def pack(program, inputs, **kw):
    row, = both("pack_batch", [program], [0], spec=spec(input_schedule=inputs, **kw))
    return row


def test_legacy_contract():
    assert bl.version_spec(V) == bl.version_spec("v6")
    assert bl.table_size(V) == 256
    assert bl.EpisodeSpec().version == "v5.1"
    for v, digest in (
        ("v5.1", "130474751bbce4d1d8674a92202c72743232ec197edc181350c55eacc8f3d66e"),
        ("v6", "4d8ee188d208feadd544b1dac294c28f74ef710e24e8c19e9a63ba7d662fddda"),
    ):
        old = bl.EpisodeSpec(version=v)
        assert old.turns == 1 and old.empty_event_policy == "skip"
        row, = both("pack_batch", ["R0"], [0], version=v, prelude="W0,", input_schedule=([1],))
        assert row["replay_digest"] == digest
        assert "reward_mask" not in row and "snapshots" not in row
    with pytest.raises(ValueError):
        spec(turns=2.5)
    assert spec().turns == 2 and spec().empty_event_policy == "retain_public_input"
    assert spec().prelude_mode == "isolated" and spec().input_exposure == "accessed"
    assert both("run_traced", "JB__0+D$,", version=V, buffer=[7, 9])["out"] == bytes([16])
    assert nb.run_batch(["J^00^D$"], [0], version=V)["out"][0, 0] == 1


@pytest.mark.parametrize("kw", [
    dict(prelude_mode="shared"), dict(input_exposure="trace"), dict(target_budget=0),
    dict(target_budget=True), dict(reset_between_turns=1), dict(suppress_writes="no")
])
def test_validation(kw):
    with pytest.raises(ValueError):
        spec(**kw)
    with pytest.raises(ValueError):
        bl.EpisodeSpec(version="v6", **kw)


def test_turn_order_scratch_and_w_suppression():
    before = bl.RAMSnapshot(slots=(41,) + (-1,) * 255, prelude_slots=(0,))
    options = dict(buffer=[7], snapshot=before)
    for suppressed, scratch in ((False, ()), (True, ()), (False, (0,))):
        s = spec(suppress_writes=suppressed, scratch_slots=scratch)
        r, table = both("run_transition", "R0W0,R0", spec=s, **options)
        assert r["out"] == bytes([41, 7, 41 if suppressed else 7])
        assert r["trace"] == bytes([7]) and r["prelude_reads"] == [0]
        assert r["program_reads"] == r["local_reads"] == ([] if suppressed else [0])
        assert r["suppressed_slots"] == ([0] if suppressed else [])
        if suppressed or scratch:
            assert table == before and not r["committed_slots"]
        else:
            assert table.program_slots == (0,) and not table.prelude_slots
            assert table.slots[0] == 7 and r["committed_slots"] == [0]
            read, _ = both("run_transition", "R0", spec=s, snapshot=table)
            assert read["cross_turn_reads"] == [0]
            reset, restored = both("run_transition", "R0", spec=replace(s, reset_between_turns=True),
                                   snapshot=table, reset_base=before)
            assert restored == before and reset["prelude_reads"] == [0]
    _, nil = both("run_transition", "W0_", spec=spec(), snapshot=before)
    assert nil.program_slots == (0,) and nil.slots[0] == -1
    with pytest.raises(ValueError):
        replace(nil, prelude_slots=(0,))


@pytest.mark.parametrize("program,limits,stop", [
    ("W0,0", dict(cap=1), bl.OUTPUT),
    ("W0,:0", dict(turn_step_budget=10), bl.STEPS),
    ("W0,.00", dict(pair_budget=0), bl.MEMORY),
])
def test_partial_and_rollback(program, limits, stop):
    for policy in ("commit_on_halt", "rollback_on_resource_limit", "commit_partial"):
        s = spec(transition_commit=policy, **limits)
        r, table = both("run_transition", program, buffer=[83], spec=s)
        partial = policy == "commit_partial"
        assert r["stop"] == stop and r["committed"] == partial
        assert table.slots[0] == (83 if partial else -1)
        assert r["committed_slots" if partial else "rolled_back_slots"] == [0]
    r, table = both("run_transition", "W0.00", spec=spec(retained_state_budget=0))
    assert r["state_capped"] and r["rolled_back_slots"] == [0] and table == bl.RAMSnapshot()


@pytest.mark.parametrize("turns", (2, 3, 4))
def test_silent_trajectories_and_budget(turns):
    inputs = [[0, 37, 255]] * (turns - 1) + [[1, 91, 92]]
    row = pack(demo.SINGLE, inputs * 2, turns=turns, target_budget=1)
    assert row["out"] == (bytes([0, 37]) * (turns - 1) + bytes([1, 37])) * 2
    assert row["mask"] == (bytes(2 * turns - 1) + b"\1") * 2
    assert row["ends"] == list(range(2, len(row["out"]) + 1, 2))
    assert row["attempts"] == list(range(2 * turns))
    assert row["n_inputs"] == ([2] * (turns - 1) + [1]) * 2
    assert row["reward_mask"] == row["mask"][:2 * turns] + bytes(2 * turns)
    t = row["telemetry"]
    assert t["supervised_bytes"] == t["cross_turn_reads"] == 2
    assert t["reward_targets"] == 1 and t["target_shortfall"] == 0
    assert t["distinct_program_written_slots"] == 1
    assert t["committed_write_turns"] == 2 * (turns - 1)
    full = pack(demo.SINGLE, inputs, turns=turns, input_exposure="full", target_budget=4)
    assert full["stats"]["inputs"] == 3 * turns
    assert full["telemetry"]["target_shortfall"] == 3
    assert pack(demo.SINGLE, inputs, turns=turns, T=2 * turns - 1)["out"] == b""
    assert pack(demo.SINGLE, inputs, turns=turns, reset_between_turns=True)["out"] == b""
    assert pack(demo.SINGLE, inputs, turns=turns, suppress_writes=True)["out"] == b""
    assert pack(demo.SINGLE, inputs, turns=turns, expose_inputs=False)["out"] == bytes([37])
    assert pack(demo.SINGLE, inputs, turns=turns, empty_event_policy="skip")["out"] == bytes([1, 37])
    assert pack(demo.SINGLE, inputs, turns=turns, mask_inputs=False)["mask"] == bytes([1] * (2 * turns))


def test_exposure_and_replay():
    data = [[31, 42, 53, 64]]
    row = pack("B_^^0,B_^^0", data)
    assert row["out"] == bytes([31, 53, 53, 31, 53])
    assert row["telemetry"]["executions"][0]["positions"] == [0, 2]
    assert pack("0", data)["out"] == bytes([0])
    assert pack("0", data, input_exposure="full")["out"] == bytes(data[0] + [0])
    assert pack("0", data, T=0)["telemetry"]["reward_targets"] == 0
    zero = pack("0", data, target_budget=1)
    assert zero == both("pack_batch", ["0"], [0], version=V, buffers=[data], target_budget=1)[0]
    assert zero["replay_digest"] != pack("0", data)["replay_digest"]
    assert zero["replay_digest"] != pack("0", [[31, 43, 53, 64]], target_budget=1)["replay_digest"]
    # Drop unpaired context on a trajectory boundary, and at the end of a partial trajectory.
    row = pack(demo.SINGLE, [[0, 2], [0, 3], [0, 4], [1], [0, 9]])
    assert row["attempts"] == [2, 3] and row["out"] == bytes([0, 4, 1, 4])
    rand, = both("pack_batch", [","], [3], version=V, input_source="random", T=10)
    assert rand["out"][::2] == rand["out"][1::2]


@pytest.mark.parametrize("turns", (2, 3, 4))
@pytest.mark.parametrize("mode", ("isolated", "preload"))
def test_role_routing_and_counterfactuals(turns, mode):
    s = spec(turns=turns, prelude="W0^0", agent_prelude="W0^^0", prelude_mode=mode,
             target_budget=1, message_limit=8)
    args = ["W0+R0^0"], ["W0+R0,"], [7]
    row, = both("interact_batch", *args, spec=s)
    t = row["telemetry"]
    assert t["cross_turn_reads"] == 2 * (turns - 1) and t["distinct_program_written_slots"] == 2
    assert t["prelude_reads"] == (2 if mode == "preload" else 0)
    assert row["out"][:2] == (bytes([2, 4]) if mode == "preload" else bytes([1, 1]))
    assert row["role_ids"] == bytes([2, 3] * turns) and row["mask"] == bytes([0, 1] * turns)
    assert row["ends"] == list(range(1, 2 * turns + 1))
    assert row["reward_mask"] == bytes([0, 1]) + bytes(2 * turns - 2)
    suppressed, = both("interact_batch", *args, spec=replace(s, suppress_writes=True))
    reset, = both("interact_batch", *args, spec=replace(s, reset_between_turns=True))
    assert suppressed["out"] == reset["out"] == row["out"][:2] * turns
    assert suppressed["telemetry"]["suppressed_write_turns"] == 2 * turns
    assert suppressed["telemetry"]["committed_write_turns"] == reset["telemetry"]["cross_turn_reads"] == 0
    assert suppressed["snapshots"]["agent"].slots[0] == (2 if mode == "preload" else -1)
    assert reset["snapshots"]["agent"].program_slots == (0,)
    assert both("interact_batch", *args, spec=replace(s, T=3))[0]["out"] == row["out"][:2]


@pytest.mark.parametrize("case", demo.CASES, ids=lambda c: c.name)
def test_witness(case):
    row, d = demo.verify(case)
    assert d["conclusive"] and d["public_input_sensitive"]
    assert d["w_suppression_eliminates_effect"] and d["reset_eliminates_effect"]
    assert row["telemetry"]["distinct_program_written_slots"] >= 1


def test_classifier_controls_and_failed_observations():
    data = [[0, 17], [1]]
    for mode in ("isolated", "preload"):
        s = spec(prelude="W0,", prelude_mode=mode)
        for p in ("R0", "W0,", "C,R0", "W0,R0", "JB__0+D$,"):
            d = both("diagnose_memory", p, data, seed=42, spec=s)
            assert d["conclusive"] and not d["useful_writable_memory"]
        a = pack("R0", data, prelude="W0,", prelude_mode=mode)
        assert a["telemetry"]["program_reads"] == 0
        assert a["telemetry"]["prelude_reads"] == (2 if mode == "preload" else 0)
        d = both("diagnose_memory", demo.SINGLE, data, seed=42, spec=s, replacement=[0, 29])
        assert d["useful_writable_memory"]
        assert len({r["executions"][0]["setup_digest"] for pair in d["trials"].values() for r in pair}) == 1
        assert d["trials"]["baseline"][1]["outputs"] == (b"", bytes([29]))
    for s in (spec(row_step_budget=1), spec(cap=1), spec(prelude=":0", turn_step_budget=10)):
        d = both("diagnose_memory", demo.SINGLE, data, spec=s)
        assert not d["conclusive"] and not d["useful_writable_memory"]
    # An unrelated earlier write must not get credit for the requested address.
    d = both("diagnose_memory", demo.STORE, demo.TWO_WRITES + ([1, 9],), change_turn=0)
    assert d["conclusive"] and not d["useful_writable_memory"]
    scheduled = spec(input_schedule=data)
    assert both("diagnose_memory", demo.SINGLE, spec=scheduled) == both("diagnose_memory", demo.SINGLE, data)
    for opts in (dict(spec=scheduled), dict(change_turn=1), dict(target_turn=0), dict(replacement=data[0]),
                 dict(spec=spec(suppress_writes=True)), dict(spec=spec(turns=1))):
        with pytest.raises(ValueError):
            bl.diagnose_memory(demo.SINGLE, data, **opts)


def test_prelude_shadowing_and_same_turn_reads():
    opts = dict(prelude="W0,", prelude_mode="preload")
    row = pack("R0W0,R0", [[7], [8]], **opts)
    t = row["telemetry"]
    assert t["prelude_reads"] == 1 and t["cross_turn_reads"] == 1
    assert t["local_reads"] == 2 and t["program_reads"] == 2
    assert t["executions"][-1]["local_reads"] == t["executions"][-1]["cross_turn_reads"] == [0]
    assert row["snapshots"]["body"].program_slots == (0,)
    # A failed overwrite of an existing program value must preserve its writer too.
    row, _ = demo.verify(next(case for case in demo.CASES if case.name == "rollback"))
    assert row["telemetry"]["executions"][-1]["cross_turn_reads"] == [0]
    assert row["snapshots"]["body"].slots[0] == 21


def test_mutations():
    chain = demo.insertion_path()
    assert chain[0] == ("R0", False) and chain[-1] == ("?,AW0,R0", True)
    assert all(b[1:] == a for (a, _), (b, _) in zip(chain, chain[1:]))
    draws, hits, path, graft = demo.traversals()
    assert draws == 320 and hits == [demo.SINGLE] and graft == demo.UPDATE
    assert all(len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1 for a, b in zip(path, path[1:]))


@pytest.mark.parametrize("turns", (2, 3, 4))
def test_randomized_replays(turns):
    rng = random.Random(6140 + turns)
    alphabet = bl.version_spec(V)[0] + "WWR0,,J?!"
    for i in range(100):
        p = "".join(rng.choices(alphabet, k=rng.randrange(1, 42)))
        q = "".join(rng.choices(alphabet, k=rng.randrange(1, 24)))
        seed = rng.getrandbits(64)
        inputs = [rng.randbytes(rng.randrange(1, 9)) for _ in range(turns)]
        s = spec(turns=turns, cap=rng.randrange(1, 15), turn_step_budget=120, row_step_budget=550,
                 pair_budget=24, retained_state_budget=rng.randrange(12), scratch_slots=(1, 2),
                 prelude="W0,W^0.0,", agent_prelude="W0,", indexed=bool(i & 1), emit_last=bool(i & 2),
                 input_exposure=rng.choice(("full", "accessed")), target_budget=rng.randrange(1, 12),
                 prelude_mode=rng.choice(("preload", "isolated")),
                 transition_commit=rng.choice(("commit_partial", "commit_on_halt")))
        for flags in ({}, dict(suppress_writes=True), dict(reset_between_turns=True)):
            mode = replace(s, **flags)
            both("pack_batch", [p], [seed], spec=mode, buffers=[inputs * 2])
            both("interact_batch", [p], [q], [seed], spec=mode, initial_inputs=[inputs[0]])
            table = bl.RAMSnapshot()
            for buf in inputs:
                _, table = both("run_transition", p, seed, spec=mode, snapshot=table, buffer=buf)
        both("diagnose_memory", p, inputs, spec=s, seed=seed, change_turn=rng.randrange(turns - 1))
