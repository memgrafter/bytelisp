"""Cross-backend conformance, transaction boundaries and behavioral checks."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest

import bytelisp as bl
import bytelisp_numba as nb
from examples import frontier_v6_mutations as demo


def both(name, *args, **kw):
    result = getattr(bl, name)(*args, **kw)
    assert result == getattr(nb, name)(*args, **kw), (name, args, kw)
    return result


def fold(p, data=b"", **kw):
    return both("run_traced", p, buffer=data, version="v6", **kw)


def row(p, inputs=None, **opts):
    return both("pack_batch", [p], [0], spec=bl.EpisodeSpec(input_schedule=inputs, **opts))[0]


def test_alphabets_and_version_gating():
    assert bl.version_spec("v4.1") == bl.version_spec("v5") == bl.version_spec("v5.1")
    old, _, arity = bl.version_spec("v5.1")
    assert len(old) == 32
    assert bl.version_spec("v6") == (old+"J", old+"JF", {**arity, "J":3})
    assert "J" not in bl.ARITY
    for v in ("v4.1", "v5", "v5.1"):
        with pytest.raises(KeyError):
            bl.parse("J", v)
        with pytest.raises(ValueError):
            nb.encode_programs(["J"], v)
        assert bl.table_size(v) == 256
    assert bl.parse("JF?", "v6") == bl.parse("J___", "v6")
    assert fold("J")["out"] == b""
    for symbol in bl.version_spec("v6")[1]:
        fold(symbol, T=5, max_steps=50, max_pairs=4)


@pytest.mark.parametrize("v", demo.VERSIONS)
def test_randomized_backends(v):
    rng = random.Random(103)
    alphabet = bl.version_spec(v)[0] + ("JJJ" if v == "v6" else "") + "U$!W,?"
    ps = ["".join(rng.choices(alphabet, k=rng.randrange(52))) for _ in range(600)]
    seeds = [rng.getrandbits(64) for p in ps]
    schedules = [[rng.randbytes(rng.randrange(10)) for _ in range(3)] for p in ps]
    limits = dict(T=16, max_steps=310, max_pairs=38)
    fast = nb.run_batch(ps, seeds, version=v, **limits)
    for i, p in enumerate(ps):
        r = both("run_traced", p, seeds[i], version=v, **limits)
        assert r["out"] == bytes(fast["out"][i, :fast["n_out"][i]])
        assert all(r[k] == fast[k][i] for k in ("steps","stop","pairs","max_depth"))
        if v == "v5.1":
            old = bl.run_traced(p, seeds[i], version="v5", **limits)
            assert old == {k:r[k] for k in old}
        both("run_traced", p, seeds[i], version=v, buffer=schedules[i][0],
             indexed=bool(i&1), emit_last=bool(i&2), T=i%31, max_steps=i%300, max_pairs=i%25)
    s = bl.EpisodeSpec(version=v, turns=3, indexed=True, emit_last=True, prelude="W0'^$",
                       T=48, cap=12, pair_budget=18, retained_state_budget=8, turn_step_budget=240,
                       empty_event_policy="retain_public_input")
    both("pack_batch", ps, seeds, spec=s, buffers=schedules)
    both("interact_batch", ps[:60], ps[60:120], seeds[:60], spec=s)


def test_native_round_fold_provenance():
    ps = ["W0'J$0+D$A$", "!R0^^^^0", "J^^0_.$D$"]
    seeds = np.arange(6, dtype=np.uint64).reshape(3,2)
    opts = dict(T=24, version="v6", max_steps=2000, max_pairs=100)
    a = nb.run_round_reference(ps, seeds, **opts)
    b = nb.run_round_batch(ps, seeds, **opts)
    for k in ("out","steps","pairs","stop","max_depth","n_out"):
        assert np.array_equal(a[k], b[k])
    assert a["image"].equals(b["image"]) and a["telemetry"] == b["telemetry"]
    assert a["out"][1,0,0] == 6


def test_j_evaluation_order_and_scope():
    assert fold("J0,,", [5,6])["trace"] == b"\x05"
    assert fold("J.00,,", [9])["out"] == b"\x09"
    assert fold("J,,+D$,", [2,10,3,9])["out"] == bytes([22])
    assert fold("J^^^00+D$A$")["out"] == bytes([3])
    assert fold("!'.J$$^D$$^^0")["out"] == bytes([4,2])
    assert fold("U^^^0J^0$^D$", indexed=True)["out"] == bytes([1,2,3])
    assert fold("J^^0_..A$U^^0$D$", indexed=True)["out"] == bytes([1,0,1,0,0,1])
    assert fold("J^^00J^^0D$^D$")["out"] == bytes([4])
    assert fold("!J^^0'^$D$,", [10])["out"] == bytes([11])
    assert fold("JB___.,D$", [3,1,5])["out"] == bytes([5,1,3])
    assert fold("JB__0+D$,", [255,1])["out"] == bytes([0])
    assert fold("JB__0+D$,")["out"] == bytes([0])
    # Draws and slot writes in the initializer happen even for a NIL count.
    r = fold("J_W0,C00R0", [42])
    assert r["out"] == bytes([42,42]) and r["coins"] == r["fold_iterations"] == 0


def test_exact_step_pair_boundary():
    # statement, J, ^, 0, initial 0, iteration, body, emission, end
    for steps in range(10):
        r = fold("J^00$", max_steps=steps)
        assert r["pairs"] == int(steps >= 6)
        assert r["steps"] == steps
    r = fold("J^000", max_steps=9)
    assert (r["steps"],r["stop"],r["pairs"]) == (9,bl.HALT,1)
    assert fold("J^000", max_steps=5, max_pairs=0)["stop"] == bl.STEPS
    assert fold("J^000", max_steps=6, max_pairs=0)["stop"] == bl.MEMORY
    assert fold("J^^00^D$", max_pairs=1)["fold_iterations"] == 1
    assert fold("0J^^00^D$", T=1)["fold_iterations"] == 0
    assert fold("'J000")["fold_iterations"] == 0
    assert fold("Jv00^D$")["fold_iterations"] == 255


@pytest.mark.parametrize("policy", ["commit_partial","commit_on_halt","rollback_on_resource_limit"])
@pytest.mark.parametrize("p,limits,stop", [
    ("W0^0", dict(cap=1), bl.OUTPUT),
    ("W0^0:0", dict(turn_step_budget=13), bl.STEPS),
    ("W0^0.00", dict(pair_budget=0), bl.MEMORY),
])
def test_commits(policy, p, limits, stop):
    spec = bl.EpisodeSpec(transition_commit=policy, **limits)
    r, snap = both("run_transition", p, spec=spec)
    assert r["stop"] == stop and r["out"][0] == 1
    assert r["committed"] == (policy == "commit_partial")
    assert snap.slots[0] == (1 if r["committed"] else -1)


def test_skip_pending_and_atomic_public_context():
    p = "?=,0AW0,R0"
    schedule = [[0,7],[1],[0,3],[1]]
    skip = row(p, schedule, turns=2)
    assert list(skip["out"]) == [1,7,1,3] and skip["attempts"] == [1,3]
    opts = dict(turns=2, empty_event_policy="retain_public_input")
    keep = row(p, schedule, **opts)
    assert list(keep["out"]) == [0,7,1,7,0,3,1,3]
    assert keep["ends"] == [2,4,6,8] and keep["attempts"] == [0,1,2,3]
    assert keep["n_inputs"] == [2,1,2,1] and keep["stats"]["inputs"] == 6
    assert keep["mask"] == bytes([0,0,0,1]*2)
    assert keep["role_ids"] == keep["mask"] and keep["event_ids"] == [0,0,1,1,2,2,3,3]
    assert row(p, schedule, T=7, **opts)["out"] == keep["out"][:4]
    assert row(p, schedule, T=3, **opts)["ends"] == []
    assert row(p, [[0,4]], **opts)["out"] == b""
    assert row(p, schedule, mask_inputs=False, **opts)["mask"] == bytes([1]*8)
    assert row(p, schedule, expose_inputs=False, **opts)["out"] == bytes([7,3])


def test_snapshot_fork_scratch_and_retention():
    s = bl.EpisodeSpec(retained_state_budget=2)
    r, base = both("run_transition", "W0'^$W^0'^$", spec=s)
    assert r["retained_pairs"] == 2  # canonical DAG shares both cells
    r, left = both("run_transition", "W0'v$", spec=s, snapshot=base)
    assert r["state_capped"] and not r["committed"] and left == base
    r, right = both("run_transition", "W0^0W^00", spec=replace(s,scratch_slots=(0,)), snapshot=base)
    assert base.slots[0] == base.slots[1] == right.slots[0] and right.slots[1] == 0
    r, _ = both("run_transition", "W0^0R0", spec=replace(s,scratch_slots=(0,)), snapshot=base)
    assert list(r["out"]) == [1,1]
    for i in range(200):
        r, right = both("run_transition", "W0.,_", buffer=[i], spec=s, snapshot=right)
        assert len(right.cells) == 1
    r = row("AW0.,R0", [[i] for i in range(100)], turns=100, retained_state_budget=5)
    assert r["telemetry"]["state_caps"] == 95
    assert r["telemetry"]["peak_retained_pairs"] == 5
    assert r["stats"]["pairs"] == 100
    assert row("0", [[]], prelude="W0'^$", retained_state_budget=1)["out"] == b""
    assert row("0", [[]], prelude=":0", row_step_budget=80)["stats"]["steps"] == 80


def test_routing_limits_replay_and_privacy():
    spec = bl.EpisodeSpec(prelude="W0^0", agent_prelude="W0^^0", turns=3, body_origin="natural")
    args = ["W0+R0,"], ["W0+R0,"], [3]
    a, = both("interact_batch", *args, spec=spec)
    assert list(a["out"]) == [1,3,4,7,11,18]
    assert a["role_ids"] == bytes([2,3]*3) and a["mask"] == bytes([0,1]*3)
    assert a["ends"] == [1,2,3,4,5,6] and a["event_ids"] == list(range(6))
    assert a["attempts"] == [0,0,1,1,2,2]
    assert len(a["replay_digest"]) == 64 and a == bl.interact_batch(*args,spec=spec)[0]
    assert a["telemetry"]["sources"]["environment"]["origin"] == "natural"
    assert a["telemetry"]["sources"]["environment_prelude"]["origin"] == "supplied"
    b, = both("interact_batch", *args, spec=replace(spec,observable_roles=("agent",)))
    assert b["out"] == a["out"][1::2] and b["replay_digest"] != a["replay_digest"]
    c, = both("interact_batch", *args, spec=replace(spec,T=5))
    assert c["out"] == a["out"][:4]
    d, = both("interact_batch", ["N,0"], ["B__"], [0], turns=1, initial_inputs=[[7]], message_limit=3)
    assert d["out"] == bytes([0,0,0,3])
    e, = both("interact_batch", ["0"], ["R0"], [0], prelude="W0,", turns=4)
    assert e["out"] == b""  # No access to the other role's slot.
    f, = both("interact_batch", ["0"], ["0"], [0], row_step_budget=4)
    assert f["out"] == b"" and f["stats"]["steps"] == 4


def test_protocol_validation():
    for kw in (dict(version="v5"), dict(turns=0), dict(pair_budget=-1),
               dict(retained_state_budget=-1), dict(transition_commit="maybe"),
               dict(message_limit=256), dict(empty_event_policy="bad"), dict(scratch_slots=[256])):
        with pytest.raises(ValueError):
            bl.EpisodeSpec(**kw)
    with pytest.raises(ValueError):
        bl.RAMSnapshot(cells=((256,-1),))
    with pytest.raises(ValueError):
        row("0", input_source="finite_buffer")
    assert both("pack_batch", [], [], version="v6") == []
    assert row("B__?=,_^00", [[]])["out"] == bytes([0,1])
    assert row("C0^0", T=8)["n_inputs"] == [0]*8
    assert row("0", [[]], T=0)["out"] == b""


def test_dyck_and_reversible_transforms():
    for n in range(11):
        for x in product(range(2), repeat=n):
            depth = 0
            valid = True
            for c in x:
                depth += 1 if c == 0 else -1
                valid &= depth >= 0
            assert demo.check(demo.DYCK,"v5.1",x)["out"] == bytes([valid and not depth])
    for n in range(6):
        for x in product((0,1,255), repeat=n):
            for enc, dec in [("UB__X,B_v$","UB__W0XR0,"),("UB__-B_$B_v$","UB__W0+R0,")]:
                y = demo.check(enc, "v6", x)["out"]
                assert demo.check(dec, "v6", y)["out"] == bytes(x)


def test_fold_equivalence_and_mutation():
    rng = random.Random(7)
    for case in demo.CASES:
        if len(case) == 5:
            for n in (0,1,3,50,255):
                data = rng.randbytes(n)
                a = demo.check(case[3],"v5.1",data)
                b = demo.check(case[4],"v6",data)
                assert a["out"] == b["out"] and a["trace"] == b["trace"]
                assert a["stop"] == b["stop"] == bl.HALT
    alphabet, _, arity = bl.version_spec("v6")
    assert demo.same_arity("?", np.random.default_rng(0), arity) == "J"
    assert demo.same_arity("J", np.random.default_rng(0), arity) == "?"
    assert list(demo.spans("J00+,,", arity))[0] == (0,6)
    assert list(demo.spans("J00", arity)) == [(1,2),(2,3)]


def test_demo():
    path = Path(__file__).resolve().parents[1] / "examples" / "frontier_v6_mutations.py"
    p = subprocess.run([sys.executable, str(path)], text=True, capture_output=True, timeout=180)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "Python == Numba" in p.stdout


def test_provenance_and_historical_diagnostics():
    r = row("W0+R0,", [[1],[2],[3],[4]], prelude="W0^0", turns=2, body_origin="natural")
    profile = r["telemetry"]
    assert profile["cross_turn_reads"] == profile["prelude_reads"] == 2
    assert profile["input_coverage"] == 1
    assert profile["sources"]["body"]["origin"] == "natural"
    assert profile["sources"]["body_prelude"]["origin"] == "supplied"
    assert demo.outputs(r) == [[2],[4],[4],[8]]
    # Same-turn overwrites shadow the inherited value, even if its bytes are equal.
    r = row("W00R0", [[1],[2]], prelude="W00", turns=2)
    assert r["telemetry"]["prelude_reads"] == r["telemetry"]["cross_turn_reads"] == 0
    metrics = demo.frontier_diagnostics(r, arith=0, conditional=0, structural=0, memory=1,
                                        depth1=0, depth2=0, steps_med=10, obs_in=1,
                                        halted=1, has_colon=0, has_C=0)
    assert metrics["historical_X"] == 1.5 and metrics["historical_Y"] == 8
    assert metrics["probe"]["input_coverage"] == 0


def test_packed_defaults_and_reset_interventions():
    ps = ["W0+R0,", "C0,", "C__", "0", "U^^0,", ",x,:y,-yx", "W0'!R00!R00"]
    seeds = list(range(len(ps)))
    opts = dict(T=60, cap=9, row_steps=400, steps=200, pairs=80)
    old = both("pack_batch", ps, seeds, version="v5", **opts)
    new = both("pack_batch", ps, seeds, version="v5.1", **opts)
    for a,b in zip(old,new):
        assert a == {k:b[k] for k in a}
    data = [[0],[1,0],[1,1,1,7]]
    keep = row(demo.CULTURE, data, turns=3, empty_event_policy="retain_public_input")
    reset = row(demo.CULTURE, data, turns=1, empty_event_policy="retain_public_input")
    assert keep["out"][-1] == 9 and reset["out"] == b""
    assert keep["telemetry"]["cross_turn_reads"] == 2
    assert keep["replay_digest"] != reset["replay_digest"]


@pytest.mark.parametrize("version", demo.VERSIONS)
def test_active_intervention_and_agent_isolation(version):
    # Menu, query, reply, held-out x, answer. Vary the private law alone.
    for law, answer in [("$",7), ("^$",8), ("+$$",14), ("^+$$",15)]:
        opts = dict(version=version, turns=2, prelude="W0'" + law, emit_last=True)
        good, = both("interact_batch", [demo.WORLD], [demo.AGENT], [42], **opts)
        assert good["out"][-1] == answer and good["ends"] == [2,3,5,6]
        assert good["out"][2] == 2 and good["out"][-2] == 7
        alternate, = both("interact_batch", [demo.WORLD], ["0"], [42], **opts)
        assert alternate["out"][3] in (0,1)
        assert alternate["out"][3] != good["out"][3]
        assert good["telemetry"]["prelude_reads"] == 1
        assert good["telemetry"]["peak_retained_pairs"] <= 8
