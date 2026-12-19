"""v5 execution, packing, compatibility and executable description lengths."""

import itertools
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest

import bytelisp as bl
import bytelisp_numba as nb
from examples import frontier_v5_mutations as demo


def traced(p, **kw):
    ref = bl.run_traced(p, **kw)
    assert nb.run_traced(p, **kw) == ref, (p, kw)
    return ref


def packed(ps, seeds, **kw):
    rows = bl.pack_batch(ps, seeds, **kw)
    assert nb.pack_batch(ps, seeds, **kw) == rows
    return rows


def test_same_grammar_and_defaults():
    assert bl.version_spec("v5") == bl.version_spec("v4.1")
    assert bl.version_spec("v5")[1] == "_0,xyz$:^vAD'+-.!=?<*UHN@X%>WRCBF"
    assert bl.table_size("v5") == 256
    assert bl.Machine().version == "v4"
    assert traced(b"?0^0Fbad") == traced("?0^0_")
    assert bl.parse("?", "v5") == bl.parse("?___", "v4.1")
    for c in bl.version_spec("v5")[1]:
        traced(c, T=12, max_steps=100, max_pairs=4)


def random_programs(version, count, seed):
    rng = random.Random(seed)
    alphabet = bl.version_spec(version)[0]
    return ["".join(rng.choices(alphabet, k=rng.randrange(65))) for _ in range(count)]


@pytest.mark.parametrize("version", ["v1", "v2", "v3", "v4", "v4.1", "v5"])
def test_legacy_oracle_and_batch(version):
    ps = random_programs(version, 600 if version in ("v4.1", "v5") else 100, 117)
    seeds = np.arange(len(ps), dtype=np.uint64)
    limits = dict(T=31, max_steps=400, max_pairs=45)
    result = nb.run_batch(ps, seeds, version=version, **limits)
    if version == "v4.1":
        v5 = nb.run_batch(ps, seeds, version="v5", **limits)
        assert result.keys() == v5.keys()
        for key in result:
            assert np.array_equal(result[key], v5[key])
    for i, p in enumerate(ps):
        # The existing recursive provenance interpreter is an independent oracle.
        oracle = nb.run_reference(p, seed=i, version=version, **limits)
        r = bl.run_traced(p, seed=i, version=version, **limits)
        assert result["out"][i].tolist() == oracle["out"]
        assert bytes(oracle["out"][:oracle["n_out"]]) == r["out"]
        for key in ("steps", "pairs", "max_depth", "stop"):
            assert result[key][i] == oracle[key] == r[key]
        if version == "v4.1":
            assert r == bl.run_traced(p, seed=i, **limits)
        assert bl.Machine(i, 31, 400, 45, version=version).run(p) == (
            bl.Machine(limit=31, steps=400, max_pairs=45, version=version, rng=random.Random(i)).run(p))


def test_random_traces_and_schedules():
    rng = random.Random(9128)
    ps = random_programs("v5", 800, 94)
    seeds = [rng.getrandbits(64) for p in ps]
    schedules = [[rng.randbytes(rng.randrange(10)) for _ in range(4)] for p in ps]
    for i, p in enumerate(ps):
        traced(p, seed=seeds[i], T=i % 39, max_pairs=i % 67, max_steps=i % 520,
               indexed=bool(i & 1), emit_last=bool(i & 2),
               buffer=schedules[i][0] if i & 4 else None)
    for opts in ({}, dict(buffers=schedules, turns=2, indexed=True, emit_last=True, prelude="W0C0^0")):
        packed(ps, seeds, T=46, steps=300, row_steps=900, cap=16, pairs=24, **opts)


def test_comma_privacy_laziness_and_meta_eval():
    rng = bl.SplitMix64(123)
    a, coin, b = [rng.randrange(256) for _ in range(3)]
    r = traced(",C0^0!',_?_,_", seed=123)
    assert r["trace"] == bytes([a, b])
    assert r["out"] == bytes([a, coin & 1, b])
    assert traced("',?_,_", seed=123)["trace"] == b""
    assert traced("C0^0,C0^0,", buffer=[0])["trace"] == bytes([0])
    assert traced("!,_", buffer=[ord(","), 8])["trace"] == b",\x08"


def test_buffer_length_index_cursor_eof_and_copy():
    assert traced(",?=,_^00B__B_0", buffer=b"")["out"] == bytes([1, 0])
    r = traced("B__B_^0,B_0,,?=,_^00B0^0", buffer=[0, 255])
    assert r["out"] == bytes([2, 255, 0, 0, 255, 1, 1])
    assert r["trace"] == bytes([0, 255])
    assert traced("B__B_vv0B_v0B_.00", buffer=range(255))["out"] == bytes([255, 254])
    assert traced("0B_^0")["out"] == bytes([0, 0])
    for mod in (bl, nb):
        with pytest.raises(ValueError):
            mod.run_traced(",", buffer=range(256))
        with pytest.raises(ValueError):
            mod.pack_batch([","], [0], buffers=[[range(256)]])
        with pytest.raises(ValueError):
            mod.run_traced(",", version="v4.1", indexed=True)


@pytest.mark.parametrize("p,kw,stop,out", [
    (",", dict(T=0), bl.OUTPUT, []),
    (",", dict(max_steps=0), bl.STEPS, []),
    ("N^^00", dict(max_pairs=1), bl.MEMORY, []),
    ("U^^0,", dict(max_pairs=0), bl.MEMORY, []),
    ("0B0^0", dict(max_pairs=0), bl.MEMORY, [0]),
    (".00", dict(max_pairs=0), bl.MEMORY, []),
    ("0:0", dict(T=2), bl.OUTPUT, [0, 0]),
    ("W0'!R00!R00", dict(max_steps=25000, emit_last=True), bl.STEPS, []),
    ("^" * 4000 + "0", dict(max_steps=5000), bl.HALT, [160]),
])
def test_caps_and_stack(p, kw, stop, out):
    r = traced(p, **kw)
    assert r["stop"] == stop and r["out"] == bytes(out)
    if p.startswith("W"):
        assert r["max_depth"] > 4000


def test_binding_and_private_history():
    p = "!'.U^^0.$U^^0$$^^^0"
    assert traced(p, indexed=True)["out"] == bytes([0, 0, 1, 1, 0, 1, 3])
    assert traced(p)["out"] == bytes([3] * 7)
    # A hidden @ pushes history, consumes no output budget and leaves B empty.
    r = traced("@0?<$^^0.^$$_..xyB0^0", emit_last=True, T=1)
    assert r["out"] == bytes([1]) and r["stop"] == bl.OUTPUT
    assert traced("0^xB0^0", emit_last=True)["out"] == b""
    assert traced("0^x+xy", emit_last=True)["out"] == b"\x01"
    assert traced("0:^^x", emit_last=True, T=3)["out"] == bytes([2, 4, 6])


def test_shim_row_contract_and_seeding():
    state = 17
    expected = []
    for _ in range(2):
        state, seed = bl.splitmix64(state)
        rng = bl.SplitMix64(seed)
        a, c, b = [rng.randrange(256) for _ in range(3)]
        expected.extend([a, b, a, c & 1, b])
    row, = packed([",C0^0!',_"], [17], T=9)
    assert row["out"] == bytes(expected[:9])
    assert row["mask"] == bytes([0, 0, 1, 1, 1, 0, 0, 1, 1])
    assert row["ends"] == [5, 9] and row["n_inputs"] == [2, 2]
    assert row["stats"]["halted"] == 2
    for expose in (True, False):
        row, = packed([",,"], [0], T=2, expose=expose)
        assert len(row["out"]) == (0 if expose else 2)
    row, = packed(["0"], [0], T=8, row_steps=11)
    assert row["out"] == bytes(3) and row["stats"]["steps"] == 11
    assert row["stats"]["step_capped"] == 1
    row, = packed(["C__"], [0], T=10)
    assert row["stats"]["steps"] == 4 * 4
    row, = packed(["_"], [0], T=10)
    assert row["stats"]["steps"] == 3


def test_schedule_boundaries_and_hidden_reads():
    row, = packed(["B_0"], [1], buffers=[[b"", b"ABC", b"DEF"]], T=7, mask_inputs=False)
    assert row["out"] == b"ABCA" and row["attempts"] == [1]
    assert row["mask"] == b"\x01" * 4 and row["stats"]["inputs"] == 3
    assert packed([], []) == []
    assert packed(["0"], [1], buffers=[[]])[0]["out"] == b""
    assert packed(["0"], [1], T=0)[0]["out"] == b""
    assert packed(["0"], [1], row_steps=0)[0]["out"] == b""
    for kw in (dict(turns=0), dict(buffers=[]), dict(prelude=[]), dict(T=-1)):
        with pytest.raises(ValueError):
            packed(["0"], [1], **kw)


def test_latent_snapshot_and_persistent_code():
    # Same row bit, no leakage of a body write when the next trajectory starts.
    schedule = [[b"A", b"B", b"C", b"D"]] * 2
    rows = packed(["W0XR0,"] * 2, [0, 1], buffers=schedule, prelude=demo.LATENT, turns=2)
    for row, z in zip(rows, [1, 0]):
        assert [y[0] for _, y in demo.episodes(row)] == [65 ^ z, 3 ^ z, 67 ^ z, 7 ^ z]
    rows = packed(["!R0,", "!R0,"], [0, 0], buffers=schedule,
                  prelude=["W0'^$", "W0'v$"])
    assert [r["out"] for r in rows] == [b"ABBCCDDE", b"A@BACBDC"]
    # Prelude commas are private. Public calls see only their own trace.
    row, = packed(["R0"], [31], prelude="W0,", T=6)
    assert len(set(row["out"])) == 1 and row["n_inputs"] == [0] * 6
    for p, kw, reason in [(":0", dict(steps=30), bl.STEPS), ("W0.00", dict(pairs=0), bl.MEMORY)]:
        row, = packed(["0"], [1], prelude=p, **kw)
        assert row["stats"]["stop"] == reason and not row["out"]


def test_turns_preserve_only_ram_including_silent_writes():
    # Install a quoted function silently, call it next turn, then reset.
    row, = packed(["?R0!R0,A._W0'^$"], [0], turns=2, buffers=[[b"", b"A", b"", b"B"]])
    assert row["out"] == b"ABBC" and row["attempts"] == [1, 3]
    row, = packed(["xB0^0W0.,R0"], [2], turns=2, buffers=[[b"A", b"B", b"C"]])
    assert row["out"] == b"AABBACC"
    row, = packed([demo.SUM], [0], turns=2, buffers=[[b"A", b"B", b"C"]], cap=1)
    assert row["out"] == b"AAB\x83CC"


def test_length_witnesses_v41_stream_adapter():
    for key, (old, new) in demo.PAIRS.items():
        values = demo.GRID_DATA
        if key == "S10":
            assert traced(old, version="v4.1") == traced(new)
            continue
        stream = iter(values)
        class Feed:
            def randrange(self, n):
                return next(stream)
        m = bl.Machine(version="v4.1", rng=Feed())
        baseline = m.run(old)
        assert m.stop == bl.HALT
        if key == "S11a":
            row, = packed([new], [0], buffers=[[[x] for x in values[:4]]], turns=4)
            actual = [y[0] for _, y in demo.episodes(row)]
        elif key == "S11f":
            row, = packed([demo.PREDICT], [1], buffers=[[[x] for x in values[1:5]]], prelude=demo.LATENT)
            actual = [y[0] for _, y in demo.episodes(row)]
        else:
            data = values[1:5] if key == "S11b" else values
            actual = list(traced(new, buffer=data, **demo.EXPERIMENT)["out"])
        assert actual == baseline, key


def test_algorithm_oracles():
    for n in range(6):
        for x in itertools.product(range(2), repeat=n):
            depth = 0
            valid = True
            for v in x:
                depth += 1 if v == 0 else -1
                valid &= depth >= 0
            runs = [v for c, g in itertools.groupby(x) for v in (c, len(list(g)))]
            for p, expected in [
                (demo.REVERSE, x[::-1]), (demo.SORT, sorted(x)), (demo.RUNS, runs),
                (demo.SEARCH, [x.index(0) if 0 in x else 255]),
                (demo.PALINDROME, [x == x[::-1]]), (demo.BRACKETS, [valid and depth == 0]),
                (demo.REGEX, [list(x) == sorted(x)]),
            ]:
                assert traced(p, buffer=x, T=32, **demo.EXPERIMENT)["out"] == bytes(expected)
    assert traced(demo.GRAPH, buffer=[1, 0, 2], **demo.EXPERIMENT)["out"] == bytes([0])
    assert traced(demo.SORT, buffer=[255] * 255, **demo.EXPERIMENT)["out"] == bytes([255] * 255)


def test_demo():
    path = Path(__file__).resolve().parents[1] / "examples" / "frontier_v5_mutations.py"
    proc = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Python == Numba" in proc.stdout


@pytest.mark.parametrize("record", [True, False])
def test_stateless_array_adapter(record):
    programs = [",x,:y,-yx", "C0,", "0", "_", "U^^0,"]
    seeds = np.arange(len(programs), dtype=np.uint64)
    rows = packed(programs, seeds, T=51, cap=8, steps=80, row_steps=300, pairs=10)
    out = np.zeros((len(seeds), 51), dtype=np.uint8)
    mask = np.zeros_like(out, dtype=np.bool_)
    ends = np.zeros((len(seeds), 51 if record else 0), dtype=np.int64)
    stats = np.zeros((10, len(seeds)), dtype=np.int64)
    nb.pack(*nb.encode_programs(programs, "v4.1"), nb.make_arity_table(bl.ARITY)[0],
            np.full(256, -1, dtype=np.int64), np.empty(0, dtype=np.int64), seeds,
            8, 80, 300, 10, True, True, out, mask, ends, stats)
    for i, row in enumerate(rows):
        assert stats[:, i].tolist() == list(row["stats"].values())
        n = len(row["out"])
        assert bytes(out[i, :n]) == row["out"] and bytes(mask[i, :n]) == row["mask"]
        if record:
            assert ends[i, :len(row["ends"])].tolist() == row["ends"]
