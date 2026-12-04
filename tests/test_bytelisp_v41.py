"""Parity and persistence tests for ByteLisp v4.1 in upstream ~/code/bytelisp."""

from __future__ import annotations

import numpy as np
import pytest

import bytelisp as BL
import bytelisp_numba as BN


def _sample_g0(n: int, max_len: int, rng: np.random.Generator, version: str = "v4.1") -> list[str]:
    _, alpha, _ = BL.version_spec(version)
    out = []
    for _ in range(n):
        s = []
        while len(s) < max_len - 1:
            c = alpha[int(rng.integers(len(alpha)))]
            if c == BL.END:
                break
            s.append(c)
        out.append("".join(s))
    return out


def _assert_batch_parity(progs, seeds, T, S, M, version="v4.1", init_image=None):
    f = BN.run_batch(progs, seeds, T=T, max_steps=S, max_pairs=M, version=version, init_image=init_image)
    for i, p in enumerate(progs):
        r = BN.run_reference(p, T=T, max_steps=S, max_pairs=M, seed=int(seeds[i]),
                             version=version, init_image=init_image)
        got = (int(f["n_out"][i]), int(f["steps"][i]), int(f["max_depth"][i]), int(f["stop"][i]),
               int(f["pairs"][i]), f["out"][i].tolist())
        want = (r["n_out"], r["steps"], r["max_depth"], r["stop"], r["pairs"], r["out"])
        assert got == want, (p, int(seeds[i]), got[:5], want[:5])
    return f


def _assert_round_parity(progs, eval_seeds, **kw):
    fast = BN.run_round_batch(progs, eval_seeds, **kw)
    ref = BN.run_round_reference(progs, eval_seeds, **kw)
    assert np.array_equal(fast["out"], ref["out"])
    assert np.array_equal(fast["n_out"], ref["n_out"])
    assert np.array_equal(fast["steps"], ref["steps"])
    assert np.array_equal(fast["max_depth"], ref["max_depth"])
    assert np.array_equal(fast["stop"], ref["stop"])
    assert np.array_equal(fast["pairs"], ref["pairs"])
    assert np.array_equal(fast["compile_n_out"], ref["compile_n_out"])
    assert np.array_equal(fast["compile_steps"], ref["compile_steps"])
    assert np.array_equal(fast["compile_stop"], ref["compile_stop"])
    assert np.array_equal(fast["compile_committed"], ref["compile_committed"])
    assert fast["image"].equals(ref["image"])
    assert fast["telemetry"] == ref["telemetry"]
    return fast


def test_v41_256_slot_vs_v4_16_slot():
    assert BL.table_size("v4") == 16 and BL.table_size("v4.1") == 256
    prog = "W0^0W*^^^^0^^^^0^^0R0R*^^^^0^^^^0"
    s = np.array([7], dtype=np.uint64)
    f4 = _assert_batch_parity([prog], s, 16, 2000, 64, version="v4")
    f41 = _assert_batch_parity([prog], s, 16, 2000, 64, version="v4.1")
    assert f4["out"][0][:4].tolist() == [1, 2, 2, 2]
    assert f41["out"][0][:4].tolist() == [1, 2, 1, 2]


def test_v41_random_3000_parity_and_50_rounds():
    rng = np.random.default_rng(20261203)
    progs = _sample_g0(3000, 36, rng, version="v4.1")
    seeds = rng.integers(0, 2**63, size=len(progs), dtype=np.uint64)
    _assert_batch_parity(progs, seeds, T=64, S=2000, M=64, version="v4.1")

    _, alpha, _ = BL.version_spec("v4.1")
    syms = np.array(list(alpha))
    w = np.array([5.0 if c in "WR!'.+^0$" else (0.4 if c == "F" else 1.0) for c in alpha])
    w /= w.sum()
    for _ in range(50):
        rps = []
        for _p in range(10):
            buf = []
            while len(buf) < 22:
                c = str(syms[rng.choice(len(syms), p=w)])
                if c == "F":
                    break
                buf.append(c)
            rps.append("".join(buf))
        eval_seeds = rng.integers(1, 2**63, size=(10, 4), dtype=np.uint64)
        _assert_round_parity(rps, eval_seeds, T=32, max_steps=1500, max_pairs=64,
                             compile_max_steps=4000, compile_max_pairs=256, max_image_pairs=512)


def test_v41_bootstrapping_chain_and_caps():
    S10, S20, S25, S30 = "+^^^^^0^^^^^0", "*^^^^0^^^^^0", "*^^^^^0^^^^^0", "+*^^^^0^^^^^0+^^^^^0^^^^^0"
    S50, S60 = "*+^^^^^0^^^^^0^^^^^0", "*+^^^^^0^^^^^0^^^^^^0"
    progs = [
        f"W{S10}'^$",
        f"W{S20}'?=$00+$!R{S20}v$",
        f"W{S25}'!R{S10}+$$",
        f"W{S30}'!R{S25}^$",
        f"W{S50}'.A'+__.$.$_",
        f"W{S60}!R{S50}'^$",
        f"!R{S20}^^^^0!R{S30}^^^0!.A'+__.'$.'$_^^^^^^^0!R{S60}^^^^^0",
    ]
    eval_seeds = np.arange(1, len(progs) * 3 + 1, dtype=np.uint64).reshape(len(progs), 3)
    res = _assert_round_parity(progs, eval_seeds, T=32, max_steps=10_000, max_pairs=512,
                               compile_max_steps=40_000, compile_max_pairs=2048, max_image_pairs=4096)
    for k in range(3):
        assert res["out"][-1, k, :4].tolist() == [10, 9, 14, 12]
    assert all(res["telemetry"]["milestones"].values())

    # MDL cap & MilestoneTracker check
    res_cap = _assert_round_parity(["W^0.^^0^^^0", "W^^0N^^^^^^^^^^^^^^^^^^^^0^0", "R^0R^^0"],
                                   np.array([[1, 2], [3, 4], [5, 6]], dtype=np.uint64),
                                   T=16, max_steps=2000, max_pairs=128, max_image_pairs=10)
    assert res_cap["compile_committed"].tolist() == [True, False, False]
    assert res_cap["telemetry"]["t_image_capped"] == 1


def test_v41_deep_self_recursion_is_linear_time():
    """Regression test: deep self-recursive slot calls hitting 2M steps (~400k depth) must stay O(steps), not O(depth^3)."""
    import time
    from bytelisp_numba import run_round_batch

    # Warm JIT
    run_round_batch(["W0'!R00", "!R00"], np.array([[1], [2]], dtype=np.uint64), T=64, max_steps=1000, compile_max_steps=1000, version="v4.1")
    t0 = time.time()
    r = run_round_batch(["W0'!R00", "!R00"], np.array([[1], [2]], dtype=np.uint64), T=4095,
                        max_steps=2_097_152, compile_max_steps=2_097_152, version="v4.1")
    dt = time.time() - t0
    assert dt < 1.0, f"deep self-recursion took {dt:.2f}s (expected < 1.0s)"
    assert int(r["stop"][1, 0]) == 2
    assert int(r["max_depth"][1, 0]) >= 300_000
    assert r["telemetry"]["t_live_slots"] == 1
    assert r["telemetry"]["t_self_rec"] == 1.0
    assert r["telemetry"]["t_call_depth"] == 1

