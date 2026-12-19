"""Reproduce the v5.1 and v6 frontier witnesses, edit paths and matched probes."""
from itertools import product
from pathlib import Path
import sys
from math import log10
from fractions import Fraction

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bytelisp as bl
import bytelisp_numba as nb
from examples.frontier_v5_mutations import mutate, SORT, REGEX, REWRITE, DP, RUNS

VERSIONS = ("v5.1", "v6")
DATA = [3, 1, 4, 1, 5]
NESTED = "W0'?=$0^$v$!'!R0$CB_00"
QUINE = "'.A''_.$'!xx!xx"
DYCK = "UB__?=R0v0_W0?=,0^R0vR0+0<R0^0"
TOFFOLI, FREDKIN = ",,,..zyXx*zy", ",,,.z?=z0.yx.xy"
GRID = "UB__W$?=,0+R$Rv$0"
LAWS = "W0CC'$'^$C'+$$'^+$$"
PREDICT = ",,?<y^^^^0+x-y^^0++xx-y^^^^0"
# The first environment message is the query menu. The next contains a reply and test x.
WORLD = "?R^0.!R0,^^^^^^^0.W^00^^0"
AGENT = ",,?R0" + PREDICT[2:] + "W0x"
CULTURE = "?=,0A._W0'^$?=,0A._W^0'!R0!R0$?=,0A._W0'v$!R^0,"
SIGNAL = "?R^0XR0X,C0^0XR0W^00"
RECEIVE = "?R0X,R0XW0,R0"

# Each tuple gives task, input, expected result, existing spelling and optional fold.
CASES = [
    ("length", DATA, [5], "B__"),
    ("first", DATA, [3], "B_0"),
    ("EOF", DATA, DATA, ":,"),
    ("sequential", DATA, DATA, "UB__,"),
    ("indexed", DATA, DATA, "UB__B_$"),
    ("left", DATA, DATA[1:], "UB__B_^$"),
    ("right", DATA, DATA[:-1], "UB__B_v$"),
    ("reverse", DATA, DATA[::-1], "B__UxB_-vx$"),
    ("stack reverse", DATA, DATA[::-1], "UB__W0.,R0R0", "JB___.,D$"),
    ("sum scan", DATA, [3, 4, 8, 9, 14], "UB__W0+R0,"),
    ("xor scan", DATA, [3, 2, 6, 7, 2], "UB__W0XR0,"),
    ("sum", DATA, [14], "UB__W0+R0,+0R0", "JB__0+D$,"),
    ("xor", DATA, [2], "UB__W0XR0,+0R0", "JB__0XD$,"),
    ("max scan", DATA, [3, 3, 4, 4, 5], "UB__W0?<B_$R0R0B_$"),
    ("Horner scan", DATA, [3, 7, 18, 37, 79], "UB__W0+*R0^^0,"),
    ("Horner", DATA, [79], "UB__W0+*R0^^0,+0R0", "JB__0+*D$^^0,"),
    ("zero count", [0, 1, 0, 2, 0], [3], "UB__W0+R0=,0+0R0", "JB__0+D$=,0"),
    ("frequency", DATA, [1, 2, 1, 2, 1], "UB__WB_$^RB_$UB__RB_$"),
    ("neighbor xor", DATA, [1, 7, 0, 1, 1], "UB__XB_v$B_^$"),
    ("neighbor sum", DATA, [1, 7, 2, 9, 1], "UB__+B_v$B_^$"),
    ("counting sort", [255, 3, 0, 3], [0, 3, 3, 255], SORT),
    ("regex", [0, 1, 0], [0], REGEX),
    ("runs", [3, 3, 0, 2, 2], [3, 2, 0, 1, 2, 2], RUNS),
    ("Dyck accept", [0, 0, 1, 1], [1], DYCK),
    ("Dyck reject", [0, 1, 1, 0], [0], DYCK),
    ("orbit", [2, 0, 3, 1], [2, 3, 1, 0], "W00UB__W0B_R0"),
    ("grid", [1]*8, [1, 2, 3, 4, 2, 5, 9, 14], DP),
    ("rewrite", [9, 4], [9, 3], REWRITE),
    ("mod residual", DATA, [3, 254, 3, 253, 4], "UB__-B_$B_v$"),
    ("xor residual", DATA, [3, 2, 5, 5, 4], "UB__X,B_v$"),
    ("stochastic", DATA, [2], NESTED),
    ("quine", [], list(QUINE.encode()), QUINE),
    ("Toffoli", [1, 1, 0], [1, 1, 1], TOFFOLI),
    ("Fredkin", [1, 1, 0], [1, 0, 1], FREDKIN),
]


def check(p, version, data=DATA, seed=0, last=True, **limits):
    opts = dict(seed=seed, version=version, buffer=data, emit_last=last, indexed=True,
                T=512, max_steps=10000, max_pairs=2048)
    opts.update(limits)
    r = bl.run_traced(p, **opts)
    assert r == nb.run_traced(p, **opts), (p, version, data)
    return r


def class_one():
    for name, data, answer, p, *alt in CASES:
        programs = (p, alt[0] if alt else p)
        desc = []
        for v, code in zip(VERSIONS, programs):
            r = check(code, v, data)
            assert r["stop"] == bl.HALT and list(r["out"]) == answer, (name, v, r)
            desc.append(f"{code} {len(code)}B/{r['steps']}steps")
        print(name, " | ".join(desc), data, "->", answer)
    for v in VERSIONS:
        for seed, y in enumerate([2, 1]):
            r = check(NESTED, v, seed=seed)
            assert r["max_depth"] == 2 and r["out"] == bytes([y])
        for x in (DATA, [], [255, 0, 1]):
            for encoder, decoder in (("UB__X,B_v$", "UB__W0XR0,"), ("UB__-B_$B_v$", "UB__W0+R0,")):
                encoded = check(encoder, v, x)["out"]
                assert check(decoder, v, encoded)["out"] == bytes(x)


def legacy():
    # v4.1 has no finite buffer. Compare on exactly the five bytes its commas drew.
    for name, old in [
        ("sequential", "U^^^^^0,"),
        ("sum scan", "U^^^^^0W0+R0,"),
        ("sum", "A._U^^^^^0W0+R0,R0"),
        ("xor", "A._U^^^^^0W0XR0,R0"),
        ("Horner", "A._U^^^^^0W0+*R0^^0,R0"),
        ("stack reverse", "A._U^^^^^0W0.,R0R0"),
        ("zero count", "A._U^^^^^0W0+R0=,0R0"),
        ("quine", "!'.A'!__.A''_.$.A''_$'.A'!__.A''_.$.A''_$"),
    ]:
        r = check(old, "v4.1", None, last=False, indexed=False)
        assert r["stop"] == bl.HALT
        _, _, _, p, *alt = next(c for c in CASES if c[0] == name)
        counts = []
        for v, new in zip(VERSIONS, (p, alt[0] if alt else p)):
            new_run = check(new, v, r["trace"])
            if name == "quine":
                assert r["out"] == old.encode() and new_run["out"] == new.encode()
            else:
                assert new_run["out"] == r["out"]
            counts.append((len(new), new_run["steps"]))
        print("v4.1 / v5.1 / v6", name, old, (len(old), r["steps"]), *counts)


def outputs(row):
    start = 0
    values = []
    for end, n in zip(row["ends"], row["n_inputs"]):
        values.append(list(row["out"][start+n:end]))
        start = end
    return values


def trajectory(v, name, program, inputs, expected, turns, prelude=None, **opts):
    spec = bl.EpisodeSpec(version=v, indexed=True, emit_last=True, turns=turns,
                          input_schedule=inputs, prelude=prelude, transition_commit="commit_on_halt",
                          empty_event_policy="retain_public_input", body_origin="handwritten", **opts)
    row, = bl.pack_batch([program], [0], spec=spec)
    assert [row] == nb.pack_batch([program], [0], spec=spec)
    assert outputs(row) == expected, (name, outputs(row))
    assert all(e["committed"] for e in row["telemetry"]["executions"])
    print(v, name, prelude or "", program, f"{len(program)}B+{len(prelude or '')}B",
          row["stats"]["steps"], "steps", inputs, "->", expected)
    return row


def interact(v, name, world, agent, setup, turns, seed=0):
    s = bl.EpisodeSpec(version=v, turns=turns, prelude=setup, emit_last=True,
                       body_origin="handwritten", agent_origin="handwritten",
                       transition_commit="commit_on_halt")
    args = [world], [agent], [seed]
    row, = bl.interact_batch(*args, spec=s)
    assert [row] == nb.interact_batch(*args, spec=s)
    assert all(e["committed"] for e in row["telemetry"]["executions"])
    print(v, name, setup, world, agent, "bytes", [len(p) for p in (setup, world, agent)],
          "steps", row["stats"]["steps"], "seed", seed, list(row["out"]),
          "mask", list(row["mask"]), row["replay_digest"][:12])
    return row


def class_two(v):
    xs = [[3], [1], [4], [1]]
    trajectory(v, "accumulate", "W0+R0,", xs, [[3], [4], [4], [5]], 2)
    trajectory(v, "lookup", "?=,0W0,+0R0", [[0,7], [1], [0,3], [1], [1]],
               [[7], [7], [3], [3], [0]], 2)
    trajectory(v, "vector", "UB__W$+R$,", [[1,2,3], [2,3,5], [4,5,6]],
               [[1,2,3], [3,5,8], [4,5,6]], 2)
    grid = [[0,0,0], [0,0,0], [0,1,0], [0,0,0], [0,0,0]]
    trajectory(v, "obstacle DP", GRID, grid, [[1,1,1],[1,2,3],[1,0,3],[1,1,4],[1,1,1]], 4, "W0^0")
    xor = edit(GRID, GRID.replace("+", "X"), v)
    trajectory(v, "obstacle XOR", xor, grid, [[1,1,1],[1,0,1],[1,0,1],[1,1,0],[1,1,1]], 4, "W0^0")
    for p, ys in [("!R0,", [2,0,3,0]), ("!R0!R0,", [1,255,2,255])]:
        trajectory(v, "latent", p, xs, [[y] for y in ys], 1, "W0C'^$'v$")
    trajectory(v, "rewrite", "?=,0W0'^$?=,0W0'v$!R0,", [[0], [1,1,3], [1,0], [1,1,3]],
               [[94,36], [4], [118,36], [2]], 4)
    # Function in slot 1 calls the current function in slot 0 twice.
    cultural = trajectory(v, "library", CULTURE, [[0],[1,0],[1,1,1,7],[1,1,0],[1,1,1,7]],
                          [[],[],[9],[],[5]], 5)
    assert cultural["stats"]["max_depth"] == 2
    # Feedback bit zero keeps the executable policy, one installs decrement.
    trajectory(v, "policy", "?=,0_W0'v$!R0,", [[0,3],[1,3],[0,7]], [[4],[2],[6]], 3, "W0'^$")
    # Eliminate inconsistent programs 0, $, ^$ using exact relative g0 masses.
    weight = "A'!__" if v == "v5.1" else "^A'!__"
    w = len(bl.version_spec(v)[1])
    setup = "W0" + weight + "W^0" + weight + "W^^0^0"
    update = ",,..W0?=!'0yxR00W^0?=!'$yxR^00W^^0?=!'^$yxR^^00"
    evidence = [[0,0],[1,1],[0,0]]
    belief = trajectory(v, "mixture weights", update, evidence, [[w,w,0],[0,w,0],[0,w,0]], 3, setup)
    # Exact posterior predictive mass on y=1 at x=1. Only identity predicts one.
    mass = [Fraction(weights[1], sum(weights)) for weights in outputs(belief)]
    assert mass == [Fraction(1,2), 1, 1]
    print("P(1 | 1, evidence)", list(map(str, mass)))
    trajectory(v, "identification", ",,?=x0+0R0W0^0", evidence, [[0],[1],[1]], 3)
    for seed in (0, 1):
        signal = interact(v, "signaling", SIGNAL, RECEIVE, "W0C0^0", 6, seed)
        state, zseed = bl.splitmix64(seed)
        key = bl.SplitMix64(zseed).randrange(256) & 1
        target = 0
        for turn, (symbol, guess) in enumerate(zip(signal["out"][::2], signal["out"][1::2])):
            state, t_seed = bl.splitmix64(state)
            if turn:
                target ^= bl.SplitMix64(t_seed).randrange(256) & 1
            assert symbol == target ^ key and guess == target
    laws_seen = set()
    for seed in (0, 1, 6, 7):
        active = interact(v, "query", WORLD, AGENT, LAWS, 2, seed)
        menu0, menu1, query, reply, test, prediction = active["out"]
        assert (menu0, menu1, query, test) == (0, 2, 2, 7)
        assert active["mask"] == bytes([0,0,1,0,0,1])
        assert prediction == {2:7, 3:8, 4:14, 5:15}[reply]
        assert check(PREDICT, v, [reply, test])["out"] == bytes([prediction])
        laws_seen.add(reply)
        if len(laws_seen) == 4:
            break
    assert laws_seen == {2,3,4,5}
    for gate in (TOFFOLI, FREDKIN):
        for x in product(range(2), repeat=3):
            y = check(gate, v, x)["out"]
            a, b, c = x
            truth = (a, b, c ^ (a*b)) if gate == TOFFOLI else ((a,c,b) if a else x)
            assert y == bytes(truth) and check(gate, v, y)["out"] == bytes(x)
        print(v, "involution", gate, "8/8")


def edit(parent, target, version):
    """Replay an admissible choice of operation/site/letter through the actual pool algorithm."""
    alphabet = bl.version_spec(version)[0]
    delta = len(target) - len(parent)
    assert abs(delta) <= 1 and 0 < len(parent) < 64 and parent != target
    site = next((i for i, (a,b) in enumerate(zip(parent,target)) if a != b),
                min(len(parent), len(target)))
    choices = [{1:0, 0:1, -1:2}[delta], site]
    if delta >= 0:
        letters = alphabet if delta else alphabet.replace(parent[site], "")
        choices.append(letters.index(target[site]))

    class Replay:
        def integers(self, upper):
            x = choices.pop(0)
            assert 0 <= x < upper
            return x

    child = mutate(parent, Replay(), 64, alphabet)
    assert child == target and not choices
    return child


CHAINS = [
    [",", "_,", "__,", "B__,", "UB__,", "UB__0,", "UB__W0,", "UB__W0+,",
     "UB__W0+0,", "UB__W0+R0,", "UB__W0XR0,"],
    ["UB__B_$", "UB__B_v$", "UB__B_v$B", "UB__B_v$B_", "UB__B_v$B_^",
     "UB__B_v$B_^$", "UB__XB_v$B_^$", "UB__+B_v$B_^$"],
    ["UB__W0+R0,", "UB__W0+R0,R", "UB__W0+R0,R0", "UB__W0+R0,0R0", "UB__W0+R0,+0R0"],
    [NESTED.replace("C","+"), NESTED, NESTED.replace("v","^")],
    [",x,:y,-yx"[:i] for i in range(1,10)],
    ["UB__W0+R0,", "UB__W0+0,", "UB__W0+,"],
]


def traversal(v):
    chains = CHAINS + ([["?B__0+D$,", "JB__0+D$,", "?B__0+D$,"]] if v == "v6" else [])
    for j, chain in enumerate(chains):
        for i, target in enumerate(chain):
            p = edit(chain[i-1], target, v) if i else target
            r = check(p, v, None if j == 4 else DATA, last=j not in (0, 1, 4), T=16)
            print(v, "edit" if i else "start", p, list(r["out"]), bl.STOP_NAMES[r["stop"]])
            if j == 6:
                assert list(r["out"]) == ([14] if p.startswith("J") else [0])
    for p, y in (("UB__^B_$", [4,2,5,2,6]), ("UB__W$B_$", DATA),
                 ("UB__B_B_$", [1,1,5,1]), ("UB__?=B_$^0_B_$", [3,4,5])):
        assert list(check(p,v)["out"]) == y
        print(v, "wrap/compose", p, y)
    # Recombine a local rule with a persistent vector scan and extend the protocol.
    left, right = "UB__W$B_$", "UB__+R$,"
    vector = left[:6] + right[4:]
    trajectory(v, "splice", vector, [[2,3],[5,8]], [[2,3],[7,11]], 2)
    # Quoting the same transformation allows later turns to change live code.
    rule = "^$"
    assert check("!'"+rule+",", v, [7])["out"] == b"\x08"
    trajectory(v, "Class 1 -> 2", "?=,0A._W0'" + rule + "!R0,", [[0],[1,7]], [[],[8]], 2)


def choose(items, rng):
    if not items:
        raise ValueError("no eligible mutation site or donor")
    return items[int(rng.integers(len(items)))]


def same_arity(parent, rng, arity):
    peers = [[c for c in arity if arity[c] == arity[a] and c != a] for a in parent]
    site = choose([i for i, group in enumerate(peers) if group], rng)
    return parent[:site] + choose(peers[site], rng) + parent[site+1:]


def spans(p, arity):
    """Complete source intervals only. Implicit trailing NILs are never spliced."""
    for i in range(len(p)):
        need = 1
        for j in range(i, len(p)):
            need += arity[p[j]] - 1
            if not need:
                yield i, j+1
                break


def crossover(parent, donor, rng, arity, cap=64):
    """Uniform complete recipient subtree, then a different fitting donor subtree."""
    fragments = [donor[a:b] for a,b in spans(donor, arity)]
    options = []
    for a,b in spans(parent, arity):
        valid = [q for q in fragments if q != parent[a:b] and len(parent)-b+a+len(q) <= cap]
        if valid:
            options.append((a,b,valid))
    a, b, valid = choose(options, rng)
    return parent[:a] + choose(valid, rng) + parent[b:]


PARENTS = ("UB__W0+R0,", "UB__XB_v$B_^$", NESTED, DYCK, GRID, "?B__0+D$,")
PROBES = (DATA, [0,255,1], [1,0,1,0])


def benchmark(v, operator, draws=128):
    alphabet, _, arity = bl.version_spec(v)
    rng = np.random.default_rng(20261218)
    programs, signatures = set(), set()
    good = deep = hits = shaped = control_hits = 0
    for p in PARENTS:
        lengths = [len(check(p, v, x, i)["out"]) for i, x in enumerate(PROBES)]
        for _ in range(draws):
            if operator == "one_edit":
                q = mutate(p, rng, 64, alphabet)
            elif operator == "same_arity":
                q = same_arity(p, rng, arity)
            elif operator == "crossover":
                q = crossover(p, choose(PARENTS, rng), rng, arity)
            else:
                raise ValueError(operator)
            programs.add(q)
            res = [check(q, v, x, i, T=32, max_steps=256, max_pairs=64) for i,x in enumerate(PROBES)]
            signatures.add(tuple(r["out"] for r in res))
            if all(r["stop"] == bl.HALT and r["out"] for r in res):
                good += 1
                deep += int(any(r["max_depth"] >= 2 for r in res))
                used_fold = any(r["fold_iterations"] for r in res)
                hits += int(used_fold)
                control_hits += int(used_fold and p == PARENTS[-1])
                shaped += int([len(r["out"]) for r in res] == lengths)
    return dict(draws=draws*len(PARENTS), programs=len(programs), outputs=len(signatures),
                nonempty_halts=good, depth2=deep, folds=hits, from_ternary_control=control_hits, shape=shaped)


def frontier_diagnostics(row, *, arith, conditional, structural, memory, depth1, depth2,
                         steps_med, obs_in, halted, has_colon, has_C):
    """Combine externally supplied historical frequencies with new per-row probes."""
    work = max(0, min(1, (log10(max(1, steps_med))-3.5)/2.5))
    x = min(10, 1.2*arith + 1.3*conditional + 1.2*structural + 1.5*memory +
            1.6*depth1 + 2.2*depth2 + work)
    y = min(10, 3.2*obs_in + 2.8*halted + 2*(1-has_colon) + 2*has_C)
    diagnostics = {k:row["telemetry"][k] for k in
                   ("input_coverage", "cross_turn_reads", "prelude_reads", "complete_transition")}
    return dict(historical_X=x, historical_Y=y, probe=diagnostics)


def main():
    legacy()
    class_one()
    for v in VERSIONS:
        class_two(v)
        traversal(v)
        for operator in ("one_edit", "same_arity", "crossover"):
            print(v, operator, benchmark(v, operator))
    print("Python == Numba on all witnesses, traversals and mutation probes")


if __name__ == "__main__":
    main()
