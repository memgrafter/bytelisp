"""Executable frontier witnesses and matched one-edit experiments. Run from the checkout."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bytelisp as bl
import bytelisp_numba as fast

BODY_ALPHABET = bl.version_spec("v5")[0]


def mutate(program: str, rng: np.random.Generator, max_body: int, alphabet: str = BODY_ALPHABET) -> str:
    """One substitution, insertion or deletion over the variant's body alphabet."""
    ops = []
    if len(program) < max_body:
        ops.append("ins")
    if len(program) > 0:
        ops += ["sub", "del"]
    op = ops[int(rng.integers(len(ops)))]
    if op == "ins":
        i = int(rng.integers(len(program) + 1))
        return program[:i] + alphabet[int(rng.integers(len(alphabet)))] + program[i:]
    i = int(rng.integers(len(program)))
    if op == "del":
        return program[:i] + program[i + 1:]
    others = [c for c in alphabet if c != program[i]]
    return program[:i] + others[int(rng.integers(len(others)))] + program[i + 1:]


# S10 emits three samples and a two-byte back-reference. Walk the original list
# recursively, comparing each head with the first copied byte. Choose a low
# symbol for a smaller head, otherwise stochastically double the head or keep it.
TREE = "U^^^0,B^^0^^0!W0'?$.?<A$AxC0^0CA$N^^0A$!R0D$_H^0"
SUM = "W0+R0,"
REVERSE = "B__UxB_-vx$"
SORT = "UB__WB_$^RB_$.Uv0NR$$NRv0v0"
SEARCH = "UB__?R0_?=,0W0$_?R0R0v0"
PALINDROME = "B__Ux?=,B_-vx$_W00?R00^0"
BRACKETS = "W00UB__?=,0W0^R0?=R00W^00W0vR0?R^00?=R00^00"
REGEX = "UB__?=,0?R0W^00_W00?R^00^0"
RUNS = "UB__?=B_$B_^$AW0^R0.B_$+^R0W0_"
# Two-byte phrases, literal (0,a,b) or (1) for a match at distance two.
LZ = "'.0.B_+$$B_^+$$U>B__^0?=B_+$$B_vv+$$?=B_^+$$B_v+$$^0!x$!x$"
GRID = "^^^^0UB__XB_-$x?=%$x00B_v$"
DP = "^^^^0UB__W$+B_$+R-$x?=%$x00Rv$"
GRAPH = "W00UB__?=R0vB___W0B_R0?=R0vB__^00"
SWAP = "'.A$.ADD$.AD$_"
REWRITE = SWAP + ".!!x'-0,_!!x'-^0,_"
CHECKSUM = "U,W0+R0,R0"
LATENT, PREDICT = "W0C0^0", "X,R0"
EXPERIMENT = dict(emit_last=True, indexed=True)
GRID_DATA = [4, 2, 5, 6, 1, 9, 3, 7, 4, 4, 1, 1, 3, 2, 1, 1]

# Matched finite calculations for the length table. v4.1 gets the input as a
# stream, with one leading size byte for reversal. Grouping is external.
OLD_GRID = "@0?<$*^^^^0^^^^0.^$AW$,_@0?<$*^^^^0^^^^0.^$XR-$^^^^0?=%$^^^^000Rv$_"
OLD_DP = "@0?<$*^^^^0^^^^0.^$W$+,+R-$^^^^0?=%$^^^^000Rv$_"
PAIRS = {
    "S10": (TREE, TREE),
    "S11a": (",+x,+x,+x,", SUM),
    "S11b": ("A._U,W0.,R0R0", REVERSE),
    "S11c CA": (OLD_GRID, GRID),
    "S11c DP": (OLD_DP, DP),
    "S11d": (".!!W0" + SWAP + "'-0,_!!R0'-^0,_", REWRITE),
    "S11e": ("A._" + CHECKSUM, CHECKSUM),
    "S11f": ("!'U^^^^0X,$C0^0", LATENT + PREDICT),
}


def checked(label, program, data=None, expected=None, seed=1, **opts):
    kw = dict(seed=seed, buffer=data, T=128, max_steps=20000, max_pairs=2048, **opts)
    result = bl.run_traced(program, **kw)
    assert result == fast.run_traced(program, **kw), label
    assert result["stop"] == bl.HALT, (label, result)
    if expected is not None:
        assert list(result["out"]) == expected, (label, result, expected)
    public = result["trace"] if data is None else data
    print(f"{label}  {program} ({len(program)} B)  {list(public)} -> {list(result['out'])}"
          f"  depth={result['max_depth']}")
    return result


def episodes(row):
    pos = 0
    for end, n in zip(row["ends"], row["n_inputs"]):
        yield list(row["out"][pos:pos+n]), list(row["out"][pos+n:end])
        pos = end


def packed(label, body, seeds, schedule, **opts):
    args = [body] * len(seeds), seeds
    kw = dict(T=256, buffers=[schedule] * len(seeds), **opts)
    rows = bl.pack_batch(*args, **kw)
    assert rows == fast.pack_batch(*args, **kw)
    setup = opts.get("prelude", "")
    for seed, row in zip(seeds, rows):
        print(f"{label}  prelude={setup!r} body={body} ({len(setup)+len(body)} B)"
              f"  seed={seed}  " + "  ".join(f"{x} -> {y}" for x, y in episodes(row)))
    return [[y for x, y in episodes(row)] for row in rows]


def witnesses():
    checked("S2 delay", ",,yy", [7, 11], [7, 11, 7, 11])
    checked("S3 recurrence", ",,+xyXxy", [7, 11], [7, 11, 18, 25])
    checked("S4 grammar", "U^^^^0C.0^0N^^0^0")
    checked("S5 max", ",,?<xyyx", [9, 4], [9, 4, 9])
    checked("S6 list", "U^^^0,.ADxAx", [3, 7, 9], [3, 7, 9, 7, 3])
    checked("S7 dictionary", "W0U^^0,R0B^0^^0", [3, 8], [3, 8] * 3)
    assert checked("S8 nested", "!'!'+$$^$,", [10], [22])["max_depth"] == 2
    checked("S9 transducer", "X+,,^,", [3, 8, 5], [13])
    r = checked("S10 tree", TREE, [4, 2, 5], [4, 2, 5, 4, 2, 4, 4, 0, 5])
    assert r["max_depth"] == 4
    sums = packed("S11a cumulative", SUM, [1], [[i] for i in [2, 4, 9, 3] * 2], turns=4)
    assert sums == [[[2], [6], [15], [18]] * 2]
    for name, p, x, y in [
        ("S11b reverse", REVERSE, [0, 4, 7, 2], [2, 7, 4, 0]),
        ("S11b counting sort", SORT, [255, 3, 0, 3], [0, 3, 3, 255]),
        ("S11b first zero", SEARCH, [1, 9, 0, 0], [2]),
        ("S11b palindrome", PALINDROME, [3, 0, 3], [1]),
        ("S11b Dyck-1", BRACKETS, [0, 0, 1, 1], [1]),
        ("S11b regex 0*1*", REGEX, [0, 1, 0], [0]),
        ("S11b run lengths", RUNS, [3, 3, 0, 2, 2], [3, 2, 0, 1, 2, 2]),
        ("S11b LZ pairs", LZ, [8, 9, 8, 9, 8, 9, 8, 9], [0, 8, 9, 1, 1, 1]),
        ("S11c grid XOR", GRID, GRID_DATA, [0, 4, 2, 5, 4, 3, 12, 5, 1, 13, 7, 6, 4, 7, 3, 0]),
        ("S11c DP", DP, [1] * 8, [1, 2, 3, 4, 2, 5, 9, 14]),
        ("S11c graph", GRAPH, [1, 3, 0, 3], [1]),
        ("S11d swap AST operands", REWRITE, [9, 4], [9, 3]),
        ("S11e checksum", CHECKSUM, [4, 255, 1, 4, 8], [12]),
    ]:
        checked(name, p, x, y, **EXPERIMENT)
    xs = [[i] for i in [2, 4, 9, 3]]
    rows = packed("S11f row XOR", PREDICT, [0, 1], xs, prelude=LATENT)
    assert rows == [[[x ^ z] for x, in xs] for z in [1, 0]]
    print("  inferred row bits", [row[0][0] ^ xs[0][0] for row in rows])


def traversal():
    # Select actual proposals from mutate. This is a directed path, not a hit-rate estimate.
    rng = np.random.default_rng(42)
    p = ",x"
    checked("S2 seed", p, [8, 3], [8, 8])
    for action, target, answer in [
        ("S3 ins ^ at 1", ",^x", [8, 9]),
        ("sub x to , at 2", ",^,", [8, 4]),
        ("S9 ins + at 0", "+,^,", [12]),
        ("S9 del ^ at 2", "+,,", [11]),
    ]:
        for _ in range(10000):
            q = mutate(p, rng, 96)
            if q == target:
                break
        assert q == target
        checked(action, q, [8, 3], answer)
        p = q
    wrapper = "!'" + p + "_"
    checked("S9 wrap", wrapper, [8, 3], [11])
    data = [8, 3, 4, 2, 5]
    deep = wrapper + TREE
    r = checked("S10 extend", deep, data, [11, 4, 2, 5, 4, 2, 4, 4, 0, 5])
    assert r["max_depth"] == 4
    # Append an independent reverse-map, then splice in the XOR motif from PREDICT.
    frame, index = "UB__", "B_-vB__$"
    checked("S11b append", deep + frame + index, data, list(r["out"]) + data[::-1], indexed=True)
    # Slot zero holds the recursive rule, so move the latent to slot one.
    child = deep + frame + PREDICT.replace(",", index).replace("R0", "R^0")
    ys, = packed("S11f splice", child, [0], [data, data], prelude="W^0C0^0", indexed=True)
    assert len(ys) == 2 and all(y[-5:] == [v ^ 1 for v in data[::-1]] for y in ys)

    # Turn a random binary choice into functions of a sequence of input pairs.
    coin = "C0^0"
    xs = [3, 7, 9, 4]
    checked("S4 coin", coin)
    branch = "?<,," + coin[1:]
    checked("S5 replace selector", branch, xs, [0])
    flags = "U^^0" + branch
    checked("S6 wrap", flags, xs, [0, 1])
    remember = "W0" + flags + "DR0"
    checked("S7 store and recall tail", remember, xs, [0, 1, 1])
    count = remember + "!'!'+A$AD$R0_"
    assert checked("S8 call reducer", count, xs, [0, 1, 1, 1])["max_depth"] == 2
    checked("S9 private count", count, xs, [1], emit_last=True)

    # Replay an example in-stream crossover under the standard RNG/row format.
    left, right = ",x,:y,,x,x", ",x,-yx,x,x"
    child = left[:6] + right[3:6]
    assert child == ",x,:y,-yx"
    row, = bl.pack_batch([child], [7])
    assert [row] == fast.pack_batch([child], [7])
    assert (row["stats"]["inputs"], row["stats"]["outputs"], len(row["ends"])) == (1032, 3063, 12)
    print(f"crossover splice {left} + {right} -> {child} ({len(child)} B)  {row['stats']}")


def neighborhood(version, experimental=False, per_parent=128):
    rng = np.random.default_rng(20261218)
    parents = [",x", "+,,", TREE, REVERSE, GRID, CHECKSUM, PREDICT]
    alphabet = bl.version_spec(version)[0]
    mutants = [mutate(p, rng, 96, alphabet) for p in parents for _ in range(per_parent)]
    outputs = set()
    productive = deep = 0
    for p in mutants:
        opts = dict(buffer=[4, 2, 5, 1, 3], **EXPERIMENT) if experimental else {}
        kw = dict(version=version, seed=1, T=32, max_steps=512, max_pairs=128, **opts)
        r = bl.run_traced(p, **kw)
        assert r == fast.run_traced(p, **kw)
        outputs.add(r["out"])
        if r["stop"] == bl.HALT and r["out"]:
            productive += 1
            deep += int(r["max_depth"] >= 2)
    return dict(draws=len(mutants), programs=len(set(mutants)), outputs=len(outputs),
                nonempty_halts=productive, depth2_halts=deep)


def main():
    witnesses()
    traversal()
    for name, (old, new) in PAIRS.items():
        print(f"{name} source bytes  {len(old)} -> {len(new)}")
    old, new = neighborhood("v4.1"), neighborhood("v5")
    assert old == new
    print("Matched one-edit samples, v4.1", old, "v5 defaults", new)
    print("Same samples, v5 finite + indexed + emit_last", neighborhood("v5", True))
    print("Python == Numba on all witnesses, paths and samples")


if __name__ == "__main__":
    main()
