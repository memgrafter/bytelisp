"""Directed edits, a complete substitution neighborhood and causal v6.1 witnesses."""
from dataclasses import dataclass, replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bytelisp as bl
import bytelisp_numba as nb


@dataclass(frozen=True)
class Witness:
    name: str
    program: str
    inputs: tuple
    answer: bytes
    change_turn: int = 0
    cap: int = 32
    policy: str = "commit_on_halt"


SINGLE = "?=,0AW0,R0"
STORE = "?=,0AW,,R,"
OVERWRITE = "?=,0AW0,?=,0.W0,0R0"
UPDATE = "?=,0AW0JvB__R0+D$,R0"
TWO_WRITES = ([0, 4, 37], [0, 9, 82])
OVERWRITE_INPUTS = ([0, 21], [1, 0, 73], [1, 1])
CASES = (
    Witness("silent register", SINGLE, ([0, 37], [1]), bytes([37])),
    Witness("two addresses", STORE, TWO_WRITES + ([1, 4], [1, 9]), bytes([82]), 1),
    Witness("query first", STORE, TWO_WRITES + ([1, 4],), bytes([37])),
    Witness("query second", STORE, TWO_WRITES + ([1, 9],), bytes([82]), 1),
    Witness("overwrite", OVERWRITE, OVERWRITE_INPUTS, bytes([73]), 1),
    Witness("rollback", OVERWRITE, OVERWRITE_INPUTS, bytes([21]), cap=2),
    Witness("partial overwrite", OVERWRITE, OVERWRITE_INPUTS, bytes([73]), 1, 2, "commit_partial"),
    Witness("indirect lookup", "?=,0AW,,RR,", ([0, 4, 9], [0, 9, 82], [1, 4]), bytes([82]), 1),
    Witness("fold updates", UPDATE, ([0, 3, 1], [0, 4, 1, 5], [1]), bytes([14])),
)


def both(name, *args, **kwargs):
    result = getattr(bl, name)(*args, **kwargs)
    assert result == getattr(nb, name)(*args, **kwargs), (name, args, kwargs)
    return result


def spec(turns=2, **options):
    # A real private draw is made even in the isolated condition.
    return bl.EpisodeSpec(version="v6.1", turns=turns, prelude="W0,", turn_step_budget=160,
                          pair_budget=64, **options)


def verify(case):
    s = spec(len(case.inputs), transition_commit=case.policy, cap=case.cap)
    row, = both("pack_batch", [case.program], [0], spec=s, buffers=[case.inputs])
    result = both("diagnose_memory", case.program, case.inputs, spec=s, change_turn=case.change_turn)
    assert result["useful_writable_memory"], case.name
    baseline, changed = result["trials"]["baseline"]
    assert baseline["outputs"][-1] == case.answer == row["out"][-len(case.answer):]
    assert changed["outputs"][-1] != case.answer
    assert row["snapshots"]["body"] == baseline["snapshot"]
    assert row["telemetry"]["cross_turn_reads"] and not row["telemetry"]["prelude_reads"]
    if case.name == "rollback":
        assert row["telemetry"]["rolled_back_write_turns"] == 1
    if case.name == "partial overwrite":
        assert row["telemetry"]["partial_write_turns"] == 1
    if case.name == "two addresses":
        assert baseline["outputs"] == (b"", b"", bytes([37]), bytes([82]))
    return row, result


def insertion_path():
    """Start with a real preload reader. Insert one prefix symbol per step."""
    p = "R0"
    path = []
    s = spec(prelude_mode="preload", cap=16)
    for symbol in ("", ",", "0", "W", "A", ",", "?"):
        p = symbol + p
        result = both("diagnose_memory", p, ([1, 37], []), spec=s)
        assert result["conclusive"]
        path.append((p, result["useful_writable_memory"]))
    assert not any(hit for _, hit in path[:-1])
    assert path[-1] == ("?,AW0,R0", True)
    assert result["trials"]["baseline"][0]["outputs"] == (b"", bytes([37]))
    return path


def traversals():
    # Exhaust every single substitution of a non-writing, silent arithmetic precursor.
    inputs = ([0, 37], [1])
    s = spec(cap=16)
    precursor = SINGLE.replace("W", "+")
    assert not both("diagnose_memory", precursor, inputs, spec=s)["useful_writable_memory"]
    hits, draws = [], 0
    for i, old in enumerate(precursor):
        for new in bl.version_spec("v6.1")[0]:
            if old == new:
                continue
            p = precursor[:i] + new + precursor[i + 1:]
            draws += 1
            d = both("diagnose_memory", p, inputs, spec=s)
            if d["useful_writable_memory"]:
                hits.append(p)
    assert SINGLE in hits

    # Mutate the read address first, then the write address. Query a nonzero key.
    path = (SINGLE, SINGLE[:-1] + ",", STORE)
    keys = TWO_WRITES + ([1, 4],)
    flags = []
    for p in path:
        d = both("diagnose_memory", p, keys, spec=replace(s, turns=3))
        flags.append(d["useful_writable_memory"])
    assert flags == [False, False, True]
    # Graft a fold in place of W's value operand. A standalone fold has no carry.
    donor = "JvB__R0+D$,"
    graft = SINGLE.replace("W0,", "W0" + donor)
    assert graft == UPDATE
    data = CASES[-1].inputs
    for p, expected in (("JB__0+D$,", False), (SINGLE, False), (graft, True)):
        d = both("diagnose_memory", p, data, spec=replace(s, turns=3))
        assert d["useful_writable_memory"] == expected
    # Positive access to a real preload is still a negative memory control.
    free = both("diagnose_memory", "R0", inputs, spec=replace(s, prelude_mode="preload"))
    assert free["trials"]["baseline"][0]["outputs"][-1] and not free["useful_writable_memory"]
    return draws, hits, path, graft


if __name__ == "__main__":
    for case in CASES:
        row, result = verify(case)
        print(case.name, case.program, list(case.answer), "useful", result["useful_writable_memory"])
    print("insertions", insertion_path())
    draws, hits, path, graft = traversals()
    print("single substitutions", draws, "causal hits", len(hits), hits)
    print("address edits", " -> ".join(path))
    print("fold graft", graft)
    print("Python == Numba")
