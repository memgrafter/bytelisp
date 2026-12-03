#!/usr/bin/env python3
"""ByteLisp v4.1 Bootstrapping Sequence Demo (L0 -> L5, Milestones M0-M4).

Demonstrates a 7-program persistent per-round REPL sequence in ByteLisp v4.1:
  Program 0 (L0):  Define slot 10 = inc(x) = x + 1                       (persistent def)
  Program 1 (L1):  Define slot 20 = tri(n) = n + tri(n-1)                (self-recursion -> M1)
  Program 2 (L2a): Define slot 25 = double_inc(x) = inc(x + x)           (depth-2 call)
  Program 3 (L2b): Define slot 30 = f(x) = double_inc(x + 1) = 2x + 3    (depth-3 chain 30->25->10 -> M2)
  Program 4 (L3):  Define slot 50 = make_doubler(ast) -> (+ ast ast)     (AST-emitting compiler -> M3)
  Program 5 (L4):  Run compiler: slot 60 = make_doubler('(^ $))          (compiled AST written to slot 60)
  Program 6 (L5):  Execute all layers & call compiled slot 60 on 5       (compiled reuse -> M4)

Run:
    python examples/bootstrap_v41.py
"""

from __future__ import annotations

import numpy as np

import bytelisp as BL
import bytelisp_numba as BN


# --- Slot-index expressions (ByteLisp has only 0 and ^/+/* for byte literals) ---
S10 = "+^^^^^0^^^^^0"              # 5 + 5 = 10
S20 = "*^^^^0^^^^^0"               # 4 * 5 = 20
S25 = "*^^^^^0^^^^^0"              # 5 * 5 = 25
S30 = "+*^^^^0^^^^^0+^^^^^0^^^^^0" # (4 * 5) + (5 + 5) = 30
S50 = "*+^^^^^0^^^^^0^^^^^0"       # (5 + 5) * 5 = 50
S60 = "*+^^^^^0^^^^^0^^^^^^0"      # (5 + 5) * 6 = 60


BOOTSTRAP_STEPS: list[dict[str, str]] = [
    {
        "stage": "L0  Define primitive (slot 10)",
        "code": f"W{S10}'^$",
        "lisp": "(W 10 '(^ $))                        ; inc(x) = x + 1",
    },
    {
        "stage": "L1  Define self-recursive fn (slot 20)",
        "code": f"W{S20}'?=$00+$!R{S20}v$",
        "lisp": "(W 20 '(? (= $ 0) 0 (+ $ (! (R 20) (v $))))) ; tri(n) = 1+..+n",
    },
    {
        "stage": "L2a Define depth-2 composer (slot 25)",
        "code": f"W{S25}'!R{S10}+$$",
        "lisp": "(W 25 '(! (R 10) (+ $ $)))           ; double_inc(x) = inc(2x)",
    },
    {
        "stage": "L2b Define depth-3 composer (slot 30)",
        "code": f"W{S30}'!R{S25}^$",
        "lisp": "(W 30 '(! (R 25) (^ $)))             ; f(x) = double_inc(x+1) = 2x+3",
    },
    {
        "stage": "L3  Define AST compiler (slot 50)",
        "code": f"W{S50}'.A'+__.$.$_",
        "lisp": "(W 50 '(. (A '(+ _ _)) (. $ (. $ _)))) ; compile(ast) -> (+ ast ast)",
    },
    {
        "stage": "L4  Compile & store into slot 60",
        "code": f"W{S60}!R{S50}'^$",
        "lisp": "(W 60 (! (R 50) '(^ $)))             ; slot 60 <- (+ (^ $) (^ $))",
    },
    {
        "stage": "L5  Call stack + compiled slot 60",
        "code": f"!R{S20}^^^^0!R{S30}^^^0!.A'+__.'$.'$_^^^^^^^0!R{S60}^^^^^0",
        "lisp": "(! (R 20) 4)  (! (R 30) 3)  (! (+ $ $) 7)  (! (R 60) 5)  -> [10, 9, 14, 12]",
    },
]


def format_value(v) -> str:
    """Pretty-print a ByteLisp runtime value / AST pair tree as readable prefix Lisp."""
    if v is None:
        return "_"
    if isinstance(v, int):
        ch = chr(v) if 32 <= v < 127 else None
        if ch and ch in BL.ARITY:
            return ch
        return str(v)
    if isinstance(v, tuple):
        # Decode proper cons-list (head, (arg0, (arg1, ... NIL))) as (op arg0 arg1 ...)
        items = []
        cur = v
        while isinstance(cur, tuple):
            items.append(cur[0])
            cur = cur[1]
        if cur is None and items:
            return "(" + " ".join(format_value(x) for x in items) + ")"
        return f"({format_value(v[0])} . {format_value(v[1])})"
    return repr(v)


def main() -> None:
    programs = [s["code"] for s in BOOTSTRAP_STEPS]
    eval_seeds = np.arange(1, len(programs) * 3 + 1, dtype=np.uint64).reshape(len(programs), 3)

    print("=" * 88)
    print("ByteLisp v4.1 Bootstrapping Sequence (256-slot persistent REPL, L0 -> L5)")
    print("=" * 88)

    # Walk step-by-step with reference oracle so we can inspect each slot AST & provenance live
    image = BN.PersistentImage(256)
    for j, step in enumerate(BOOTSTRAP_STEPS):
        ref = BN.run_reference(
            step["code"], T=32, max_steps=40_000, max_pairs=2048,
            seed=0, version="v4.1", init_image=image, return_machine=True,
        )
        m = ref["machine"]
        written = [s for s in range(256) if m.write_mask[s]]
        read = [s for s in range(256) if m.read_mask[s]]
        called = [s for s in range(256) if m.call_mask[s]]
        self_rec = [s for s in range(256) if m.self_rec_mask[s]]
        ast_emit = [s for s in range(256) if m.ast_emit_mask[s]]
        comp_slots = [s for s in range(256) if m.compiled_slot_mask[s]]

        # Commit Phase 1 write into persistent image (mirroring run_round_batch)
        committed = False
        if written:
            cand, capped = BN.compact_image_from_python(m.t, max_image_pairs=4096, prev_image=image)
            if not capped:
                for s in written:
                    cand.writer_idx[s] = j
                    cand.compiled_slot[s] = bool(m.compiled_slot_mask[s])
                image = cand
                committed = True

        # Phase 2 eval snapshot on 3 seeds
        ev = BN.run_batch(
            [step["code"]] * 3, eval_seeds[j], T=32, max_steps=10_000, max_pairs=512,
            version="v4.1", init_image=image,
        )
        out_bytes = ev["out"][0, :int(ev["n_out"][0])].tolist()

        print(f"\n[{j}] {step['stage']}")
        print(f"    raw : {step['code']}")
        print(f"    lisp: {step['lisp']}")
        print(f"    phase1: steps={ref['steps']}, out={ref['out'][:ref['n_out']]}, committed={committed}, "
              f"image_pairs={image.n_pairs}")
        print(f"    slots : read={read} write={written} call={called} self_rec={self_rec} "
              f"ast_emit={ast_emit} compiled_write={comp_slots} max_call_depth={m.max_slot_call_depth}")
        if written:
            py_tbl = image.to_python_table()
            for s in written:
                tag = " [COMPILED AST]" if image.compiled_slot[s] else " [quoted/data]"
                print(f"    slot[{s}]{tag} = {format_value(py_tbl[s])}")
        print(f"    phase2: out(seed0..2)={out_bytes} (identical across 3 seeds: "
              f"{all(np.array_equal(ev['out'][0], ev['out'][k]) for k in range(3))})")

    # Run the entire round via canonical Numba executor and verify 1:1 parity with reference
    fast = BN.run_round_batch(
        programs, eval_seeds, T=32, max_steps=10_000, max_pairs=512,
        compile_max_steps=40_000, compile_max_pairs=2048, max_image_pairs=4096, version="v4.1",
    )
    oracle = BN.run_round_reference(
        programs, eval_seeds, T=32, max_steps=10_000, max_pairs=512,
        compile_max_steps=40_000, compile_max_pairs=2048, max_image_pairs=4096, version="v4.1",
    )
    assert np.array_equal(fast["out"], oracle["out"])
    assert fast["image"].equals(oracle["image"])
    assert fast["telemetry"] == oracle["telemetry"]

    print("\n" + "=" * 88)
    print("Round Telemetry (Numba run_round_batch == Python run_round_reference: 1:1 EXACT)")
    print("=" * 88)
    telem = fast["telemetry"]
    for k, v in telem.items():
        if k != "milestones":
            print(f"  {k:20s}: {v}")
    print("  milestones:")
    for mk, mv in telem["milestones"].items():
        print(f"    {mk:18s}: {'PASS' if mv else 'FAIL'}")

    print("\nFinal persistent image (non-empty slots):")
    tbl = fast["image"].to_python_table()
    for s in range(256):
        if tbl[s] is not None:
            tag = "COMPILED" if fast["image"].compiled_slot[s] else "defined "
            print(f"  slot[{s:3d}] (writer={fast['image'].writer_idx[s]}, {tag}): {format_value(tbl[s])}")


if __name__ == "__main__":
    main()
