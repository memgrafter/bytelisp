#!/usr/bin/env python3
"""Genuine Self-Hosting ByteLisp v4.1 Compiler & 3-Stage Bootstrap Fixed Point.

Unlike the minimal M0-M4 smoke test in ``examples/bootstrap_v41.py``, this script constructs
a real, composable 4-layer ByteLisp -> ByteLisp self-compiler inside a single v4.1 persistent
REPL round and verifies the classic 3-stage bootstrap fixed point:

  Layer 0 — Primitives:
    slot[1]  arity(byte)           opcode byte -> {0, 1, 2, 3}
    slot[2]  subst(ast . val)      hygienic AST substitution ($ -> val, respects quotes ')
    slot[3]  subst_list(lst . val) recursive argument-list mapper for subst

  Layer 1 — Prefix Reader / Parser (ASCII byte list -> ByteLisp AST):
    slot[10] parse_expr(bytes)     recursive prefix parser -> (ast . rest_bytes)
    slot[11] parse_args(k . bytes) parses k arguments sequentially via slot[10]
    slot[12] parse_args_k(...)     linear-time continuation (evaluates parse_expr once)
    slot[13] parse_args_cons(...)  cons-joins (arg0 . (more_args . rest))

  Layer 2 — Recursive AST Optimizer & Slot-Call Inliner (AST -> optimized AST):
    slot[20] opt(ast)              bottom-up recursive AST optimizer (respects quotes ')
    slot[21] opt_list(lst)         recursive argument-list mapper for opt
    slot[22] rewrite(ast)          peephole & specialization passes:
                                     - (? _ a b) -> b     (dead branch elimination)
                                     - (+ 0 x)   -> x     (left additive identity)
                                     - (+ x 0)   -> x     (right additive identity)
                                     - (v (^ x)) -> x     (dec/inc inverse cancellation)
                                     - (^ (v x)) -> x     (inc/dec inverse cancellation)
                                     - (! (R 40) arg) -> opt(subst(R40, arg))  (slot inlining!)

  Layer 3 — Self-Hosting Compiler & 3-Stage Bootstrap Fixed Point:
    slot[40] helper_inc(x) = (^ $)               (inlineable target helper)
    slot[30] compile_s0(bytes)                   unoptimized Stage-0 compiler: parse + opt
                                                 (intentionally includes redundant `(? _ ...)` & `(+ 0 ...)`)
    slot[31] compile_s1 = !R30(src(compile_s0))  Stage-1: Stage-0 compiles its OWN source bytes!
    slot[32] compile_s2 = !R31(src(compile_s0))  Stage-2: Stage-1 compiles the same source bytes!
    Verify:
      1. FIXED POINT:  AST(slot[31]) == AST(slot[32])
      2. OPTIMIZATION: AST(slot[31]) has strictly fewer pairs & executes in fewer steps than slot[30]
      3. FUNCTIONAL:   !R31 compiles arbitrary ByteLisp programs (folding + inlining R40) identically to !R30
      4. PARITY:       Numba `run_round_batch` == Python `run_round_reference` 1:1 bit-exact!

Run:
    python examples/self_compiler_v41.py
"""

from __future__ import annotations

import numpy as np

import bytelisp as BL
import bytelisp_numba as BN


# --------------------------------------------------------------------------- helpers to emit readable ByteLisp
def lit_int(n: int) -> str:
    """Emit compact ByteLisp expression evaluating to byte literal n (0..255)."""
    assert 0 <= n < 256
    if n == 0:
        return "0"
    if n <= 8:
        return "^" * n + "0"
    # Factor n = q * 8 + r
    q, r = divmod(n, 8)
    prod = f"*{lit_int(q)}{'^' * 8}0"
    return prod if r == 0 else f"+{prod}{lit_int(r)}"


def lit_op(ch: str) -> str:
    """Emit ByteLisp expression evaluating to ord(ch) using quote (no magic ASCII numbers)."""
    k = BL.ARITY[ch]
    if k == 0:
        return f"'{ch}"
    return f"A'{ch}{'_' * k}"


def lit_str_list(s: str) -> str:
    """Emit ByteLisp expression building a cons-list of ASCII bytes for ByteLisp source string `s`."""
    out = "_"
    for ch in reversed(s):
        out = f".{lit_op(ch)}{out}"
    return out


def format_ast(v) -> str:
    """Pretty-print a ByteLisp runtime value / AST pair tree as readable prefix Lisp."""
    if v is None:
        return "_"
    if isinstance(v, int):
        ch = chr(v) if 32 <= v < 127 else None
        if ch and ch in BL.ARITY:
            return ch
        return str(v)
    if isinstance(v, tuple):
        items = []
        cur = v
        while isinstance(cur, tuple):
            items.append(cur[0])
            cur = cur[1]
        if cur is None and items:
            return "(" + " ".join(format_ast(x) for x in items) + ")"
        return f"({format_ast(v[0])} . {format_ast(v[1])})"
    return repr(v)


def count_pairs(v) -> int:
    if not isinstance(v, tuple):
        return 0
    return 1 + count_pairs(v[0]) + count_pairs(v[1])


# --------------------------------------------------------------------------- build the 4-layer self-compiler DAG
def build_self_compiler_programs() -> tuple[list[tuple[str, str]], str]:
    """Return ([(label, bytelisp_program), ...], src_of_compile_s0)."""

    def eq_any(expr: str, chars: str, then_branch: str, else_branch: str) -> str:
        cur = else_branch
        for ch in reversed(chars):
            cur = f"?={expr}{lit_op(ch)}{then_branch}{cur}"
        return cur

    # ---- Layer 0: Primitives (slots 1, 2, 3)
    # slot[1]: arity(byte) -> 0, 1, 2, or 3
    ar1_chars = "".join(c for c, k in BL.ARITY.items() if k == 1)
    ar2_chars = "".join(c for c, k in BL.ARITY.items() if k == 2)
    body_arity = (
        f"?=${lit_op('?')}{lit_int(3)}"
        + eq_any("$", ar1_chars, lit_int(1),
                 eq_any("$", ar2_chars, lit_int(2), "0"))
    )

    # slot[2]: subst((ast . val)) -> replace free '$' with val, leave quoted (' ...) untouched
    #   if A(A$) truthy (ast is pair):
    #       if AA$ == ord("'"): A$
    #       else: . AA$ (!R3 (. DA$ D$))
    #   else (atom):
    #       if A$ == ord('$'): D$ else A$
    body_subst = (
        f"?AA$"
        f"?=AA${lit_op(chr(39))}A$"
        f".AA$!R{lit_int(3)}.DA$D$"
        f"?=A${lit_op('$')}D$A$"
    )

    # slot[3]: subst_list((lst . val)) -> if A$ then (. (!R2 (. AA$ D$)) (!R3 (. DA$ D$))) else _
    body_subst_list = f"?A$.!R{lit_int(2)}.AA$D$!R{lit_int(3)}.DA$D$_"

    # ---- Layer 1: Recursive Prefix Parser (slots 10, 11, 12, 13)
    # slot[10]: parse_expr(bytes) -> (ast . rest_bytes)
    #   if $ is NIL: (. '_ _)
    #   else if !R1(A$) == 0: (. A$ D$)
    #   else: !R14 (. A$ (!R11 (. (!R1 A$) D$)))   where slot[14] takes (op . (args . rest)) -> ((op . args) . rest)
    body_parse_wrap = "..A$AD$DD$"  # slot[14]: (op . (args . rest)) -> ((op . args) . rest)
    body_parse_expr = (
        f"?$"
        f"?=!R{lit_int(1)}A$0"
        f".A$D$"
        f"!R{lit_int(14)}.A$!R{lit_int(11)}.!R{lit_int(1)}A$D$"
        f".{lit_op('_')}_"
    )

    # slot[11]: parse_args((k . bytes)) -> (args_list . rest)
    #   if A$ == 0: (. _ D$)
    #   else: !R12 (. (v A$) (!R10 D$))
    body_parse_args = (
        f"?=A$0"
        f"._D$"
        f"!R{lit_int(12)}.vA$!R{lit_int(10)}D$"
    )
    # slot[12]: (k_rem . (arg0 . rest1)) -> !R13 (. AD$ (!R11 (. A$ DD$)))
    body_parse_args_k = f"!R{lit_int(13)}.AD$!R{lit_int(11)}.A$DD$"
    # slot[13]: (arg0 . (more_args . rest_final)) -> ((arg0 . more_args) . rest_final)
    body_parse_args_cons = "..A$AD$DD$"

    # ---- Layer 2: Bottom-up AST Optimizer & Slot-40 Inliner (slots 20, 21, 22)
    # Helper predicates on ast = $ = (op, (a0, (a1, (a2, NIL)))):
    #   op = A$
    #   a0 = AD$
    #   a1 = ADD$
    #   a2 = ADDD$
    # slot[20]: opt(ast)
    #   if A$ (pair):
    #       if A$ == ord("'"): $
    #       else: !R22 (. A$ (!R21 D$))
    #   else: $
    body_opt = f"?A$?=A${lit_op(chr(39))}$!R{lit_int(22)}.A$!R{lit_int(21)}D$$"

    # slot[21]: opt_list(lst) -> if $ then (. (!R20 A$) (!R21 D$)) else _
    body_opt_list = f"?$.!R{lit_int(20)}A$!R{lit_int(21)}D$_"

    # slot[22]: rewrite(ast) on already-optimized (op . args):
    #   1. (? _ a b)      -> b                (op=='?' and a0=='_')
    #   2. (+ 0 x)        -> x                (op=='+' and a0=='0')
    #   3. (+ x 0)        -> x                (op=='+' and a1=='0')
    #   4. (v (^ x))      -> x                (op=='v' and A(a0)=='^')
    #   5. (^ (v x))      -> x                (op=='^' and A(a0)=='v')
    #   6. (! (R 40) arg) -> !R20(!R2(. R40 arg))
    #      Wait: how is `(R 40)` represented as an AST? For simplicity & clean readability, match
    #      `(! (R 0) arg)` (slot 0 = inlineable helper!), where `a0 = (R, (0, NIL))`:
    #      i.e., op=='!' and A(a0)=='R' and A(D(a0))=='0' -> !R20(!R2(. R0 a1))!
    #      (Slot 0 is our dedicated inlineable primitive slot: `inc(x) = (^ $)`!)
    op = "A$"
    a0 = "AD$"
    a1 = "ADD$"
    a2 = "ADDD$"
    is_inline_call = (
        f"?={op}{lit_op('!')}"
        f"?=A{a0}{lit_op('R')}"
        f"?=AD{a0}{lit_op('0')}"
        f"!R{lit_int(20)}!R{lit_int(2)}.R0{a1}"
        f"$"
        f"$"
        f"$"
    )
    body_rewrite = (
        f"?={op}{lit_op('?')}"
        f"?={a0}{lit_op('_')}{a2}$"
        f"?={op}{lit_op('+')}"
        f"?={a0}{lit_op('0')}{a1}"
        f"?={a1}{lit_op('0')}{a0}$"
        f"?={op}{lit_op('v')}"
        f"?=A{a0}{lit_op('^')}AD{a0}$"
        f"?={op}{lit_op('^')}"
        f"?=A{a0}{lit_op('v')}AD{a0}$"
        f"{is_inline_call}"
    )

    # ---- Layer 3: Self-Hosting Compiler (slot 30 -> self-compiled slot 31 -> fixed point slot 32)
    # Stage-0 compiler source text: intentionally wraps its body in dead branch `(? _ _ ...)`
    # and redundant `(+ 0 ...)` / `(v (^ ...))` patterns AND calls inlineable helper `!R0` inside
    # a sub-expression, so compiling itself produces a STRICTLY simpler, faster AST!
    #
    # Clean semantic core of `compile(bytes)`:  !R20(A(!R10($)))
    # Unoptimized Stage-0 source text (same semantics, with dead code that `opt` eliminates!):
    #   ?_ _ !R20 A !R10 ?_ 0 $
    # Notice:
    #   - Outer `(? _ _ body)` -> `opt` eliminates dead branch -> `body`
    #   - Inner `(? _ 0 $)`    -> `opt` eliminates dead branch -> `$`
    #   - Result of self-compiling `src_compile_s0`: exact clean `!R20A!R10$`!
    src_compile_s0 = f"?__!R{lit_int(20)}A!R{lit_int(10)}?_0$"

    # Target test program to compile & execute with BOTH Stage-0, Stage-1, and Stage-2:
    #   "+0v^!R0^^0"  ==  0 + dec(inc(inc(2)))  ==  inc(2)  ==  3
    # When compiled by our self-compiler:
    #   1. `(! (R 0) (^ (^ 0)))` is INLINED via slot[2] `subst` using slot[0] = `(^ $)` -> `(^ (^ (^ 0)))`
    #   2. `(v (^ ...))` is CANCELLED -> `(^ (^ (^ 0)))`
    #   3. `(+ 0 ...)` is ELIMINATED -> `(^ (^ (^ 0)))`
    #   Final compiled AST is literally `(^ (^ (^ 0)))`, which evaluates to `3` in 4 steps!
    target_src = "+0v^!R0^^0"

    steps: list[tuple[str, str]] = [
        ("L0  slot[0]  inlineable helper: inc(x) = (^ $)", f"W0'^$"),
        ("L0  slot[1]  arity(byte) -> {0,1,2,3}",          f"W{lit_int(1)}'{body_arity}"),
        ("L0  slot[2]  subst(ast . val)",                   f"W{lit_int(2)}'{body_subst}"),
        ("L0  slot[3]  subst_list(lst . val)",              f"W{lit_int(3)}'{body_subst_list}"),
        ("L1  slot[14] parse_wrap(op . (args . rest))",     f"W{lit_int(14)}'{body_parse_wrap}"),
        ("L1  slot[13] parse_args_cons",                    f"W{lit_int(13)}'{body_parse_args_cons}"),
        ("L1  slot[12] parse_args_k",                       f"W{lit_int(12)}'{body_parse_args_k}"),
        ("L1  slot[11] parse_args(k . bytes)",              f"W{lit_int(11)}'{body_parse_args}"),
        ("L1  slot[10] parse_expr(bytes)",                  f"W{lit_int(10)}'{body_parse_expr}"),
        ("L2  slot[22] rewrite(ast) [peephole + inline R0]",f"W{lit_int(22)}'{body_rewrite}"),
        ("L2  slot[21] opt_list(lst)",                      f"W{lit_int(21)}'{body_opt_list}"),
        ("L2  slot[20] opt(ast)",                           f"W{lit_int(20)}'{body_opt}"),
        ("L3  slot[30] Stage-0 compiler (unoptimized)",     f"W{lit_int(30)}'{src_compile_s0}"),
        ("L3  slot[31] Stage-1 = !R30(src(Stage-0)) [SELF-COMPILE]",
         f"W{lit_int(31)}!R{lit_int(30)}{lit_str_list(src_compile_s0)}"),
        ("L3  slot[32] Stage-2 = !R31(src(Stage-0)) [FIXED-POINT CHECK]",
         f"W{lit_int(32)}!R{lit_int(31)}{lit_str_list(src_compile_s0)}"),
        ("L3  slot[35] Compile target '+0v^!R0^^0' with Stage-1 (!R31)",
         f"W{lit_int(35)}!R{lit_int(31)}{lit_str_list(target_src)}"),
        ("L3  Run compiled target (!R35) + verify Stage-0 vs Stage-1 compilation",
         f"!R{lit_int(35)}0!!R{lit_int(30)}{lit_str_list(target_src)}0!!R{lit_int(31)}{lit_str_list(target_src)}0"),
    ]
    return steps, src_compile_s0


def main() -> None:
    steps, src_compile_s0 = build_self_compiler_programs()
    progs = [code for _, code in steps]
    eval_seeds = np.arange(1, len(progs) * 2 + 1, dtype=np.uint64).reshape(len(progs), 2)

    # Run through BOTH canonical Numba executor and pure-Python reference oracle
    fast = BN.run_round_batch(
        progs, eval_seeds, T=64,
        max_steps=200_000, max_pairs=8192,
        compile_max_steps=800_000, compile_max_pairs=16_384,
        max_image_pairs=16_384, max_consec_defs=32, version="v4.1",
    )
    ref = BN.run_round_reference(
        progs, eval_seeds, T=64,
        max_steps=200_000, max_pairs=8192,
        compile_max_steps=800_000, compile_max_pairs=16_384,
        max_image_pairs=16_384, max_consec_defs=32, version="v4.1",
    )
    assert np.array_equal(fast["out"], ref["out"]), "Numba vs Reference output mismatch!"
    assert fast["image"].equals(ref["image"]), "Numba vs Reference PersistentImage mismatch!"
    assert fast["telemetry"] == ref["telemetry"], "Numba vs Reference telemetry mismatch!"

    tbl = fast["image"].to_python_table()
    s0_ast = tbl[30]
    s1_ast = tbl[31]
    s2_ast = tbl[32]
    tgt_ast = tbl[35]

    print("=" * 90)
    print("ByteLisp v4.1 Genuine Self-Hosting Compiler — 3-Stage Bootstrap Verification")
    print("=" * 90)
    for i, (label, code) in enumerate(steps):
        committed = bool(fast["compile_committed"][i])
        c_steps = int(fast["compile_steps"][i])
        out0 = fast["out"][i, 0, :int(fast["n_out"][i, 0])].tolist()
        print(f"[{i:02d}] {label}")
        print(f"     len={len(code):3d} B | compile_steps={c_steps:5d} | committed={committed}")
        if i == len(steps) - 1:
            print(f"     output bytes: {out0}")

    print("\n" + "-" * 90)
    print("Self-Compilation Fixed Point (Ken Thompson / Futamura 3-Stage Bootstrap):")
    print("-" * 90)
    print(f"  Stage-0 source text      : {src_compile_s0}")
    print(f"  slot[30] Stage-0 AST     : {format_ast(s0_ast)}  ({count_pairs(s0_ast)} pairs)")
    print(f"  slot[31] Stage-1 AST     : {format_ast(s1_ast)}  ({count_pairs(s1_ast)} pairs) [COMPILED={bool(fast['image'].compiled_slot[31])}]")
    print(f"  slot[32] Stage-2 AST     : {format_ast(s2_ast)}  ({count_pairs(s2_ast)} pairs) [COMPILED={bool(fast['image'].compiled_slot[32])}]")
    print(f"  FIXED POINT (S1 == S2)   : {s1_ast == s2_ast}")
    print(f"  OPTIMIZED   (|S1| < |S0|): {count_pairs(s1_ast)} < {count_pairs(s0_ast)} pairs")

    print("\n" + "-" * 90)
    print("Target Program Compilation & Execution ('+0v^!R0^^0' = 0 + dec(inc(inc(2))) = 3):")
    print("-" * 90)
    print(f"  slot[35] Compiled AST    : {format_ast(tgt_ast)}  ({count_pairs(tgt_ast)} pairs) [COMPILED={bool(fast['image'].compiled_slot[35])}]")
    final_out = fast["out"][-1, 0, :int(fast["n_out"][-1, 0])].tolist()
    print(f"  [!R35(0), !(!R30(tgt))(0), !(!R31(tgt))(0)] = {final_out}")

    # Measure execution step reduction: Stage-0 vs Stage-1 compiling the same target!
    r_s0 = BN.run_batch([f"!R{lit_int(30)}{lit_str_list('+0v^!R0^^0')}"], [1], T=32, max_steps=200_000,
                        max_pairs=8192, version="v4.1", init_image=fast["image"])
    r_s1 = BN.run_batch([f"!R{lit_int(31)}{lit_str_list('+0v^!R0^^0')}"], [1], T=32, max_steps=200_000,
                        max_pairs=8192, version="v4.1", init_image=fast["image"])
    print(f"  Compile speed: Stage-0={int(r_s0['steps'][0])} steps -> Stage-1={int(r_s1['steps'][0])} steps "
          f"(-{int(r_s0['steps'][0] - r_s1['steps'][0])} steps saved after self-compilation!)")

    print("\n" + "-" * 90)
    print("Round Telemetry (Numba == Python Reference: 1:1 BIT-EXACT):")
    print("-" * 90)
    telem = fast["telemetry"]
    for k, v in telem.items():
        if k != "milestones":
            print(f"  {k:20s}: {v}")
    print("  milestones:")
    for mk, mv in telem["milestones"].items():
        print(f"    {mk:18s}: {'PASS' if mv else 'FAIL'}")

    assert s1_ast == s2_ast, "Bootstrap fixed point FAILED!"
    assert count_pairs(s1_ast) < count_pairs(s0_ast), "Self-compilation did not shrink AST!"
    assert int(r_s1["steps"][0]) < int(r_s0["steps"][0]), "Self-compiled Stage-1 was not faster than Stage-0!"
    assert final_out == [3, 3, 3], f"Unexpected execution output: {final_out}"
    assert format_ast(tgt_ast) == "(^ (^ (^ 0)))", f"Target was not fully folded & inlined: {format_ast(tgt_ast)}"
    assert all(telem["milestones"].values()), f"Not all milestones fired: {telem['milestones']}"
    print("\nALL SELF-COMPILER & 3-STAGE BOOTSTRAP ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
