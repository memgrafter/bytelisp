"""Fast parallel batch interpreter for bytelisp (v1 through v6.1) using Numba.

Matches ``bytelisp.Machine(..., rng=SplitMix64(seed), version=version)`` 1:1 on output bytes,
emitted length, step count, max eval depth, stop reason, and pair allocations.
"""

from __future__ import annotations

import sys
from typing import NamedTuple

import numpy as np
from numba import njit, prange

import bytelisp as bl
from bytelisp import (
    ARITY, EpisodeSpec, RAMSnapshot,
    HALT, OUTPUT, STEPS, MEMORY, STOP_NAMES,
    SplitMix64, splitmix64,
    END,
    NIL,
    VERSIONS,
    Limit,
    Machine,
    table_size,
)


class _InstrumentedMachine(Machine):
    """Reference Machine subclass tracking steps, stop reason, eval depth, and v4.1 emergence provenance."""

    def __init__(self, seed=0, limit=4095, steps=10 ** 6, max_pairs=None, rng=None, version="v4",
                 init_table=None, arity=None):
        super().__init__(seed=seed, limit=limit, steps=steps, max_pairs=max_pairs, rng=rng,
                         version=version, init_table=init_table, arity=arity)
        self.used = 0
        self.depth = self.max_depth = 0
        self.stop = HALT
        self._dyn_pair_ids: set[int] = set()
        self.read_mask = np.zeros(self._tsize, dtype=np.bool_)
        self.write_mask = np.zeros(self._tsize, dtype=np.bool_)
        self.call_mask = np.zeros(self._tsize, dtype=np.bool_)
        self.self_rec_mask = np.zeros(self._tsize, dtype=np.bool_)
        self.ast_emit_mask = np.zeros(self._tsize, dtype=np.bool_)
        self.compiled_slot_mask = np.zeros(self._tsize, dtype=np.bool_)
        self.ast_emit_count = 0
        self.max_slot_call_depth = 0
        self._slot_refcnt: dict[int, int] = {}
        self._last_read_slot = -1
        self._last_bang_src_slot = -1

    def tick(self):
        self.steps -= 1
        if len(self.row) >= self.limit:
            self.stop = OUTPUT
            raise Limit
        if self.steps < 0:
            self.stop = STEPS
            raise Limit
        self.used += 1

    def _alloc_pair(self, p, q):
        if self.max_pairs is not None and self.pairs >= self.max_pairs:
            self.stop = MEMORY
            raise Limit
        self.pairs += 1
        cell = (p, q)
        self._dyn_pair_ids.add(id(cell))
        return cell

    def _is_valid_op_ast(self, v) -> bool:
        if not isinstance(v, tuple):
            return False
        hd = v[0]
        if not isinstance(hd, int) or not (0 <= hd < 256):
            return False
        return self._arity.get(chr(hd), 0) > 0

    def ev(self, t, a):
        self.tick()
        self._last_read_slot = -1
        self._last_bang_src_slot = -1
        if not isinstance(t, tuple):
            c = chr(t) if isinstance(t, int) else ""
            if c == "0": return 0
            if c == ",": return self.rng.randrange(256)
            if c and c in "xyz": return self.h["xyz".index(c)]
            if c == "$": return a
            return NIL
        head, args = t
        c = chr(head) if isinstance(head, int) else ""
        if self._arity.get(c, 0) == 0 or c == "@":
            return NIL
        if c == "'":
            return self.arg(args, 0)
        if c == "?":
            return self.ev(self.arg(args, 1 if self.ev(self.arg(args, 0), a) is not NIL else 2), a)
        if c == "C":
            return self.ev(self.arg(args, 0 if (self.rng.randrange(256) & 1) == 0 else 1), a)
        if c == "J":
            count = self.ev(self.arg(args, 0), a)
            acc = self.ev(self.arg(args, 1), a)
            for i in range(count if isinstance(count, int) else 0):
                self.tick()
                acc = self.ev(self.arg(args, 2), self._alloc_pair(i, acc))
            self._last_read_slot = self._last_bang_src_slot = -1
            return acc
        if c == "U":
            cnt_v = self.ev(self.arg(args, 0), a)
            cnt = cnt_v if isinstance(cnt_v, int) else 0
            if cnt == 0:
                self._last_read_slot = -1
                self._last_bang_src_slot = -1
                return NIL
            expr = self.arg(args, 1)
            vals = []
            for _ in range(cnt):
                v = self.ev(expr, a)
                if self.max_pairs is not None and self.pairs >= self.max_pairs:
                    self.stop = MEMORY
                    raise Limit
                self.pairs += 1
                vals.append(v)
            res = NIL
            for v in reversed(vals):
                res = (v, res)
                self._dyn_pair_ids.add(id(res))
            self._last_read_slot = -1
            self._last_bang_src_slot = -1
            return res
        p = self.ev(self.arg(args, 0), a)
        p_read_slot = self._last_read_slot
        if c in "^vADHR":
            self._last_read_slot = -1
            self._last_bang_src_slot = -1
            n = p if isinstance(p, int) else 0
            if c == "^": return (n + 1) % 256
            if c == "v": return (n - 1) % 256
            if c == "A": return p[0] if isinstance(p, tuple) else NIL
            if c == "D": return p[1] if isinstance(p, tuple) else NIL
            if c == "R":
                idx = n & self._tmask
                self.read_mask[idx] = True
                self._last_read_slot = idx
                return self.t[idx]
            return self.h[n]
        q = self.ev(self.arg(args, 1), a)
        q_bang_src = self._last_bang_src_slot
        self._last_read_slot = -1
        self._last_bang_src_slot = -1
        if c == ".":
            return self._alloc_pair(p, q)
        if c == "!":
            self.depth += 1
            self.max_depth = max(self.max_depth, self.depth)
            call_slot = p_read_slot
            if call_slot >= 0:
                self.call_mask[call_slot] = True
                if call_slot in self._slot_refcnt:
                    self.self_rec_mask[call_slot] = True
            if isinstance(p, tuple) and id(p) in self._dyn_pair_ids and self._is_valid_op_ast(p):
                self.ast_emit_count += 1
                for s_id in self._slot_refcnt:
                    self.ast_emit_mask[s_id] = True
            if call_slot >= 0:
                self._slot_refcnt[call_slot] = self._slot_refcnt.get(call_slot, 0) + 1
                distinct_active = len(self._slot_refcnt)
                if distinct_active > self.max_slot_call_depth:
                    self.max_slot_call_depth = distinct_active
            try:
                res = self.ev(p, q)
            finally:
                if call_slot >= 0:
                    rc = self._slot_refcnt[call_slot] - 1
                    if rc == 0:
                        del self._slot_refcnt[call_slot]
                    else:
                        self._slot_refcnt[call_slot] = rc
                self.depth -= 1
            self._last_read_slot = -1
            self._last_bang_src_slot = call_slot
            return res
        if c == "=":
            return 1 if not isinstance(p, tuple) and not isinstance(q, tuple) and p == q else NIL
        if c == "W":
            idx = (p & self._tmask) if isinstance(p, int) else 0
            self.t[idx] = q
            self.write_mask[idx] = True
            if q_bang_src >= 0 and self._is_valid_op_ast(q):
                self.compiled_slot_mask[idx] = True
            return q
        if c == "B":
            L = len(self.row)
            cnt = q if isinstance(q, int) else 0
            if L == 0 or cnt == 0:
                return NIL
            start = max(0, L - (p if isinstance(p, int) else 0) - 1)
            end = min(L, start + cnt)
            res = NIL
            for j in range(end - 1, start - 1, -1):
                self.tick()
                res = self._alloc_pair(self.row[j], res)
            return res
        if c == "N":
            cnt = p if isinstance(p, int) else 0
            res = NIL
            for _ in range(cnt):
                self.tick()
                res = self._alloc_pair(q, res)
            return res
        m, n = (p if isinstance(p, int) else 0), (q if isinstance(q, int) else 0)
        if c == "<": return 1 if m < n else NIL
        if c == "*": return (m * n) % 256
        if c == "X": return (m ^ n) & 255
        if c == "%": return (m % n) if n != 0 else 0
        if c == ">": return (m >> n) if n < 8 else 0
        return (m + n) % 256 if c == "+" else (m - n) % 256


class PersistentImage:
    """Canonical hash-consed persistent motif/symbol table for ByteLisp v4.1 per-round REPL."""

    def __init__(self, tsize: int = 256, slots: np.ndarray | None = None,
                 car: np.ndarray | None = None, cdr: np.ndarray | None = None,
                 writer_idx: np.ndarray | None = None, compiled_slot: np.ndarray | None = None):
        self.tsize = int(tsize)
        self.slots = np.full(self.tsize, -1, dtype=np.int64) if slots is None else np.asarray(slots, dtype=np.int64)
        self.car = np.empty(0, dtype=np.int64) if car is None else np.asarray(car, dtype=np.int64)
        self.cdr = np.empty(0, dtype=np.int64) if cdr is None else np.asarray(cdr, dtype=np.int64)
        self.writer_idx = np.full(self.tsize, -1, dtype=np.int64) if writer_idx is None else np.asarray(writer_idx, dtype=np.int64)
        self.compiled_slot = np.zeros(self.tsize, dtype=np.bool_) if compiled_slot is None else np.asarray(compiled_slot, dtype=np.bool_)

    @property
    def n_pairs(self) -> int:
        return int(self.car.shape[0])

    def copy(self) -> PersistentImage:
        return PersistentImage(
            self.tsize, self.slots.copy(), self.car.copy(), self.cdr.copy(),
            self.writer_idx.copy(), self.compiled_slot.copy(),
        )

    def to_python_table(self) -> list:
        n = self.n_pairs
        nodes: list = [NIL] * n
        for idx in range(n):
            lv = int(self.car[idx])
            rv = int(self.cdr[idx])
            l_obj = NIL if lv < 0 else (lv if lv < 256 else nodes[lv - 256])
            r_obj = NIL if rv < 0 else (rv if rv < 256 else nodes[rv - 256])
            nodes[idx] = (l_obj, r_obj)
        out: list = [NIL] * self.tsize
        for k in range(self.tsize):
            v = int(self.slots[k])
            out[k] = NIL if v < 0 else (v if v < 256 else nodes[v - 256])
        return out

    def equals(self, other: PersistentImage) -> bool:
        return (
            self.tsize == other.tsize
            and np.array_equal(self.slots, other.slots)
            and np.array_equal(self.car, other.car)
            and np.array_equal(self.cdr, other.cdr)
            and np.array_equal(self.writer_idx, other.writer_idx)
            and np.array_equal(self.compiled_slot, other.compiled_slot)
        )


def compact_image_from_python(t_list: list, max_image_pairs: int = 16_384,
                              prev_image: PersistentImage | None = None) -> tuple[PersistentImage, bool]:
    tsize = len(t_list)
    new_car: list[int] = []
    new_cdr: list[int] = []
    hc: dict[tuple[int, int], int] = {}
    obj_memo: dict[int, int] = {}
    new_slots = np.full(tsize, -1, dtype=np.int64)
    for k in range(tsize):
        root = t_list[k]
        if root is NIL:
            continue
        if isinstance(root, int):
            new_slots[k] = int(root)
            continue
        stack: list[tuple[object, bool]] = [(root, False)]
        while stack:
            node, visited = stack.pop()
            if not isinstance(node, tuple):
                continue
            nid = id(node)
            if nid in obj_memo:
                continue
            if not visited:
                stack.append((node, True))
                if isinstance(node[1], tuple) and id(node[1]) not in obj_memo:
                    stack.append((node[1], False))
                if isinstance(node[0], tuple) and id(node[0]) not in obj_memo:
                    stack.append((node[0], False))
            else:
                lv = -1 if node[0] is NIL else (int(node[0]) if isinstance(node[0], int) else obj_memo[id(node[0])])
                rv = -1 if node[1] is NIL else (int(node[1]) if isinstance(node[1], int) else obj_memo[id(node[1])])
                key = (lv, rv)
                cid = hc.get(key)
                if cid is None:
                    if len(new_car) >= max_image_pairs:
                        fallback = PersistentImage(tsize) if prev_image is None else prev_image.copy()
                        return fallback, True
                    cid = 256 + len(new_car)
                    new_car.append(lv)
                    new_cdr.append(rv)
                    hc[key] = cid
                obj_memo[nid] = cid
        new_slots[k] = obj_memo[id(root)]
    img = PersistentImage(
        tsize=tsize, slots=new_slots,
        car=np.array(new_car, dtype=np.int64), cdr=np.array(new_cdr, dtype=np.int64),
        writer_idx=prev_image.writer_idx.copy() if prev_image is not None else None,
        compiled_slot=prev_image.compiled_slot.copy() if prev_image is not None else None,
    )
    return img, False


def compact_image_from_arena(tbl: np.ndarray, car: np.ndarray, cdr: np.ndarray,
                             max_image_pairs: int = 16_384,
                             prev_image: PersistentImage | None = None) -> tuple[PersistentImage, bool]:
    tsize = int(tbl.shape[0])
    new_car: list[int] = []
    new_cdr: list[int] = []
    hc: dict[tuple[int, int], int] = {}
    idx_memo: dict[int, int] = {}
    new_slots = np.full(tsize, -1, dtype=np.int64)
    for k in range(tsize):
        root = int(tbl[k])
        if root < 256:
            new_slots[k] = root
            continue
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            node, visited = stack.pop()
            if node < 256 or node in idx_memo:
                continue
            if not visited:
                stack.append((node, True))
                rv0 = int(cdr[node - 256])
                lv0 = int(car[node - 256])
                if rv0 >= 256 and rv0 not in idx_memo:
                    stack.append((rv0, False))
                if lv0 >= 256 and lv0 not in idx_memo:
                    stack.append((lv0, False))
            else:
                lv0 = int(car[node - 256])
                rv0 = int(cdr[node - 256])
                lv = lv0 if lv0 < 256 else idx_memo[lv0]
                rv = rv0 if rv0 < 256 else idx_memo[rv0]
                key = (lv, rv)
                cid = hc.get(key)
                if cid is None:
                    if len(new_car) >= max_image_pairs:
                        fallback = PersistentImage(tsize) if prev_image is None else prev_image.copy()
                        return fallback, True
                    cid = 256 + len(new_car)
                    new_car.append(lv)
                    new_cdr.append(rv)
                    hc[key] = cid
                idx_memo[node] = cid
        new_slots[k] = idx_memo[root]
    img = PersistentImage(
        tsize=tsize, slots=new_slots,
        car=np.array(new_car, dtype=np.int64), cdr=np.array(new_cdr, dtype=np.int64),
        writer_idx=prev_image.writer_idx.copy() if prev_image is not None else None,
        compiled_slot=prev_image.compiled_slot.copy() if prev_image is not None else None,
    )
    return img, False


def program_body(program: str | bytes) -> str:
    """Return executable program text cut at the first ``F``."""
    if isinstance(program, (bytes, bytearray)):
        program = program.decode("latin-1")
    i = program.find(END)
    return program if i < 0 else program[:i]


_VERSION_TABLES: dict[str, tuple[np.ndarray, np.ndarray]] = {}
for _vname, _vsyms in VERSIONS.items():
    _at = np.zeros(256, dtype=np.int64)
    _vt = np.zeros(256, dtype=np.bool_)
    for _c in _vsyms:
        _at[ord(_c)] = bl.ARITY_V6[_c]
        _vt[ord(_c)] = True
    _VERSION_TABLES[_vname] = (_at, _vt)


def make_arity_table(arity: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    at = np.zeros(256, dtype=np.int64)
    vt = np.zeros(256, dtype=np.bool_)
    for c, k in arity.items():
        at[ord(c)] = k
        vt[ord(c)] = True
    return at, vt


def encode_programs(programs: list[str | bytes], version: str = "v4",
                    valid_tab: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Encode program texts to a padded ``[B, Lmax]`` uint8 array and length vector."""
    if valid_tab is None:
        if version not in _VERSION_TABLES:
            raise ValueError(f"unknown version {version!r}: choose from {tuple(VERSIONS)}")
        _, valid = _VERSION_TABLES[version]
    else:
        valid = valid_tab
    bodies = [program_body(p).encode("latin-1") for p in programs]
    L = max([1] + [len(b) for b in bodies])
    arr = np.zeros((len(bodies), L), dtype=np.uint8)
    lens = np.zeros(len(bodies), dtype=np.int64)
    for i, b in enumerate(bodies):
        v = np.frombuffer(b, dtype=np.uint8)
        if len(v) and not valid[v].all():
            raise ValueError(f"program {i} has bytes outside bytelisp {version}: {b!r}")
        arr[i, :len(b)] = v
        lens[i] = len(b)
    return arr, lens


@njit(cache=True, nogil=True)
def _splitmix(state):
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return state, z ^ (z >> np.uint64(31))


@njit(cache=True, nogil=True)
def _grow1(a, need):
    n = a.shape[0]
    while n < need:
        n *= 2
    b = np.empty(n, dtype=a.dtype)
    b[:a.shape[0]] = a
    return b


@njit(cache=True, nogil=True)
def _grow2(a, need):
    n = a.shape[0]
    while n < need:
        n *= 2
    b = np.empty((n, a.shape[1]), dtype=a.dtype)
    b[:a.shape[0]] = a
    return b


@njit(cache=True, nogil=True)
def _arg(car, cdr, args, i):
    for _ in range(i):
        args = cdr[args - 256] if args >= 256 else -1
    return car[args - 256] if args >= 256 else -1


@njit(cache=True, nogil=True)
def _run_one(body, blen, arity, T, max_steps, max_pairs, seed, out_row):
    # Parse (Polish notation, right to left; missing trailing arguments become `_`)
    pend = 0
    for j in range(blen):
        if pend == 0:
            pend = 1
        pend += arity[body[j]] - 1
    ntok = blen + pend
    toks = np.empty(ntok, dtype=np.int64)
    for j in range(blen):
        toks[j] = body[j]
    for j in range(blen, ntok):
        toks[j] = 95                                    # `_`
    cap = 4 * ntok + 64
    car = np.empty(cap, dtype=np.int64)
    cdr = np.empty(cap, dtype=np.int64)
    npair = 0
    vst = np.empty(ntok + 1, dtype=np.int64)
    vsp = 0
    for j in range(ntok - 1, -1, -1):
        c = toks[j]
        k = arity[c]
        if k == 0:
            vst[vsp] = c
            vsp += 1
        else:
            tail = -1
            for m in range(k):
                car[npair] = vst[vsp - k + m]
                cdr[npair] = tail
                tail = 256 + npair
                npair += 1
            vsp -= k
            car[npair] = c
            cdr[npair] = tail
            vst[vsp] = 256 + npair
            npair += 1
            vsp += 1
    nst = vsp
    stmts = np.empty(nst, dtype=np.int64)
    for j in range(nst):
        stmts[j] = vst[nst - 1 - j]
    npair_static = npair

    # Explicit-stack execution
    frames = np.empty((64, 7), dtype=np.int64)          # op, stage, args, a, p/rem, u_head, u_tail
    sp = 0
    est = np.empty(64, dtype=np.int64)
    esp = 0
    rng = np.uint64(seed)
    hist = np.full(256, -1, dtype=np.int64)             # ring buffer: hist[hhead]=x, +1=y, +2=z, +idx=H(idx)
    hhead = 0
    tbl = np.full(16, -1, dtype=np.int64)               # 16-slot motif / rule table (v4: W, R)
    used = 0
    nout = 0
    depth = 0
    maxdepth = 0
    stop = 0
    i = 0
    start = -1
    last = -1
    at_phase = 0                                        # 0 normal, 1 @-init, 2 @-loop
    at_trans = -1
    at_state = -1
    t = -1
    a = -1
    r = -1
    mode = 0                                            # 0 stmt loop, 1 call, 2 return, 3 emit, 4 @-tick
    while True:
        if mode == 3:
            if esp == 0:
                mode = 4 if at_phase == 2 else 0
                continue
        if mode != 2:                                   # tick
            if nout >= T:
                stop = 1
                break
            if used >= max_steps:
                stop = 2
                break
            used += 1
        if mode == 0:
            if i >= nst:
                if start < 0 or start >= nst or last == -1:
                    stop = 0
                    break
                i = start
                continue
            t = stmts[i]
            i += 1
            if t == 58:                                 # `:`
                if start < 0:
                    start = i
                continue
            if t >= 256 and car[t - 256] == 64 and arity[64] > 0:   # top-level `@`
                at_args = cdr[t - 256]
                at_trans = _arg(car, cdr, at_args, 1)
                at_phase = 1
                a = -1
                sp = 0
                t = _arg(car, cdr, at_args, 0)
                mode = 1
                continue
            a = -1
            sp = 0
            mode = 1
        elif mode == 4:                                 # `@` transition step (already ticked above)
            t = at_trans
            a = at_state
            sp = 0
            mode = 1
        elif mode == 1:
            if t < 256:
                if t == 48:
                    r = 0
                elif t == 44:
                    rng, z = _splitmix(rng)
                    r = np.int64(z >> np.uint64(56))
                elif t == 120:
                    r = hist[hhead]
                elif t == 121:
                    r = hist[(hhead + 1) & 255]
                elif t == 122:
                    r = hist[(hhead + 2) & 255]
                elif t == 36:
                    r = a
                else:
                    r = -1
                mode = 2
            else:
                head = car[t - 256]
                args = cdr[t - 256]
                k = arity[head] if 0 <= head < 256 else 0
                if k == 0 or head == 64:                # 0-arity or nested `@` -> NIL
                    r = -1
                    mode = 2
                elif head == 39:                        # `'`
                    r = _arg(car, cdr, args, 0)
                    mode = 2
                elif head == 67:                        # `C`: lazy stochastic 50/50 branch
                    rng, z = _splitmix(rng)
                    t = _arg(car, cdr, args, 0 if (np.int64(z >> np.uint64(56)) & 1) == 0 else 1)
                else:
                    if sp == frames.shape[0]:
                        frames = _grow2(frames, sp + 1)
                    frames[sp, 0] = head
                    frames[sp, 1] = 0
                    frames[sp, 2] = args
                    frames[sp, 3] = a
                    frames[sp, 4] = -1
                    frames[sp, 5] = -1
                    frames[sp, 6] = -1
                    sp += 1
                    t = _arg(car, cdr, args, 0)
        elif mode == 2:
            if sp == 0:                                 # statement return (or `@` init/step)
                if at_phase == 1:
                    at_state = r
                    at_phase = 2
                    mode = 4
                    continue
                if at_phase == 2:
                    if r >= 256:
                        at_state = car[r - 256]
                        out_v = cdr[r - 256]
                        if out_v != -1:
                            last = out_v
                            hhead = (hhead - 1) & 255
                            hist[hhead] = out_v
                            est[0] = out_v
                            esp = 1
                            mode = 3
                        else:
                            mode = 4
                    else:
                        at_phase = 0
                        last = -1
                        mode = 0
                    continue
                last = r
                if r != -1:
                    hhead = (hhead - 1) & 255
                    hist[hhead] = r
                    est[0] = r
                    esp = 1
                    mode = 3
                else:
                    mode = 0
                continue
            f = sp - 1
            op = frames[f, 0]
            if op == 256:                               # back from `!`
                sp -= 1
                depth -= 1
            elif op == 63:                              # `?`
                sp -= 1
                a = frames[f, 3]
                t = _arg(car, cdr, frames[f, 2], 1 if r != -1 else 2)
                mode = 1
            elif op == 85:                              # `U`: unfold repeated evaluations
                if frames[f, 1] == 0:
                    cnt = r if 0 <= r < 256 else 0
                    if cnt == 0:
                        sp -= 1
                        r = -1
                    else:
                        frames[f, 1] = 1
                        frames[f, 4] = cnt
                        frames[f, 5] = -1
                        frames[f, 6] = -1
                        a = frames[f, 3]
                        t = _arg(car, cdr, frames[f, 2], 1)
                        mode = 1
                else:
                    if npair - npair_static >= max_pairs:
                        stop = 3
                        break
                    if npair == car.shape[0]:
                        car = _grow1(car, npair + 1)
                        cdr = _grow1(cdr, npair + 1)
                    car[npair] = r
                    cdr[npair] = -1
                    cell = 256 + npair
                    npair += 1
                    if frames[f, 5] == -1:
                        frames[f, 5] = cell
                        frames[f, 6] = cell
                    else:
                        cdr[frames[f, 6] - 256] = cell
                        frames[f, 6] = cell
                    rem = frames[f, 4] - 1
                    if rem > 0:
                        frames[f, 4] = rem
                        a = frames[f, 3]
                        t = _arg(car, cdr, frames[f, 2], 1)
                        mode = 1
                    else:
                        r = frames[f, 5]
                        sp -= 1
            elif op == 94 or op == 118:                 # `^` `v`
                sp -= 1
                n = r if 0 <= r < 256 else 0
                r = (n + 1) % 256 if op == 94 else (n + 255) % 256
            elif op == 65 or op == 68:                  # `A` `D`
                sp -= 1
                if r >= 256:
                    r = car[r - 256] if op == 65 else cdr[r - 256]
                else:
                    r = -1
            elif op == 72:                              # `H` indexed history 0..255
                sp -= 1
                idx = r if 0 <= r < 256 else 0
                r = hist[(hhead + idx) & 255]
            elif op == 82:                              # `R` table read 0..15
                sp -= 1
                idx = (r & 15) if 0 <= r < 256 else 0
                r = tbl[idx]
            elif frames[f, 1] == 0:                     # binary: evaluate second operand
                frames[f, 4] = r
                frames[f, 1] = 1
                a = frames[f, 3]
                t = _arg(car, cdr, frames[f, 2], 1)
                mode = 1
            else:
                p = frames[f, 4]
                q = r
                sp -= 1
                if op == 46:                            # `.`
                    if npair - npair_static >= max_pairs:
                        stop = 3
                        break
                    if npair == car.shape[0]:
                        car = _grow1(car, npair + 1)
                        cdr = _grow1(cdr, npair + 1)
                    car[npair] = p
                    cdr[npair] = q
                    r = 256 + npair
                    npair += 1
                elif op == 33:                          # `!`
                    depth += 1
                    if depth > maxdepth:
                        maxdepth = depth
                    if sp == frames.shape[0]:
                        frames = _grow2(frames, sp + 1)
                    frames[sp, 0] = 256
                    sp += 1
                    t = p
                    a = q
                    mode = 1
                elif op == 61:                          # `=`
                    r = 1 if (p < 256 and q < 256 and p == q) else -1
                elif op == 87:                          # `W`: table write 0..15, return val
                    idx = (p & 15) if 0 <= p < 256 else 0
                    tbl[idx] = q
                    r = q
                elif op == 66:                          # `B`: copy slice from emitted bytes out_row[:nout]
                    cnt = q if 0 <= q < 256 else 0
                    if nout == 0 or cnt == 0:
                        r = -1
                    else:
                        off = p if 0 <= p < 256 else 0
                        b_start = nout - off - 1
                        if b_start < 0:
                            b_start = 0
                        b_end = b_start + cnt
                        if b_end > nout:
                            b_end = nout
                        acc = -1
                        for j in range(b_end - 1, b_start - 1, -1):
                            if nout >= T:
                                stop = 1
                                break
                            if used >= max_steps:
                                stop = 2
                                break
                            used += 1
                            if npair - npair_static >= max_pairs:
                                stop = 3
                                break
                            if npair == car.shape[0]:
                                car = _grow1(car, npair + 1)
                                cdr = _grow1(cdr, npair + 1)
                            car[npair] = np.int64(out_row[j])
                            cdr[npair] = acc
                            acc = 256 + npair
                            npair += 1
                        if stop != 0:
                            break
                        r = acc
                elif op == 78:                          # `N`: repeat value
                    cnt = p if 0 <= p < 256 else 0
                    acc = -1
                    for _ in range(cnt):
                        if nout >= T:
                            stop = 1
                            break
                        if used >= max_steps:
                            stop = 2
                            break
                        used += 1
                        if npair - npair_static >= max_pairs:
                            stop = 3
                            break
                        if npair == car.shape[0]:
                            car = _grow1(car, npair + 1)
                            cdr = _grow1(cdr, npair + 1)
                        car[npair] = q
                        cdr[npair] = acc
                        acc = 256 + npair
                        npair += 1
                    if stop != 0:
                        break
                    r = acc
                else:                                   # byte binary ops: `+` `-` `<` `*` `X` `%` `>`
                    m = p if 0 <= p < 256 else 0
                    n = q if 0 <= q < 256 else 0
                    if op == 43:                        # `+`
                        r = (m + n) % 256
                    elif op == 45:                      # `-`
                        r = (m - n + 256) % 256
                    elif op == 60:                      # `<`
                        r = 1 if m < n else -1
                    elif op == 42:                      # `*`
                        r = (m * n) % 256
                    elif op == 88:                      # `X`
                        r = (m ^ n) & 255
                    elif op == 37:                      # `%`
                        r = (m % n) if n != 0 else 0
                    else:                               # `>`
                        r = (m >> n) if n < 8 else 0
        else:                                           # emit: one node per step
            esp -= 1
            x = est[esp]
            if 0 <= x < 256:
                out_row[nout] = x
                nout += 1
            elif x >= 256:
                if esp + 2 > est.shape[0]:
                    est = _grow1(est, esp + 2)
                est[esp] = cdr[x - 256]
                est[esp + 1] = car[x - 256]
                esp += 2
    return nout, used, maxdepth, stop, npair - npair_static


class _IO(NamedTuple):
    buffer: np.ndarray
    size: int  # -1 for the original RNG stream
    trace: np.ndarray
    counts: np.ndarray  # reads, RNG changed, eval calls, J frames, branch tests, C draws
    positions: np.ndarray
    inherited: np.ndarray
    local_reads: np.ndarray
    suppressed: np.ndarray
    suppress_writes: bool
    indexed: bool
    emit_last: bool
    private: bool


@njit(cache=True, nogil=True)
def _run_one_v41(body, blen, arity, T, max_steps, max_pairs, seed, out_row,
                 init_tbl, init_car, init_cdr,
                 read_mask, write_mask, call_mask, self_rec_mask, ast_emit_mask, compiled_slot_mask, io=None):
    """v4.1 through v6.1. Numba specializes away the optional I/O path for ordinary runs."""
    reads = 0
    visible = True
    tsize = init_tbl.shape[0]
    tmask = tsize - 1
    n_init = init_car.shape[0]

    pend = 0
    for j in range(blen):
        if pend == 0:
            pend = 1
        pend += arity[body[j]] - 1
    ntok = blen + pend
    toks = np.empty(ntok, dtype=np.int64)
    for j in range(blen):
        toks[j] = body[j]
    for j in range(blen, ntok):
        toks[j] = 95
    cap = n_init + 4 * ntok + 64
    car = np.empty(cap, dtype=np.int64)
    cdr = np.empty(cap, dtype=np.int64)
    for j in range(n_init):
        car[j] = init_car[j]
        cdr[j] = init_cdr[j]
    npair = n_init
    vst = np.empty(ntok + 1, dtype=np.int64)
    vsp = 0
    for j in range(ntok - 1, -1, -1):
        c = toks[j]
        k = arity[c]
        if k == 0:
            vst[vsp] = c
            vsp += 1
        else:
            tail = -1
            for m in range(k):
                car[npair] = vst[vsp - k + m]
                cdr[npair] = tail
                tail = 256 + npair
                npair += 1
            vsp -= k
            car[npair] = c
            cdr[npair] = tail
            vst[vsp] = 256 + npair
            npair += 1
            vsp += 1
    nst = vsp
    stmts = np.empty(nst, dtype=np.int64)
    for j in range(nst):
        stmts[j] = vst[nst - 1 - j]
    npair_static = npair

    frames = np.empty((64, 9), dtype=np.int64)
    sp = 0
    est = np.empty(64, dtype=np.int64)
    esp = 0
    slot_refcnt = np.zeros(tsize, dtype=np.int64)
    active_slots = np.empty(tsize, dtype=np.int64)
    active_pos = np.full(tsize, -1, dtype=np.int64)
    n_active = 0
    rng = np.uint64(seed)
    hist = np.full(256, -1, dtype=np.int64)
    hhead = 0
    tbl = np.empty(tsize, dtype=np.int64)
    for j in range(tsize):
        tbl[j] = init_tbl[j]
    used = 0
    nout = 0
    depth = 0
    maxdepth = 0
    stop = 0
    i = 0
    start = -1
    last = -1
    at_phase = 0
    at_trans = -1
    at_state = -1
    t = -1
    a = -1
    r = -1
    last_read_slot = -1
    last_bang_src = -1
    ast_emit_count = 0
    max_slot_call_depth = 0
    mode = 0
    while True:
        if mode == 3:
            if esp == 0:
                mode = 4 if at_phase == 2 else 0
                continue
        if mode != 2:
            if nout >= T:
                stop = 1
                break
            if used >= max_steps:
                stop = 2
                break
            used += 1
        if mode == 0:
            if i >= nst:
                if start < 0 or start >= nst or last == -1:
                    stop = 0
                    break
                i = start
                continue
            t = stmts[i]
            i += 1
            if io is not None:
                visible = not io.private and (not io.emit_last or i == nst)
            if t == 58:
                if start < 0:
                    start = i
                continue
            if t >= 256 and car[t - 256] == 64 and arity[64] > 0:
                at_args = cdr[t - 256]
                at_trans = _arg(car, cdr, at_args, 1)
                at_phase = 1
                a = -1
                sp = 0
                t = _arg(car, cdr, at_args, 0)
                mode = 1
                continue
            a = -1
            sp = 0
            mode = 1
        elif mode == 4:
            t = at_trans
            a = at_state
            sp = 0
            mode = 1
        elif mode == 1:
            last_read_slot = -1
            last_bang_src = -1
            if t < 256:
                if t == 48:
                    r = 0
                elif t == 44:
                    if io is not None and io.size >= 0:
                        r = np.int64(io.buffer[reads]) if reads < io.size else -1
                    else:
                        rng, z = _splitmix(rng)
                        r = np.int64(z >> np.uint64(56))
                    if io is not None and r >= 0:
                        if io.size >= 0:
                            io.positions[reads] = True
                        if reads < len(io.trace):
                            io.trace[reads] = r
                        reads += 1
                elif t == 120:
                    r = hist[hhead]
                elif t == 121:
                    r = hist[(hhead + 1) & 255]
                elif t == 122:
                    r = hist[(hhead + 2) & 255]
                elif t == 36:
                    r = a
                else:
                    r = -1
                mode = 2
            else:
                head = car[t - 256]
                args = cdr[t - 256]
                k = arity[head] if 0 <= head < 256 else 0
                if k == 0 or head == 64:
                    r = -1
                    mode = 2
                elif head == 39:
                    r = _arg(car, cdr, args, 0)
                    mode = 2
                elif head == 67:
                    if io is not None:
                        io.counts[5] += 1
                    rng, z = _splitmix(rng)
                    t = _arg(car, cdr, args, 0 if (np.int64(z >> np.uint64(56)) & 1) == 0 else 1)
                else:
                    if sp == frames.shape[0]:
                        frames = _grow2(frames, sp + 1)
                    if io is not None and head == 63:
                        io.counts[4] += 1
                    frames[sp, 0] = head
                    frames[sp, 1] = 0
                    frames[sp, 2] = args
                    frames[sp, 3] = a
                    frames[sp, 4] = -1
                    frames[sp, 5] = -1
                    frames[sp, 6] = -1
                    frames[sp, 7] = -1
                    frames[sp, 8] = -1
                    sp += 1
                    t = _arg(car, cdr, args, 0)
        elif mode == 2:
            if sp == 0:
                if at_phase == 1:
                    at_state = r
                    at_phase = 2
                    mode = 4
                    continue
                if at_phase == 2:
                    if r >= 256:
                        at_state = car[r - 256]
                        out_v = cdr[r - 256]
                        if out_v != -1:
                            last = out_v
                            hhead = (hhead - 1) & 255
                            hist[hhead] = out_v
                            if not visible:
                                mode = 4
                                continue
                            est[0] = out_v
                            esp = 1
                            mode = 3
                        else:
                            mode = 4
                    else:
                        at_phase = 0
                        last = -1
                        mode = 0
                    continue
                last = r
                if r != -1:
                    hhead = (hhead - 1) & 255
                    hist[hhead] = r
                    if not visible:
                        mode = 0
                        continue
                    est[0] = r
                    esp = 1
                    mode = 3
                else:
                    mode = 0
                continue
            f = sp - 1
            op = frames[f, 0]
            if op == 256:
                cslot = frames[f, 8]
                sp -= 1
                depth -= 1
                if cslot >= 0:
                    slot_refcnt[cslot] -= 1
                    if slot_refcnt[cslot] == 0:
                        pos = active_pos[cslot]
                        n_active -= 1
                        last_s = active_slots[n_active]
                        active_slots[pos] = last_s
                        active_pos[last_s] = pos
                        active_pos[cslot] = -1
                last_read_slot = -1
                last_bang_src = cslot
            elif op == 63:
                sp -= 1
                a = frames[f, 3]
                t = _arg(car, cdr, frames[f, 2], 1 if r != -1 else 2)
                mode = 1
            elif op == 74:  # J. Frame columns 4 and 5 hold count and next index.
                if frames[f, 1] == 0:
                    frames[f, 4] = r if 0 <= r < 256 else 0
                    frames[f, 5] = 0
                    frames[f, 1] = 1
                    t = _arg(car, cdr, frames[f, 2], 1)
                    a = frames[f, 3]
                    mode = 1
                elif frames[f, 5] == frames[f, 4]:
                    sp -= 1
                    last_read_slot = -1
                    last_bang_src = -1
                else:
                    # r is the initial value or the preceding body result.
                    if used >= max_steps:
                        stop = 2
                        break
                    used += 1
                    if npair - npair_static >= max_pairs:
                        stop = 3
                        break
                    if npair == car.shape[0]:
                        car = _grow1(car, npair + 1)
                        cdr = _grow1(cdr, npair + 1)
                    car[npair] = frames[f, 5]
                    cdr[npair] = r
                    a = 256 + npair
                    npair += 1
                    frames[f, 5] += 1
                    if io is not None:
                        io.counts[3] += 1
                    t = _arg(car, cdr, frames[f, 2], 2)
                    mode = 1
            elif op == 85:
                if frames[f, 1] == 0:
                    cnt = r if 0 <= r < 256 else 0
                    if cnt == 0:
                        sp -= 1
                        r = -1
                        last_read_slot = -1
                        last_bang_src = -1
                    else:
                        frames[f, 1] = 1
                        frames[f, 4] = cnt
                        frames[f, 5] = -1
                        frames[f, 6] = -1
                        if io is not None and io.indexed:
                            frames[f, 3] = 0
                        a = frames[f, 3]
                        t = _arg(car, cdr, frames[f, 2], 1)
                        mode = 1
                else:
                    if npair - npair_static >= max_pairs:
                        stop = 3
                        break
                    if npair == car.shape[0]:
                        car = _grow1(car, npair + 1)
                        cdr = _grow1(cdr, npair + 1)
                    car[npair] = r
                    cdr[npair] = -1
                    cell = 256 + npair
                    npair += 1
                    if frames[f, 5] == -1:
                        frames[f, 5] = cell
                        frames[f, 6] = cell
                    else:
                        cdr[frames[f, 6] - 256] = cell
                        frames[f, 6] = cell
                    rem = frames[f, 4] - 1
                    if rem > 0:
                        frames[f, 4] = rem
                        if io is not None and io.indexed:
                            frames[f, 3] += 1
                        a = frames[f, 3]
                        t = _arg(car, cdr, frames[f, 2], 1)
                        mode = 1
                    else:
                        r = frames[f, 5]
                        sp -= 1
                        last_read_slot = -1
                        last_bang_src = -1
            elif op == 94 or op == 118:
                sp -= 1
                n = r if 0 <= r < 256 else 0
                r = (n + 1) % 256 if op == 94 else (n + 255) % 256
                last_read_slot = -1
                last_bang_src = -1
            elif op == 65 or op == 68:
                sp -= 1
                if r >= 256:
                    r = car[r - 256] if op == 65 else cdr[r - 256]
                else:
                    r = -1
                last_read_slot = -1
                last_bang_src = -1
            elif op == 72:
                sp -= 1
                idx = r if 0 <= r < 256 else 0
                r = hist[(hhead + idx) & 255]
                last_read_slot = -1
                last_bang_src = -1
            elif op == 82:
                sp -= 1
                idx = (r & tmask) if 0 <= r < 256 else 0
                if io is not None:
                    if write_mask[idx]:
                        io.local_reads[idx] = True
                    else:
                        io.inherited[idx] = True
                read_mask[idx] = True
                r = tbl[idx]
                last_read_slot = idx
                last_bang_src = -1
            elif frames[f, 1] == 0:
                frames[f, 4] = r
                frames[f, 7] = last_read_slot
                frames[f, 1] = 1
                a = frames[f, 3]
                t = _arg(car, cdr, frames[f, 2], 1)
                mode = 1
            else:
                p = frames[f, 4]
                p_read_slot = frames[f, 7]
                q = r
                q_bang_src = last_bang_src
                sp -= 1
                last_read_slot = -1
                last_bang_src = -1
                if op == 46:
                    if npair - npair_static >= max_pairs:
                        stop = 3
                        break
                    if npair == car.shape[0]:
                        car = _grow1(car, npair + 1)
                        cdr = _grow1(cdr, npair + 1)
                    car[npair] = p
                    cdr[npair] = q
                    r = 256 + npair
                    npair += 1
                elif op == 33:
                    if io is not None:
                        io.counts[2] += 1
                    depth += 1
                    if depth > maxdepth:
                        maxdepth = depth
                    cslot = p_read_slot
                    if cslot >= 0:
                        call_mask[cslot] = True
                        if slot_refcnt[cslot] > 0:
                            self_rec_mask[cslot] = True
                    if p >= 256 + npair_static:
                        hd = car[p - 256]
                        if 0 <= hd < 256 and arity[hd] > 0:
                            ast_emit_count += 1
                            for k_st in range(n_active):
                                ast_emit_mask[active_slots[k_st]] = True
                    if cslot >= 0:
                        if slot_refcnt[cslot] == 0:
                            active_pos[cslot] = n_active
                            active_slots[n_active] = cslot
                            n_active += 1
                        slot_refcnt[cslot] += 1
                        if n_active > max_slot_call_depth:
                            max_slot_call_depth = n_active
                    if sp == frames.shape[0]:
                        frames = _grow2(frames, sp + 1)
                    frames[sp, 0] = 256
                    frames[sp, 8] = cslot
                    sp += 1
                    t = p
                    a = q
                    mode = 1
                elif op == 61:
                    r = 1 if (p < 256 and q < 256 and p == q) else -1
                elif op == 87:
                    idx = (p & tmask) if 0 <= p < 256 else 0
                    if io is not None and io.suppress_writes:
                        io.suppressed[idx] = True
                        r = q
                        continue
                    tbl[idx] = q
                    write_mask[idx] = True
                    if q_bang_src >= 0 and q >= 256:
                        hd = car[q - 256]
                        if 0 <= hd < 256 and arity[hd] > 0:
                            compiled_slot_mask[idx] = True
                    r = q
                elif op == 66:
                    if io is not None and io.size >= 0 and p == -1:
                        r = io.size if q == -1 else -1
                        if 0 <= q < io.size:
                            io.positions[q] = True
                            r = np.int64(io.buffer[q])
                        continue
                    cnt = q if 0 <= q < 256 else 0
                    if nout == 0 or cnt == 0:
                        r = -1
                    else:
                        off = p if 0 <= p < 256 else 0
                        b_start = nout - off - 1
                        if b_start < 0:
                            b_start = 0
                        b_end = b_start + cnt
                        if b_end > nout:
                            b_end = nout
                        acc = -1
                        for j in range(b_end - 1, b_start - 1, -1):
                            if nout >= T:
                                stop = 1
                                break
                            if used >= max_steps:
                                stop = 2
                                break
                            used += 1
                            if npair - npair_static >= max_pairs:
                                stop = 3
                                break
                            if npair == car.shape[0]:
                                car = _grow1(car, npair + 1)
                                cdr = _grow1(cdr, npair + 1)
                            car[npair] = np.int64(out_row[j])
                            cdr[npair] = acc
                            acc = 256 + npair
                            npair += 1
                        if stop != 0:
                            break
                        r = acc
                elif op == 78:
                    cnt = p if 0 <= p < 256 else 0
                    acc = -1
                    for _ in range(cnt):
                        if nout >= T:
                            stop = 1
                            break
                        if used >= max_steps:
                            stop = 2
                            break
                        used += 1
                        if npair - npair_static >= max_pairs:
                            stop = 3
                            break
                        if npair == car.shape[0]:
                            car = _grow1(car, npair + 1)
                            cdr = _grow1(cdr, npair + 1)
                        car[npair] = q
                        cdr[npair] = acc
                        acc = 256 + npair
                        npair += 1
                    if stop != 0:
                        break
                    r = acc
                else:
                    m = p if 0 <= p < 256 else 0
                    n = q if 0 <= q < 256 else 0
                    if op == 43:
                        r = (m + n) % 256
                    elif op == 45:
                        r = (m - n + 256) % 256
                    elif op == 60:
                        r = 1 if m < n else -1
                    elif op == 42:
                        r = (m * n) % 256
                    elif op == 88:
                        r = (m ^ n) & 255
                    elif op == 37:
                        r = (m % n) if n != 0 else 0
                    else:
                        r = (m >> n) if n < 8 else 0
        else:
            esp -= 1
            x = est[esp]
            if 0 <= x < 256:
                out_row[nout] = x
                nout += 1
            elif x >= 256:
                if esp + 2 > est.shape[0]:
                    est = _grow1(est, esp + 2)
                est[esp] = cdr[x - 256]
                est[esp + 1] = car[x - 256]
                esp += 2
    if io is not None:
        io.counts[0] = reads
        io.counts[1] = int(rng != seed)
    return nout, used, maxdepth, stop, npair - npair_static, ast_emit_count, max_slot_call_depth, tbl, car[:npair], cdr[:npair]


@njit(parallel=True, cache=True)
def _run_batch(bodies, lens, arity, T, max_steps, max_pairs, seeds, out, n_out, steps, depth, stop, pairs):
    for i in prange(bodies.shape[0]):
        a, b, c, d, e = _run_one(bodies[i], lens[i], arity, T, max_steps, max_pairs, seeds[i], out[i])
        n_out[i] = a
        steps[i] = b
        depth[i] = c
        stop[i] = d
        pairs[i] = e


@njit(parallel=True, cache=True)
def _run_batch_v41(bodies, lens, arity, T, max_steps, max_pairs, seeds, init_tbl, init_car, init_cdr,
                   out, n_out, steps, depth, stop, pairs, ast_emits, slot_depths):
    tsize = init_tbl.shape[0]
    for i in prange(bodies.shape[0]):
        rm = np.zeros(tsize, dtype=np.bool_)
        wm = np.zeros(tsize, dtype=np.bool_)
        cm = np.zeros(tsize, dtype=np.bool_)
        sr = np.zeros(tsize, dtype=np.bool_)
        ae = np.zeros(tsize, dtype=np.bool_)
        cs = np.zeros(tsize, dtype=np.bool_)
        a, b, c, d, e, aec, msd, _tbl, _car, _cdr = _run_one_v41(
            bodies[i], lens[i], arity, T, max_steps, max_pairs, seeds[i], out[i],
            init_tbl, init_car, init_cdr, rm, wm, cm, sr, ae, cs,
        )
        n_out[i] = a
        steps[i] = b
        depth[i] = c
        stop[i] = d
        pairs[i] = e
        ast_emits[i] = aec
        slot_depths[i] = msd


def run_batch(programs: list[str | bytes], seeds: np.ndarray | list[int], T: int = 4095,
              max_steps: int = 1 << 20, max_pairs: int = 1 << 16, version: str = "v4",
              init_image: PersistentImage | None = None,
              arity_tables: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """Execute ``programs`` in parallel with Numba. Matches ``run_reference`` 1:1."""
    if arity_tables is not None:
        arity_tab, valid_tab = arity_tables
    else:
        arity_tab, valid_tab = _VERSION_TABLES[version] if version in _VERSION_TABLES else _VERSION_TABLES["v4"]
    bodies, lens = encode_programs(programs, version=version, valid_tab=valid_tab)
    B = len(programs)
    seeds_arr = np.asarray(seeds, dtype=np.uint64)
    if seeds_arr.shape != (B,):
        raise ValueError("one seed per program")
    out = np.zeros((B, T), dtype=np.uint8)
    n_out = np.zeros(B, dtype=np.int64)
    steps = np.zeros(B, dtype=np.int64)
    depth = np.zeros(B, dtype=np.int64)
    stop = np.zeros(B, dtype=np.int64)
    pairs = np.zeros(B, dtype=np.int64)
    if version in bl.WIDE_VERSIONS or init_image is not None:
        img = PersistentImage(table_size(version)) if init_image is None else init_image
        ast_emits = np.zeros(B, dtype=np.int64)
        slot_depths = np.zeros(B, dtype=np.int64)
        _run_batch_v41(bodies, lens, arity_tab, int(T), int(max_steps), int(max_pairs), seeds_arr,
                       img.slots, img.car, img.cdr, out, n_out, steps, depth, stop, pairs, ast_emits, slot_depths)
        return {"out": out, "n_out": n_out, "steps": steps, "max_depth": depth, "stop": stop,
                "pairs": pairs, "body_len": lens, "ast_emits": ast_emits, "slot_call_depth": slot_depths}
    _run_batch(bodies, lens, arity_tab, int(T), int(max_steps), int(max_pairs), seeds_arr,
               out, n_out, steps, depth, stop, pairs)
    return {"out": out, "n_out": n_out, "steps": steps, "max_depth": depth, "stop": stop,
            "pairs": pairs, "body_len": lens}


def run_reference(program: str | bytes, T: int = 4095, max_steps: int = 1 << 20,
                  max_pairs: int | None = 1 << 16, seed: int = 0, version: str = "v4",
                  init_image: PersistentImage | None = None, return_machine: bool = False,
                  arity: dict[str, int] | None = None) -> dict:
    """Run one program through ``bytelisp.Machine`` with ``SplitMix64(seed)``; matches ``run_batch`` 1:1."""
    if sys.getrecursionlimit() < 4 * max_steps + 1000:
        sys.setrecursionlimit(4 * max_steps + 1000)
    init_tbl = init_image.to_python_table() if init_image is not None else None
    m = _InstrumentedMachine(seed=seed, limit=T, steps=max_steps, max_pairs=max_pairs,
                             rng=SplitMix64(seed), version=version, init_table=init_tbl, arity=arity)
    row = m.run(program_body(program))
    res = {"out": row + [0] * (T - len(row)), "n_out": len(row), "steps": m.used, "max_depth": m.max_depth,
           "stop": m.stop, "pairs": m.pairs}
    if return_machine:
        res["machine"] = m
    return res


def _round_telemetry(tsize: int, live_slots: set[int], self_rec_slots: set[int], ast_emit_slots: set[int],
                     reuse_spans: list[int], max_call_depth: int, ast_emit_total: int,
                     compiled_reuses: set[int], image: PersistentImage,
                     capped_count: int, def_only_count: int, def_skipped_count: int) -> dict:
    n_live = len(live_slots)
    t_self_rec = (len(self_rec_slots & live_slots) / n_live) if n_live > 0 else 0.0
    t_ast_emit = (len(ast_emit_slots & live_slots) / n_live) if n_live > 0 else 0.0
    t_reuse_span = float(np.median(reuse_spans)) if reuse_spans else 0.0
    milestones = {
        "M0_persist": (n_live >= 2 and t_reuse_span >= 2.0),
        "M1_self_rec": (t_self_rec >= 0.05),
        "M2_compose": (max_call_depth >= 3),
        "M3_ast_emit": (t_ast_emit >= 0.02 or ast_emit_total > 0),
        "M4_self_compile": (len(compiled_reuses) >= 1),
    }
    return {
        "t_live_slots": n_live,
        "t_reuse_span": t_reuse_span,
        "t_call_depth": int(max_call_depth),
        "t_self_rec": float(t_self_rec),
        "t_ast_emit": float(t_ast_emit),
        "t_ast_emit_count": int(ast_emit_total),
        "t_compiled_reuse": len(compiled_reuses),
        "t_image_pairs": image.n_pairs,
        "t_image_capped": int(capped_count),
        "t_def_only": int(def_only_count),
        "t_def_skipped": int(def_skipped_count),
        "milestones": milestones,
    }


def _execute_round_2phase(programs: list[str | bytes], eval_seeds: np.ndarray, *,
                          backend: str,
                          T: int = 4095, max_steps: int = 1 << 20, max_pairs: int = 1 << 16,
                          compile_max_steps: int | None = None, compile_max_pairs: int | None = None,
                          compile_seed: int = 0, max_image_pairs: int = 16_384, max_consec_defs: int = 8,
                          version: str = "v4.1", init_image: PersistentImage | None = None) -> dict:
    if version not in bl.WIDE_VERSIONS:
        raise ValueError(f"2-phase persistent REPL requires v4.1 or later, got {version!r}")
    N = len(programs)
    seeds_arr = np.asarray(eval_seeds, dtype=np.uint64)
    if seeds_arr.ndim == 1:
        seeds_arr = seeds_arr[:, None]
    if seeds_arr.shape[0] != N:
        raise ValueError(f"eval_seeds first dim {seeds_arr.shape[0]} != len(programs) {N}")
    K = seeds_arr.shape[1]

    c_steps = (4 * max_steps) if compile_max_steps is None else int(compile_max_steps)
    c_pairs = max(4 * max_pairs, 65_536) if compile_max_pairs is None else int(compile_max_pairs)
    tsize = table_size(version)
    image = PersistentImage(tsize) if init_image is None else init_image.copy()

    arity_tab, valid_tab = _VERSION_TABLES[version]
    bodies, lens = encode_programs(programs, version=version, valid_tab=valid_tab)

    out = np.zeros((N, K, T), dtype=np.uint8)
    n_out = np.zeros((N, K), dtype=np.int64)
    steps = np.zeros((N, K), dtype=np.int64)
    depth = np.zeros((N, K), dtype=np.int64)
    stop = np.zeros((N, K), dtype=np.int64)
    pairs = np.zeros((N, K), dtype=np.int64)
    compile_n_out = np.zeros(N, dtype=np.int64)
    compile_steps = np.zeros(N, dtype=np.int64)
    compile_stop = np.zeros(N, dtype=np.int64)
    compile_committed = np.zeros(N, dtype=np.bool_)

    live_slots: set[int] = set()
    self_rec_slots: set[int] = set()
    ast_emit_slots: set[int] = set()
    reuse_spans: list[int] = []
    compiled_reuses: set[int] = set()
    max_call_depth = 0
    ast_emit_total = 0
    capped_count = 0
    def_only_count = 0
    def_skipped_count = 0
    consec_defs = 0

    for j in range(N):
        if backend == "reference":
            ref = run_reference(programs[j], T=T, max_steps=c_steps, max_pairs=c_pairs,
                                seed=int(compile_seed), version=version, init_image=image, return_machine=True)
            m = ref["machine"]
            c_nout, c_used, c_stop = int(ref["n_out"]), int(ref["steps"]), int(ref["stop"])
            rm, wm, cm = m.read_mask, m.write_mask, m.call_mask
            sr, ae, cs = m.self_rec_mask, m.ast_emit_mask, m.compiled_slot_mask
            aec, msd = int(m.ast_emit_count), int(m.max_slot_call_depth)
        else:
            c_row = np.zeros(T, dtype=np.uint8)
            rm = np.zeros(tsize, dtype=np.bool_)
            wm = np.zeros(tsize, dtype=np.bool_)
            cm = np.zeros(tsize, dtype=np.bool_)
            sr = np.zeros(tsize, dtype=np.bool_)
            ae = np.zeros(tsize, dtype=np.bool_)
            cs = np.zeros(tsize, dtype=np.bool_)
            c_nout, c_used, _cmd, c_stop, _cp, aec, msd, tbl_out, car_out, cdr_out = _run_one_v41(
                bodies[j], lens[j], arity_tab, int(T), int(c_steps), int(c_pairs),
                np.uint64(compile_seed), c_row, image.slots, image.car, image.cdr,
                rm, wm, cm, sr, ae, cs,
            )
            c_nout, c_used, c_stop, aec, msd = int(c_nout), int(c_used), int(c_stop), int(aec), int(msd)

        compile_n_out[j] = c_nout
        compile_steps[j] = c_used
        compile_stop[j] = c_stop
        ast_emit_total += aec
        if msd > max_call_depth:
            max_call_depth = msd

        for s in range(tsize):
            if rm[s] and int(image.writer_idx[s]) >= 0 and int(image.writer_idx[s]) < j:
                live_slots.add(s)
                reuse_spans.append(j - int(image.writer_idx[s]))
            if sr[s]:
                self_rec_slots.add(s)
            if ae[s]:
                ast_emit_slots.add(s)
            if cm[s] and bool(image.compiled_slot[s]) and int(image.writer_idx[s]) >= 0 and int(image.writer_idx[s]) < j and c_nout > 0:
                compiled_reuses.add(s)

        is_def_only = (c_nout == 0)
        if is_def_only:
            def_only_count += 1
            consec_defs += 1
        else:
            consec_defs = 0

        can_commit = bool(wm.any()) and ((not is_def_only) or (consec_defs <= max_consec_defs))
        if is_def_only and consec_defs > max_consec_defs and bool(wm.any()):
            def_skipped_count += 1

        if can_commit:
            if backend == "reference":
                cand_img, capped = compact_image_from_python(m.t, max_image_pairs=max_image_pairs, prev_image=image)
            else:
                cand_img, capped = compact_image_from_arena(tbl_out, car_out, cdr_out,
                                                            max_image_pairs=max_image_pairs, prev_image=image)
            if capped:
                capped_count += 1
            else:
                for s in range(tsize):
                    if wm[s]:
                        cand_img.writer_idx[s] = j
                        cand_img.compiled_slot[s] = bool(cs[s])
                image = cand_img
                compile_committed[j] = True

        if backend == "reference":
            for k_i in range(K):
                r2 = run_reference(programs[j], T=T, max_steps=max_steps, max_pairs=max_pairs,
                                   seed=int(seeds_arr[j, k_i]), version=version, init_image=image)
                out[j, k_i] = np.asarray(r2["out"], dtype=np.uint8)
                n_out[j, k_i] = r2["n_out"]
                steps[j, k_i] = r2["steps"]
                depth[j, k_i] = r2["max_depth"]
                stop[j, k_i] = r2["stop"]
                pairs[j, k_i] = r2["pairs"]
        else:
            if K == 1:
                e_rm = np.zeros(tsize, dtype=np.bool_)
                e_wm = np.zeros(tsize, dtype=np.bool_)
                e_cm = np.zeros(tsize, dtype=np.bool_)
                e_sr = np.zeros(tsize, dtype=np.bool_)
                e_ae = np.zeros(tsize, dtype=np.bool_)
                e_cs = np.zeros(tsize, dtype=np.bool_)
                a_, b_, c_, d_, e_, _aec, _msd, _t, _ca, _cd = _run_one_v41(
                    bodies[j], lens[j], arity_tab, int(T), int(max_steps), int(max_pairs),
                    seeds_arr[j, 0], out[j, 0], image.slots, image.car, image.cdr,
                    e_rm, e_wm, e_cm, e_sr, e_ae, e_cs,
                )
                n_out[j, 0] = a_
                steps[j, 0] = b_
                depth[j, 0] = c_
                stop[j, 0] = d_
                pairs[j, 0] = e_
            else:
                b_bodies = np.repeat(bodies[j : j + 1], K, axis=0)
                b_lens = np.repeat(lens[j : j + 1], K, axis=0)
                b_ae = np.zeros(K, dtype=np.int64)
                b_sd = np.zeros(K, dtype=np.int64)
                _run_batch_v41(b_bodies, b_lens, arity_tab, int(T), int(max_steps), int(max_pairs),
                               seeds_arr[j], image.slots, image.car, image.cdr,
                               out[j], n_out[j], steps[j], depth[j], stop[j], pairs[j], b_ae, b_sd)

    telem = _round_telemetry(
        tsize, live_slots, self_rec_slots, ast_emit_slots, reuse_spans, max_call_depth,
        ast_emit_total, compiled_reuses, image, capped_count, def_only_count, def_skipped_count,
    )
    return {
        "out": out, "n_out": n_out, "steps": steps, "max_depth": depth, "stop": stop, "pairs": pairs,
        "body_len": lens, "compile_n_out": compile_n_out, "compile_steps": compile_steps,
        "compile_stop": compile_stop, "compile_committed": compile_committed,
        "image": image, "telemetry": telem,
    }


def run_round_reference(programs: list[str | bytes], eval_seeds: np.ndarray, T: int = 4095,
                        max_steps: int = 1 << 20, max_pairs: int = 1 << 16,
                        compile_max_steps: int | None = None, compile_max_pairs: int | None = None,
                        compile_seed: int = 0, max_image_pairs: int = 16_384, max_consec_defs: int = 8,
                        version: str = "v4.1", init_image: PersistentImage | None = None) -> dict:
    return _execute_round_2phase(
        programs, eval_seeds, backend="reference", T=T, max_steps=max_steps, max_pairs=max_pairs,
        compile_max_steps=compile_max_steps, compile_max_pairs=compile_max_pairs,
        compile_seed=compile_seed, max_image_pairs=max_image_pairs, max_consec_defs=max_consec_defs,
        version=version, init_image=init_image,
    )


def run_round_batch(programs: list[str | bytes], eval_seeds: np.ndarray, T: int = 4095,
                    max_steps: int = 1 << 20, max_pairs: int = 1 << 16,
                    compile_max_steps: int | None = None, compile_max_pairs: int | None = None,
                    compile_seed: int = 0, max_image_pairs: int = 16_384, max_consec_defs: int = 8,
                    version: str = "v4.1", init_image: PersistentImage | None = None) -> dict:
    return _execute_round_2phase(
        programs, eval_seeds, backend="numba", T=T, max_steps=max_steps, max_pairs=max_pairs,
        compile_max_steps=compile_max_steps, compile_max_pairs=compile_max_pairs,
        compile_seed=compile_seed, max_image_pairs=max_image_pairs, max_consec_defs=max_consec_defs,
        version=version, init_image=init_image,
    )


class MilestoneTracker:
    """Trailing-window emergence milestone tracker (no single-step spike triggers)."""

    def __init__(self, window: int = 5, min_hits: int = 3):
        self.window = int(window)
        self.min_hits = int(min_hits)
        self.history: list[dict] = []
        self.fired: dict[str, int] = {}

    def update(self, round_idx: int, telemetry: dict) -> list[str]:
        self.history.append(dict(telemetry))
        if len(self.history) < self.window:
            return []
        tail = self.history[-self.window:]
        m_live = float(np.mean([h["t_live_slots"] for h in tail]))
        m_span = float(np.mean([h["t_reuse_span"] for h in tail]))
        m_rec = float(np.mean([h["t_self_rec"] for h in tail]))
        m_depth = float(np.mean([h["t_call_depth"] for h in tail]))
        m_ast = float(np.mean([h["t_ast_emit"] for h in tail]))
        m_comp = float(np.mean([h["t_compiled_reuse"] for h in tail]))
        hits_m0 = sum(1 for h in tail if h["t_live_slots"] >= 2 and h["t_reuse_span"] >= 2.0)
        hits_m1 = sum(1 for h in tail if h["t_self_rec"] >= 0.05)
        hits_m2 = sum(1 for h in tail if h["t_call_depth"] >= 3)
        hits_m3 = sum(1 for h in tail if h["t_ast_emit"] >= 0.02 or h.get("t_ast_emit_count", 0) > 0)
        hits_m4 = sum(1 for h in tail if h["t_compiled_reuse"] >= 1)
        checks = {
            "M0_persist": (m_live >= 2.0 and m_span >= 2.0 and hits_m0 >= self.min_hits),
            "M1_self_rec": (m_rec >= 0.05 and hits_m1 >= self.min_hits),
            "M2_compose": (m_depth >= 3.0 and hits_m2 >= self.min_hits),
            "M3_ast_emit": (m_ast >= 0.02 and hits_m3 >= self.min_hits),
            "M4_self_compile": (m_comp >= 1.0 and hits_m4 >= self.min_hits),
        }
        newly: list[str] = []
        for k, ok in checks.items():
            if ok and k not in self.fired:
                self.fired[k] = int(round_idx)
                newly.append(k)
        return newly


@njit(cache=True, nogil=True)
def _execute(program, seed, budget, table, data, size, private, opt, output, trace):
    body, length, arity = program
    slots, car, cdr = table
    # Position and provenance masks are write-only and discarded for v5 rows.
    scratch = np.zeros(256, dtype=np.bool_)
    io = _IO(data, size, trace, np.zeros(6, dtype=np.int64), scratch, scratch, scratch, scratch,
             False, opt.indexed, opt.emit_last, private)
    n, used, d, stop, built, _, _, tbl, left, right = _run_one_v41(
        body, length, arity, opt.cap, budget, opt.pairs, seed, output, slots, car, cdr,
        scratch, scratch, scratch, scratch, scratch, scratch, io)
    return n, used, d, stop, built, io.counts[0], io.counts[1] != 0, (tbl, left, right)


def _profiled(program, seed, data, size, cap, steps, pairs, indexed, emit_last, version, private, img,
              suppress_writes=False):
    bodies, lens = encode_programs([program], version)
    out = np.empty(cap, dtype=np.uint8)
    trace = np.empty(steps if size < 0 else size, dtype=np.uint8)
    io = _IO(data, size, trace, np.zeros(6, dtype=np.int64), np.zeros(256, dtype=np.bool_),
             np.zeros(256, dtype=np.bool_), np.zeros(256, dtype=np.bool_), np.zeros(256, dtype=np.bool_),
             suppress_writes, indexed, emit_last, private)
    read, write, scratch = np.zeros((3, 256), dtype=np.bool_)
    n, used, d, stop, built, _, _, tbl, left, right = _run_one_v41(
        bodies[0], lens[0], _VERSION_TABLES[version][0], cap, steps, pairs,
        np.uint64(int(seed) & ((1 << 64) - 1)), out, img.slots, img.car, img.cdr,
        read, write, scratch, scratch, scratch, scratch, io)
    result = bl._result(out[:n], trace[:io.counts[0]], used, d, stop, built)
    result.update(eval_calls=int(io.counts[2]), fold_iterations=int(io.counts[3]),
                  branches=int(io.counts[4]), coins=int(io.counts[5]),
                  read_slots=np.flatnonzero(read).tolist(), write_slots=np.flatnonzero(write).tolist(),
                  positions=np.flatnonzero(io.positions).tolist(),
                  inherited_reads=np.flatnonzero(io.inherited).tolist())
    if version == "v6.1":
        result.update(local_reads=np.flatnonzero(io.local_reads).tolist(),
                      suppressed_slots=np.flatnonzero(io.suppressed).tolist())
    return result, (tbl, left, right)


def run_traced(program, seed=0, *, T=4095, max_steps=1 << 20, max_pairs=1 << 16,
               buffer=None, indexed=False, emit_last=False, version="v5"):
    """Compiled equivalent of bytelisp.run_traced."""
    bl._check_modes(version, buffer, indexed, emit_last)
    bl._check_limits(T, max_steps, max_pairs)
    opt = bl._Options(T, max_steps, max_steps, max_pairs, True, True, 1, indexed, emit_last, version)
    data = np.array([], dtype=np.uint8) if buffer is None else np.frombuffer(bl._buffer(buffer), np.uint8).copy()
    size = -1 if buffer is None else len(data)
    if version in bl.PROTOCOL_VERSIONS:
        return _profiled(program, seed, data, size, T, max_steps, max_pairs, indexed,
                         emit_last, version, False, PersistentImage())[0]
    bodies, lens = encode_programs([program], version)
    out = np.empty(T, dtype=np.uint8)
    trace = np.empty(max_steps if buffer is None else size, dtype=np.uint8)
    img = PersistentImage(table_size(version))
    n, used, d, stop, built, reads, _, _ = _execute(
        (bodies[0], lens[0], _VERSION_TABLES[version][0]), np.uint64(int(seed) & ((1 << 64) - 1)),
        max_steps, (img.slots, img.car, img.cdr), data, size, False, opt, out, trace)
    return bl._result(out[:n], trace[:reads], used, d, stop, built)


_pack_row = njit(inline="always")(bl._pack_row)


@njit(cache=True, parallel=True, nogil=True)
def _pack_batch(bodies, lengths, setups, setup_lengths, present, arity, initial, seeds,
                data, sizes, counts, opt, out, mask, ends, n_inputs, attempts, stats):
    for i in prange(len(seeds)):
        output = np.empty(opt.cap, dtype=np.uint8)
        trace = np.empty(out.shape[1] if opt.expose else 0, dtype=np.uint8)
        stats[i] = _pack_row(
            _execute, _splitmix, (bodies[i], lengths[i], arity),
            (setups[i], setup_lengths[i], arity), present[i], initial, seeds[i],
            data[i], sizes[i], counts[i], opt, output, trace,
            out[i], mask[i], ends[i], n_inputs[i], attempts[i])


def pack_batch(programs, seeds, **options):
    """Use the parallel v5 packer or compiled turns with the v5.1+ host protocol."""
    if "spec" in options or options.get("version") in bl.PROTOCOL_VERSIONS:
        return bl._episodes(_compiled_call, programs, seeds, **options)
    T, opt, seeds, setups, schedules = bl._prepare(programs, seeds, **options)
    bodies, lengths = encode_programs(programs, opt.version)
    setup_bodies, setup_lengths = encode_programs([p or "" for p in setups], opt.version)
    present = np.array([p is not None for p in setups], dtype=np.bool_)
    counts = np.array([-1 if row is None else len(row) for row in schedules], dtype=np.int64)
    n = len(programs)
    m = max(1, int(counts.max(initial=0)))
    width = max((len(x) for row in schedules if row for x in row), default=0)
    data = np.empty((n, m, width), dtype=np.uint8)
    sizes = np.full((n, m), -1, dtype=np.int64)
    for i, row in enumerate(schedules):
        for j, x in enumerate(row or []):
            data[i, j, :len(x)] = np.frombuffer(x, np.uint8)
            sizes[i, j] = len(x)
    dest = [np.empty((n, T), dtype=dtype) for dtype in (np.uint8, np.uint8, np.int64, np.int64, np.int64)]
    stats = np.empty((n, len(bl.STAT_NAMES)), dtype=np.int64)
    _pack_batch(bodies, lengths, setup_bodies, setup_lengths, present, _VERSION_TABLES[opt.version][0],
                (np.full(table_size(opt.version), -1, dtype=np.int64),
                 np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)),
                np.asarray(seeds, dtype=np.uint64), data, sizes, counts,
                opt, *dest, stats)
    return [bl._packed(s, *row) for s, row in zip(stats, zip(*dest))]


def pack(bodies, lengths, arity, table, arena, seeds, cap, steps, row_steps, pairs, expose,
         mask_inputs, out, mask, ends, stats):
    """Array adapter for the pinned self-play shim. Use an empty arena and an empty
    table (all -1). Only the populated row prefixes are written. stats is [10, B].
    """
    n = len(lengths)
    if len(arena) or np.any(table != -1) or len(table) not in (16, 256):
        raise ValueError("pack expects empty stateless RAM")
    if (bodies.ndim != 2 or bodies.shape[0] != n or arity.shape != (256,)
            or np.any(lengths < 0) or np.any(lengths > bodies.shape[1])):
        raise ValueError("invalid program or arity dimensions")
    if (out.ndim != 2 or out.shape[0] != n or mask.shape != out.shape
            or ends.shape not in ((n, 0), out.shape) or seeds.shape != (n,) or stats.shape != (10, n)):
        raise ValueError("invalid output, seed or stats dimensions")
    bl._check_limits(cap, steps, row_steps, pairs)
    opt = bl._Options(cap, steps, row_steps, pairs, expose, mask_inputs, 1, False, False, "v4.1")
    unused = np.empty((n, 0), dtype=np.int64)
    _pack_batch(bodies, lengths, bodies, lengths, np.zeros(n, dtype=np.bool_), arity,
                (table, arena, arena), np.asarray(seeds, dtype=np.uint64), np.empty((n, 1, 0), dtype=np.uint8),
                np.full((n, 1), -1, dtype=np.int64), np.full(n, -1, dtype=np.int64),
                opt, out, mask, ends, unused, unused, stats.T)


def _compiled_call(program, seed, data, spec, before, private):
    cells = np.asarray(before.cells, dtype=np.int64).reshape(-1, 2)
    img = PersistentImage(256, before.slots, cells[:, 0].copy(), cells[:, 1].copy())
    buf = np.frombuffer(b"" if data is None else bl._buffer(data), dtype=np.uint8).copy()
    result, arena = _profiled(program, seed, buf, -1 if data is None else len(buf),
                              spec.cap, spec.turn_step_budget, spec.pair_budget, spec.indexed,
                              spec.emit_last, spec.version, private, img, spec.suppress_writes and not private)
    for slot in spec.scratch_slots:
        arena[0][slot] = before.slots[slot]
    compact, capped = compact_image_from_arena(*arena, max_image_pairs=spec.retained_state_budget)
    if capped:
        return result, None
    return result, RAMSnapshot(tuple(compact.slots.tolist()),
                               tuple(zip(compact.car.tolist(), compact.cdr.tolist())))


def run_transition(program, seed=0, *, buffer=None, spec=EpisodeSpec(), snapshot=RAMSnapshot(),
                   reset_base=RAMSnapshot()):
    """Compiled transition with a compact immutable snapshot at its boundary."""
    before = reset_base if spec.reset_between_turns else snapshot
    return bl._transition(_compiled_call, program, seed, buffer, spec, before)


def interact_batch(environments, agents, seeds, **options):
    """Route bounded observations and actions between compiled role invocations."""
    return bl._interact(_compiled_call, environments, agents, seeds, **options)


def diagnose_memory(program, inputs=None, **options):
    """Run the paired memory diagnostic using compiled calls for all six replays."""
    return bl._diagnose_memory(_compiled_call, program, inputs, **options)


__all__ = [
    "diagnose_memory",
    "EpisodeSpec", "RAMSnapshot", "run_transition", "interact_batch",
    "HALT", "OUTPUT", "STEPS", "MEMORY", "STOP_NAMES", "SplitMix64", "splitmix64",
    "PersistentImage", "compact_image_from_python", "compact_image_from_arena",
    "make_arity_table", "program_body", "encode_programs",
    "run_traced", "pack_batch", "pack",
    "run_batch", "run_reference", "run_round_batch", "run_round_reference", "MilestoneTracker",
]
