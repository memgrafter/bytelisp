import random
from typing import NamedTuple

ARITY_V1 = {
    "_": 0, "0": 0, ",": 0, "x": 0, "y": 0, "z": 0, "$": 0, ":": 0,
    "^": 1, "v": 1, "A": 1, "D": 1, "'": 1,
    "+": 2, "-": 2, ".": 2, "!": 2, "=": 2, "?": 3,
}
ARITY_V2_EXT = {
    "<": 2, "*": 2, "U": 2, "H": 1, "N": 2, "@": 2,
}
ARITY_V3_EXT = {
    "X": 2, "%": 2, ">": 2,
}
ARITY_V4_EXT = {
    "W": 2, "R": 1, "C": 2, "B": 2,
}
ARITY = {**ARITY_V1, **ARITY_V2_EXT, **ARITY_V3_EXT, **ARITY_V4_EXT}

VERSIONS = {
    "v1": tuple(ARITY_V1),
    "v2": tuple(ARITY_V1) + tuple(ARITY_V2_EXT),
    "v3": tuple(ARITY_V1) + tuple(ARITY_V2_EXT) + tuple(ARITY_V3_EXT),
    "v4": tuple(ARITY),
    "v4.1": tuple(ARITY),
    "v5": tuple(ARITY),
}
END = "F"
NIL = None                      # false / empty; a pair is a 2-tuple; a byte is an int


def table_size(version="v4"):
    """Motif/symbol table width: 256 slots for v4.1 and v5, 16 for v4 and earlier."""
    return 256 if version in ("v4.1", "v5") else 16


def version_spec(version="v4"):
    """Return (body_alphabet, alphabet_with_F, arity_dict) for version 'v1', 'v2', 'v3', 'v4', 'v4.1', or 'v5'."""
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}: choose from {tuple(VERSIONS)}")
    syms = VERSIONS[version]
    body = "".join(syms)
    return body, body + END, {c: ARITY[c] for c in syms}


HALT, OUTPUT, STEPS, MEMORY = 0, 1, 2, 3
STOP_NAMES = ("halt", "output", "steps", "memory")


def splitmix64(state: int) -> tuple[int, int]:
    """(new_state, output) of splitmix64."""
    m = (1 << 64) - 1
    state = (state + 0x9E3779B97F4A7C15) & m
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return state, z ^ (z >> 31)


class SplitMix64:
    """Deterministic byte stream (top 8 bits of splitmix64) matching the Numba kernel."""

    def __init__(self, seed: int = 0):
        self.state = int(seed) & ((1 << 64) - 1)

    def randrange(self, n: int) -> int:
        if n != 256:
            raise ValueError("bytelisp draws bytes only")
        self.state, z = splitmix64(self.state)
        return z >> 56


class Limit(Exception):
    pass


def parse(src, version="v4", arity=None):
    """Program text -> list of statements. An argument-free symbol is its byte; a symbol with
    arguments is the list (byte, argument, ...) built from pairs. Missing arguments are `_`."""
    if arity is None:
        _, _, arity = version_spec(version)
    if isinstance(src, (bytes, bytearray)):
        src = src.decode("latin-1")
    src = src.split(END)[0]
    n, under = len(src), ord("_")
    out, i = [], 0
    while i < n:
        stack = []
        while True:
            if i >= n:
                v = under
            else:
                c = src[i]
                i += 1
                k = arity[c]
                if k:
                    stack.append((ord(c), k, []))
                    continue
                v = ord(c)
            while stack:
                head, k, args = stack[-1]
                args.append(v)
                if len(args) < k:
                    break
                stack.pop()
                tail = NIL
                for a in reversed(args):
                    tail = (a, tail)
                v = (head, tail)
            if not stack:
                break
        out.append(v)
    return out


def _buffer(data):
    if isinstance(data, int):
        raise TypeError("expected a byte sequence, got an integer")
    data = bytes(data)
    if len(data) > 255:
        raise ValueError("a v5 buffer holds at most 255 bytes")
    return data


def _check_modes(version, buffer, indexed, emit_last):
    if version != "v5" and (buffer is not None or indexed or emit_last):
        raise ValueError("buffer, indexed and emit_last require v5")


class Machine:
    def __init__(self, seed=0, limit=4095, steps=10 ** 6, max_pairs=None, rng=None, version="v4",
                 init_table=None, arity=None, *, buffer=None, indexed=False, emit_last=False,
                 trace=False):
        _check_modes(version, buffer, indexed, emit_last)
        self.buffer = _buffer(buffer) if buffer is not None else None
        self.cursor = 0
        self.indexed, self.emit_last = indexed, emit_last
        self.trace = bytearray() if trace else None
        self.used = self.max_depth = 0
        self.stop = HALT
        self.rng = random.Random(seed) if rng is None else rng
        self.limit, self.steps, self.max_pairs = limit, steps, max_pairs
        self.version = version
        self._arity = version_spec(version)[2] if arity is None else dict(arity)
        self._tsize = table_size(version)
        self._tmask = self._tsize - 1
        self.h = [NIL] * 256                # x=h[0], y=h[1], z=h[2], H(k)=h[k]
        if init_table is not None:
            self.t = list(init_table[:self._tsize]) + [NIL] * max(0, self._tsize - len(init_table))
        else:
            self.t = [NIL] * self._tsize    # 16-slot (v4) or 256-slot (v4.1) motif / rule table
        self.row = []
        self.pairs = 0

    def tick(self):
        self.steps -= 1
        if len(self.row) >= self.limit or self.steps < 0:
            self.stop = OUTPUT if len(self.row) >= self.limit else STEPS
            raise Limit
        self.used += 1

    def _charge_pair(self):
        if self.max_pairs is not None and self.pairs >= self.max_pairs:
            self.stop = MEMORY
            raise Limit
        self.pairs += 1

    def _alloc_pair(self, p, q):
        self._charge_pair()
        return (p, q)

    @staticmethod
    def arg(args, i):
        for _ in range(i):
            args = args[1] if isinstance(args, tuple) else NIL
        return args[0] if isinstance(args, tuple) else NIL

    def ev(self, t, a):
        """Evaluate without a Python recursion limit, including recursive ! calls."""
        stack = []
        frame = self._expression(t, a)
        depth = 0
        value = NIL
        while True:
            try:
                child, arg, bang = frame.send(value)
            except StopIteration as done:
                value = done.value
                if not stack:
                    return value
                frame, depth = stack.pop()
            else:
                stack.append((frame, depth))
                if bang:
                    depth += 1
                    self.max_depth = max(self.max_depth, depth)
                frame = self._expression(child, arg)
                value = NIL

    def _expression(self, t, a):
        """Yield (expression, argument, entering_eval) for each child."""
        self.tick()
        if not isinstance(t, tuple):
            c = chr(t) if isinstance(t, int) else ""
            if c == "0": return 0
            if c == ",":
                if self.buffer is None:
                    value = self.rng.randrange(256)
                elif self.cursor < len(self.buffer):
                    value = self.buffer[self.cursor]
                    self.cursor += 1
                else:
                    return NIL
                if self.trace is not None:
                    self.trace.append(value)
                return value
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
            test = yield self.arg(args, 0), a, False
            return (yield self.arg(args, 1 if test is not NIL else 2), a, False)
        if c == "C":
            return (yield self.arg(args, self.rng.randrange(256) & 1), a, False)
        if c == "U":
            cnt_v = yield self.arg(args, 0), a, False
            cnt = cnt_v if isinstance(cnt_v, int) else 0
            if cnt == 0:
                return NIL
            expr = self.arg(args, 1)
            vals = []
            for i in range(cnt):
                v = yield expr, i if self.indexed else a, False
                self._charge_pair()
                vals.append(v)
            res = NIL
            for v in reversed(vals):
                res = (v, res)
            return res
        p = yield self.arg(args, 0), a, False
        if c in "^vADHR":
            n = p if isinstance(p, int) else 0
            if c == "^": return (n + 1) % 256
            if c == "v": return (n - 1) % 256
            if c == "A": return p[0] if isinstance(p, tuple) else NIL
            if c == "D": return p[1] if isinstance(p, tuple) else NIL
            if c == "R": return self.t[n & self._tmask]
            return self.h[n]
        q = yield self.arg(args, 1), a, False
        if c == ".": return self._alloc_pair(p, q)
        if c == "!": return (yield p, q, True)
        if c == "=":
            return 1 if not isinstance(p, tuple) and not isinstance(q, tuple) and p == q else NIL
        if c == "W":
            self.t[(p & self._tmask) if isinstance(p, int) else 0] = q
            return q
        if c == "B":
            if self.buffer is not None and p is NIL:
                if q is NIL:
                    return len(self.buffer)
                if isinstance(q, int) and q < len(self.buffer):
                    return self.buffer[q]
                return NIL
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

    def emit(self, v):
        stack = [v]
        while stack:
            self.tick()                     # emitting costs steps: a value may hold no bytes at all
            x = stack.pop()
            if isinstance(x, int):
                self.row.append(x)
            elif isinstance(x, tuple):
                stack += [x[1], x[0]]

    def run(self, src, *, private=False):
        prog, i, start, last = parse(src, version=self.version, arity=self._arity), 0, None, NIL
        try:
            while True:
                self.tick()
                if i >= len(prog):
                    if start is None or start >= len(prog) or last is NIL:
                        break
                    i = start
                    continue
                t = prog[i]
                i += 1
                visible = not private and (not self.emit_last or i == len(prog))
                if t == ord(":"):
                    if start is None:
                        start = i
                    continue
                if isinstance(t, tuple) and t[0] == ord("@") and "@" in self._arity:
                    s = self.ev(self.arg(t[1], 0), NIL)
                    trans = self.arg(t[1], 1)
                    while True:
                        self.tick()
                        res = self.ev(trans, s)
                        if isinstance(res, tuple):
                            s, out_v = res[0], res[1]
                            if out_v is not NIL:
                                last = out_v
                                self.h = [out_v] + self.h[:255]
                                if visible:
                                    self.emit(out_v)
                        else:
                            last = NIL
                            break
                    continue
                last = self.ev(t, NIL)
                if last is not NIL:
                    self.h = [last] + self.h[:255]
                    if visible:
                        self.emit(last)
        except Limit:
            pass
        return self.row[:self.limit]


def _result(output, trace, used, depth, stop, pairs):
    return dict(out=bytes(output), trace=bytes(trace), steps=int(used), max_depth=int(depth),
                stop=int(stop), pairs=int(pairs))


def run_traced(program, seed=0, *, T=4095, max_steps=1 << 20, max_pairs=1 << 16,
               buffer=None, indexed=False, emit_last=False, version="v5"):
    """One execution with SplitMix64. Only successful comma reads enter trace."""
    _check_limits(T, max_steps, max_pairs)
    m = Machine(limit=T, steps=max_steps, max_pairs=max_pairs, rng=SplitMix64(seed),
                version=version, buffer=buffer, indexed=indexed, emit_last=emit_last, trace=True)
    m.run(program)
    return _result(m.row, m.trace, m.used, m.max_depth, m.stop, m.pairs)


def _check_limits(*limits):
    if any(n < 0 for n in limits):
        raise ValueError("limits must be nonnegative")


class _Options(NamedTuple):
    cap: int
    steps: int
    row_steps: int
    pairs: int
    expose: bool
    mask_inputs: bool
    turns: int
    indexed: bool
    emit_last: bool
    version: str


STAT_NAMES = ("length", "steps", "max_depth", "stop", "pairs", "episodes", "inputs",
              "outputs", "halted", "step_capped")


def _pack_row(execute, mix, program, setup, has_setup, initial, state, data, sizes, count,
              opt, output, trace, out, mask, ends, lengths, attempts):
    """Shared Python/Numba packing policy. Only execute and mix are backend-specific."""
    pos = episodes = inputs = halted = step_capped = empty = attempt = 0
    total_steps = total_pairs = depth = stop = 0
    base = initial
    if has_setup and len(out) and opt.row_steps:
        state, seed = mix(state)
        _, total_steps, depth, stop, total_pairs, _, _, base = execute(
            setup, seed, min(opt.steps, opt.row_steps), initial, data[0], -1, True,
            opt, output, trace)
        if stop != HALT:
            return 0, total_steps, depth, stop, total_pairs, 0, 0, 0, 0, 0
    table = base
    while pos < len(out) and total_steps < opt.row_steps and (count < 0 or attempt < count):
        if attempt % opt.turns == 0:
            table = base
        k = attempt if count >= 0 else 0
        size = sizes[k]
        state, seed = mix(state)
        n, used, d, stop, built, reads, drew, table = execute(
            program, seed, min(opt.steps, opt.row_steps - total_steps), table,
            data[k], size, False, opt, output, trace)
        total_steps += used
        total_pairs += built
        depth = max(depth, d)
        attempt += 1
        if n == 0:
            # Explicit schedules may include silent turns, including initialization.
            empty += 1
            if count < 0 and ((opt.turns == 1 and not drew) or empty >= 4 * opt.turns):
                break
            continue
        empty = 0
        visible = (size if size >= 0 else reads) if opt.expose else 0
        if visible >= len(out) - pos:
            break  # an input is atomic and must have at least one answer byte
        for j in range(visible):
            out[pos] = data[k][j] if size >= 0 else trace[j]
            mask[pos] = not opt.mask_inputs
            pos += 1
        inputs += visible
        take = min(n, len(out) - pos)
        for j in range(take):
            out[pos] = output[j]
            mask[pos] = True
            pos += 1
        if len(ends):
            ends[episodes] = pos
        if len(lengths):
            lengths[episodes] = visible
            attempts[episodes] = attempt - 1
        episodes += 1
        halted += int(stop == HALT)
        step_capped += int(stop == STEPS)
    return pos, total_steps, depth, stop, total_pairs, episodes, inputs, pos - inputs, halted, step_capped


def _execute(program, seed, budget, table, data, size, private, opt, output, trace):
    m = Machine(limit=opt.cap, steps=budget, max_pairs=opt.pairs, rng=SplitMix64(seed),
                version=opt.version, init_table=table, buffer=data if size >= 0 else None,
                indexed=opt.indexed, emit_last=opt.emit_last, trace=True)
    m.run(program, private=private)
    output[:len(m.row)] = m.row
    trace[:len(m.trace)] = m.trace[:len(trace)]
    return len(m.row), m.used, m.max_depth, m.stop, m.pairs, len(m.trace), m.rng.state != seed, m.t


def _prepare(programs, seeds, *, T=4095, cap=256, steps=1 << 16, row_steps=1 << 20,
             pairs=1 << 16, expose=True, mask_inputs=True, turns=1, prelude=None,
             buffers=None, indexed=False, emit_last=False, version="v5"):
    _check_limits(T, cap, steps, row_steps, pairs)
    if turns < 1 or cap == 0 or steps == 0:
        raise ValueError("turns, cap and steps must be positive")
    version_spec(version)
    _check_modes(version, buffers, indexed, emit_last)
    if version != "v5" and (prelude is not None or turns != 1):
        raise ValueError("prelude and trajectories require v5")
    n = len(programs)
    if len(seeds) != n or (buffers is not None and len(buffers) != n):
        raise ValueError("one seed and (if supplied) one buffer schedule per row")
    seeds = [int(x) & ((1 << 64) - 1) for x in seeds]
    setups = [prelude] * n if prelude is None or isinstance(prelude, (str, bytes)) else list(prelude)
    if len(setups) != n:
        raise ValueError("one prelude per row")
    schedules = [None] * n if buffers is None else [[_buffer(x) for x in row] for row in buffers]
    opt = _Options(cap, steps, row_steps, pairs, expose, mask_inputs, turns, indexed, emit_last, version)
    return T, opt, seeds, setups, schedules


def _packed(stats, out, mask, ends, lengths, attempts):
    n, m = int(stats[0]), int(stats[5])
    return dict(out=bytes(out[:n]), mask=bytes(mask[:n]), ends=list(map(int, ends[:m])),
                n_inputs=list(map(int, lengths[:m])), attempts=list(map(int, attempts[:m])),
                stats=dict(zip(STAT_NAMES, map(int, stats))))


def pack_batch(programs, seeds, **options):
    """One delimiter-free row per program. Supply buffers[row][turn] for finite input,
    turns=K to reset RAM every K calls, and prelude for a private row initializer.
    Each row has out, mask, ends, n_inputs, attempts and stats. See PROPOSAL_V5.md.
    """
    T, opt, seeds, setups, schedules = _prepare(programs, seeds, **options)
    rows = []
    for program, seed, setup, schedule in zip(programs, seeds, setups, schedules):
        data = schedule or [b""]
        sizes = [-1] if schedule is None else list(map(len, data))
        count = -1 if schedule is None else len(schedule)
        dest = bytearray(T), bytearray(T), [0] * T, [0] * T, [0] * T
        stats = _pack_row(_execute, splitmix64, program, setup, setup is not None,
                          [NIL] * table_size(opt.version), seed, data, sizes, count, opt,
                          bytearray(opt.cap), bytearray(T), *dest)
        rows.append(_packed(stats, *dest))
    return rows


if __name__ == "__main__":
    import sys
    sys.setrecursionlimit(100000)
    version = "v4"
    args = sys.argv[1:]
    if len(args) >= 2 and args[0] in ("--v1", "--v2", "--v3", "--v4", "--v4.1", "--v5"):
        version, args = args[0][2:], args[1:]
    print(Machine(seed=1, limit=16, version=version).run(args[0]))
