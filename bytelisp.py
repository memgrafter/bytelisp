import hashlib
import json
import random
from dataclasses import dataclass, replace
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

ARITY_V6 = {**ARITY, "J": 3}
PROTOCOL_VERSIONS = ("v5.1", "v6", "v6.1")
BUFFER_VERSIONS = ("v5", *PROTOCOL_VERSIONS)
WIDE_VERSIONS = ("v4.1", *BUFFER_VERSIONS)

VERSIONS = {
    "v1": tuple(ARITY_V1),
    "v2": tuple(ARITY_V1) + tuple(ARITY_V2_EXT),
    "v3": tuple(ARITY_V1) + tuple(ARITY_V2_EXT) + tuple(ARITY_V3_EXT),
    "v4": tuple(ARITY),
    "v4.1": tuple(ARITY),
    "v5": tuple(ARITY),
    "v5.1": tuple(ARITY),
    "v6": tuple(ARITY_V6),
    "v6.1": tuple(ARITY_V6),
}
END = "F"
NIL = None                      # false / empty; a pair is a 2-tuple; a byte is an int


def table_size(version="v4"):
    """Motif/symbol table width: 256 slots for v4.1 and later, 16 for v4 and earlier."""
    return 256 if version in WIDE_VERSIONS else 16


def version_spec(version="v4"):
    """Return (body_alphabet, alphabet_with_F, arity_dict) for the requested version."""
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}: choose from {tuple(VERSIONS)}")
    syms = VERSIONS[version]
    body = "".join(syms)
    return body, body + END, {c: ARITY_V6[c] for c in syms}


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
    if version not in BUFFER_VERSIONS and (buffer is not None or indexed or emit_last):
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
        self.eval_calls = self.fold_iterations = self.branches = self.coins = 0
        self.read_slots, self.write_slots, self.positions = set(), set(), set()
        self.inherited_reads = set()
        self.local_reads, self.suppressed_slots = set(), set()
        self.suppress_writes = False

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
                    self.eval_calls += 1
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
                    self.positions.add(self.cursor)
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
            self.branches += 1
            test = yield self.arg(args, 0), a, False
            return (yield self.arg(args, 1 if test is not NIL else 2), a, False)
        if c == "C":
            self.coins += 1
            return (yield self.arg(args, self.rng.randrange(256) & 1), a, False)
        if c == "J":
            count = yield self.arg(args, 0), a, False
            acc = yield self.arg(args, 1), a, False
            body = self.arg(args, 2)
            for i in range(count if isinstance(count, int) else 0):
                self.tick()
                binding = self._alloc_pair(i, acc)
                self.fold_iterations += 1
                acc = yield body, binding, False
            return acc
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
            if c == "R":
                if (n & self._tmask) not in self.write_slots:
                    self.inherited_reads.add(n & self._tmask)
                else:
                    self.local_reads.add(n & self._tmask)
                self.read_slots.add(n & self._tmask)
                return self.t[n & self._tmask]
            return self.h[n]
        q = yield self.arg(args, 1), a, False
        if c == ".": return self._alloc_pair(p, q)
        if c == "!": return (yield p, q, True)
        if c == "=":
            return 1 if not isinstance(p, tuple) and not isinstance(q, tuple) and p == q else NIL
        if c == "W":
            slot = (p & self._tmask) if isinstance(p, int) else 0
            if self.suppress_writes:
                self.suppressed_slots.add(slot)
                return q
            self.write_slots.add(slot)
            self.t[slot] = q
            return q
        if c == "B":
            if self.buffer is not None and p is NIL:
                if q is NIL:
                    return len(self.buffer)
                if isinstance(q, int) and q < len(self.buffer):
                    self.positions.add(q)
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


def _profile(m):
    profile = dict(eval_calls=m.eval_calls, fold_iterations=m.fold_iterations,
                   branches=m.branches, coins=m.coins, positions=sorted(m.positions),
                   inherited_reads=sorted(m.inherited_reads),
                   read_slots=sorted(m.read_slots), write_slots=sorted(m.write_slots))
    if m.version == "v6.1":
        profile.update(local_reads=sorted(m.local_reads), suppressed_slots=sorted(m.suppressed_slots))
    return profile


def run_traced(program, seed=0, *, T=4095, max_steps=1 << 20, max_pairs=1 << 16,
               buffer=None, indexed=False, emit_last=False, version="v5"):
    """One execution with SplitMix64. Only successful comma reads enter trace."""
    _check_limits(T, max_steps, max_pairs)
    m = Machine(limit=T, steps=max_steps, max_pairs=max_pairs, rng=SplitMix64(seed),
                version=version, buffer=buffer, indexed=indexed, emit_last=emit_last, trace=True)
    m.run(program)
    result = _result(m.row, m.trace, m.used, m.max_depth, m.stop, m.pairs)
    if version in PROTOCOL_VERSIONS:
        result.update(_profile(m))
    return result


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
    if version not in BUFFER_VERSIONS and (prelude is not None or turns != 1):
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
    if "spec" in options or options.get("version") in PROTOCOL_VERSIONS:
        return _episodes(_python_call, programs, seeds, **options)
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


@dataclass(frozen=True)
class EpisodeSpec:
    """v5.1 and later execution contract. A schedule here is shared by rows, buffers= is per row."""
    version: str = "v5.1"
    input_source: str = "auto"
    input_schedule: tuple | None = None
    prelude: str | bytes | None = None
    agent_prelude: str | bytes | None = None
    turns: int | None = None
    indexed: bool = False
    emit_last: bool = False
    expose_inputs: bool = True
    mask_inputs: bool = True
    empty_event_policy: str | None = None
    transition_commit: str = "commit_partial"
    row_step_budget: int = 1 << 20
    turn_step_budget: int = 1 << 16
    pair_budget: int = 1 << 16
    retained_state_budget: int = 16384
    scratch_slots: tuple = ()
    T: int = 4095
    cap: int = 256
    message_limit: int = 255
    observable_roles: tuple = ("environment", "agent")
    supervised_roles: tuple = ("agent",)
    body_origin: str = "unspecified"
    prelude_origin: str = "supplied"
    agent_origin: str = "unspecified"

    # None selects the version-specific defaults. New options never enter events/1 digests.
    prelude_mode: str | None = None
    input_exposure: str | None = None
    target_budget: int | None = None
    suppress_writes: bool = False
    reset_between_turns: bool = False

    def __post_init__(self):
        if self.version not in PROTOCOL_VERSIONS:
            raise ValueError("EpisodeSpec requires v5.1, v6 or v6.1")
        memory = self.version == "v6.1"
        if self.turns is None:
            object.__setattr__(self, "turns", 2 if memory else 1)
        if self.empty_event_policy is None:
            object.__setattr__(self, "empty_event_policy", "retain_public_input" if memory else "skip")
        if memory:
            if self.prelude_mode is None:
                object.__setattr__(self, "prelude_mode", "isolated")
            if self.input_exposure is None:
                object.__setattr__(self, "input_exposure", "accessed")
            if self.prelude_mode not in ("isolated", "preload"):
                raise ValueError("unknown prelude mode")
            if self.input_exposure not in ("accessed", "full"):
                raise ValueError("unknown finite input exposure")
            if self.target_budget is not None and (type(self.target_budget) is not int or self.target_budget < 1):
                raise ValueError("target_budget must be a positive integer")
            if (type(self.turns) is not int or type(self.suppress_writes) is not bool
                    or type(self.reset_between_turns) is not bool):
                raise ValueError("invalid turns or intervention flag")
        elif (self.prelude_mode is not None or self.input_exposure is not None or self.target_budget is not None
              or self.suppress_writes or self.reset_between_turns):
            raise ValueError("memory protocol options require v6.1")
        if self.input_source not in ("auto", "finite_buffer", "random"):
            raise ValueError("unknown input source")
        if self.transition_commit not in ("commit_partial", "commit_on_halt", "rollback_on_resource_limit"):
            raise ValueError("unknown transition commit policy")
        if self.empty_event_policy not in ("skip", "retain_public_input"):
            raise ValueError("unknown empty event policy")
        _check_limits(self.T, self.row_step_budget, self.pair_budget, self.retained_state_budget)
        if min(self.turns, self.cap, self.turn_step_budget) <= 0 or not 1 <= self.message_limit <= 255:
            raise ValueError("invalid turn or message bounds")
        for key in ("scratch_slots", "observable_roles", "supervised_roles"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        if not set(self.scratch_slots) <= set(range(256)):
            raise ValueError("scratch slots must be bytes")
        if not set(self.supervised_roles) <= set(self.observable_roles) <= {"environment", "agent"}:
            raise ValueError("supervised roles must be observable environment or agent roles")
        if self.input_schedule is not None:
            object.__setattr__(self, "input_schedule", tuple(map(_buffer, self.input_schedule)))


@dataclass(frozen=True)
class RAMSnapshot:
    """Immutable hash-consed RAM. Slot/cell references use -1, bytes, or 256 + cell index."""
    slots: tuple = (-1,) * 256
    cells: tuple = ()
    # Writer identity travels with a v6.1 snapshot, including explicit writes of NIL.
    program_slots: tuple = ()
    prelude_slots: tuple = ()

    def __post_init__(self):
        # Validate before these references can be passed to unchecked compiled code.
        if type(self.slots) is not tuple or len(self.slots) != 256 or type(self.cells) is not tuple:
            raise ValueError("invalid RAM snapshot")
        for slots in (self.program_slots, self.prelude_slots):
            if type(slots) is not tuple or any(type(k) is not int or not 0 <= k < 256 for k in slots):
                raise ValueError("invalid writer metadata")
        if set(self.program_slots) & set(self.prelude_slots):
            raise ValueError("ambiguous RAM writer")
        for i, pair in enumerate(self.cells):
            if type(pair) is not tuple or len(pair) != 2 or any(
                    type(x) is not int or not -1 <= x < 256 + i for x in pair):
                raise ValueError("expected topologically ordered pair references")
        if any(type(x) is not int or not -1 <= x < 256 + len(self.cells) for x in self.slots):
            raise ValueError("invalid RAM reference")

    def table(self):
        values = []
        def decode(x):
            return NIL if x < 0 else x if x < 256 else values[x - 256]
        for left, right in self.cells:
            values.append((decode(left), decode(right)))
        return [decode(x) for x in self.slots]

    @classmethod
    def compact(cls, table, budget):
        # Traverse only reachable nodes, memoizing both identity and structural sharing.
        refs, unique = {}, {}
        def ref(x):
            return refs[id(x)] if isinstance(x, tuple) else -1 if x is NIL else x
        for root in table:
            stack = [(root, False)]
            while stack:
                node, visited = stack.pop()
                if not isinstance(node, tuple) or id(node) in refs:
                    continue
                if not visited:
                    stack.extend(((node, True), (node[1], False), (node[0], False)))
                    continue
                cell = ref(node[0]), ref(node[1])
                if cell not in unique:
                    if len(unique) >= budget:
                        return None
                    unique[cell] = 256 + len(unique)
                refs[id(node)] = unique[cell]
        return cls(tuple(map(ref, table)), tuple(unique))


def _python_call(program, seed, data, spec, before, private):
    initial = before.table()
    m = Machine(limit=spec.cap, steps=spec.turn_step_budget, max_pairs=spec.pair_budget,
                rng=SplitMix64(seed), version=spec.version, init_table=initial, buffer=data,
                indexed=spec.indexed, emit_last=spec.emit_last, trace=True)
    m.suppress_writes = spec.suppress_writes and not private
    m.run(program, private=private)
    result = _result(m.row, m.trace, m.used, m.max_depth, m.stop, m.pairs)
    result.update(_profile(m))
    for slot in spec.scratch_slots:
        m.t[slot] = initial[slot]
    return result, RAMSnapshot.compact(m.t, spec.retained_state_budget)


def _transition(execute, program, seed, data, spec, before, private=False):
    if len(before.cells) > spec.retained_state_budget:
        raise ValueError("snapshot exceeds retained_state_budget")
    result, candidate = execute(program, seed, data, spec, before, private)
    commit = candidate is not None and (
        result["stop"] == HALT or (not private and spec.transition_commit == "commit_partial"))
    if spec.version == "v6.1":
        inherited = set(result["inherited_reads"])
        previous = set(before.program_slots)
        preload = set(before.prelude_slots)
        cross = inherited & previous
        persistent = set(result["write_slots"]) - set(spec.scratch_slots)
        result.update(cross_turn_reads=sorted(cross), prelude_reads=sorted(inherited & preload),
                      program_reads=[] if private else sorted(cross.union(result["local_reads"])),
                      committed_slots=sorted(persistent) if commit else [],
                      rolled_back_slots=[] if commit else sorted(persistent))
        if commit:
            if private:
                preload.update(persistent)
                previous.difference_update(persistent)
            else:
                previous.update(persistent)
                preload.difference_update(persistent)
            candidate = replace(candidate, program_slots=tuple(sorted(previous)), prelude_slots=tuple(sorted(preload)))
    after = candidate if commit else before
    result.update(committed=commit, state_capped=candidate is None, retained_pairs=len(after.cells))
    if private:
        result["trace"] = b""
    return result, after


def run_transition(program, seed=0, *, buffer=None, spec=EpisodeSpec(), snapshot=RAMSnapshot(),
                   reset_base=RAMSnapshot()):
    """Fork a single turn from snapshot, returning (profiled execution, new snapshot)."""
    before = reset_base if spec.reset_between_turns else snapshot
    return _transition(_python_call, program, seed, buffer, spec, before)


def _source(program):
    if isinstance(program, str):
        program = program.encode("latin-1")
    return bytes(program).split(b"F", 1)[0]


def _digest(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":"),
                                      default=lambda x: vars(x) if isinstance(x, RAMSnapshot) else x.hex()).encode()).hexdigest()


def _options(spec=None, **kwargs):
    aliases = {"row_steps": "row_step_budget", "steps": "turn_step_budget",
               "pairs": "pair_budget", "expose": "expose_inputs"}
    options = {aliases.get(k, k): v for k, v in kwargs.items()}
    return EpisodeSpec(**options) if spec is None else replace(spec, **options)


class _Row:
    """Shared host routing. A VM invocation receives only one role's image and message."""
    def __init__(self, execute, seed, spec, sources, schedule):
        self.execute, self.spec = execute, spec
        self.sources = {role: dict(length=len(_source(p)), origin=origin, sha256=hashlib.sha256(
            _source(p)).hexdigest()) for role, (p, origin) in sources.items() if p is not None}
        self.seed = int(seed) & ((1 << 64) - 1)
        self.streams = {"body": self.seed, "environment": self.seed,
                        "agent": self.seed ^ 0xD1B54A32D192ED03}
        self.memory = spec.version == "v6.1"
        contract = vars(spec).copy()
        if not self.memory:
            for key in ("prelude_mode", "input_exposure", "target_budget", "suppress_writes", "reset_between_turns"):
                del contract[key]
        tag = "ByteLisp/events/2" if self.memory else "ByteLisp/events/1"
        self.contract = _digest(tag, contract, self.seed, self.sources, schedule)
        self.bases, self.snapshots = {}, {}
        self.work = []
        self.initialized = {role: set() for role in self.streams}
        self.updated = {role: set() for role in self.streams}
        self.out, self.mask, self.roles, self.ids = bytearray(), bytearray(), bytearray(), []
        self.ends, self.attempts, self.inputs = [], [], []
        self.pending = []
        self.remaining = spec.row_step_budget

    def call(self, role, program, data, before, attempt, private=False, message=False):
        if not self.remaining:
            return None, before
        self.streams[role], seed = splitmix64(self.streams[role])
        s = self.spec
        s = replace(s, turn_step_budget=min(s.turn_step_budget, self.remaining),
                    cap=min(s.cap, s.message_limit) if message else s.cap)
        if not private and s.reset_between_turns:
            before = self.bases[role]
        r, after = _transition(self.execute, program, seed, data, s, before, private)
        self.remaining -= r["steps"]
        entry = {k: v for k, v in r.items() if k not in ("out", "trace")}
        entry.update(role=role, attempt=attempt, private=private, emitted=len(r["out"]),
                     module=role + "_prelude" if private else role)
        entry["input_size"] = len(data) if data is not None else None
        if self.memory:
            if not private:
                self.snapshots[role] = after
        else:
            # Legacy rows keep their original, host-side writer accounting.
            inherited = set(r["inherited_reads"])
            previous = self.updated[role]
            entry["cross_turn_reads"] = sorted(inherited & previous)
            entry["prelude_reads"] = sorted((inherited - previous) & self.initialized[role])
            if r["committed"]:
                destinations = self.initialized[role] if private else previous
                destinations.update(set(r["write_slots"]) - set(s.scratch_slots))
        self.work.append(entry)
        return r, after

    def initialize(self, role, program):
        base = RAMSnapshot()
        if program is not None:
            r, after = self.call(role, program, None, base, -1, private=True)
            if not r or not r["committed"]:
                return None
            if self.memory:
                self.work[-1]["setup_digest"] = _digest(after)
            if self.spec.prelude_mode != "isolated":
                base = after
        self.bases[role] = base
        return base

    def flush(self, events, truncate):
        # An event is (attempt, public prefix, target, prefix role, target role).
        group = self.pending + events
        required = sum(len(x) + len(y) for _, x, y, _, _ in group)
        available = self.spec.T - len(self.out)
        if required > available and (not truncate or required - len(group[-1][2]) >= available):
            return False
        for i, x, y, rx, ry in group:
            y = y[:self.spec.T - len(self.out) - len(x)]
            self.out.extend(x + y)
            self.mask.extend(bytes([int(rx == 0 and not self.spec.mask_inputs)]) * len(x)
                             + bytes([1]) * len(y))
            self.roles.extend(bytes([rx]) * len(x) + bytes([ry]) * len(y))
            self.ids.extend([len(self.ends)] * (len(x) + len(y)))
            self.ends.append(len(self.out))
            self.attempts.append(i)
            self.inputs.append(len(x))
        self.pending.clear()
        return True

    def finish(self):
        count = len(self.ends)
        visible = set(self.attempts)
        kept = [e for e in self.work if e["attempt"] in visible and
                (e["role"] == "body" or (e["role"] in self.spec.observable_roles and e["emitted"]))]
        stats = dict(length=len(self.out), steps=self.spec.row_step_budget - self.remaining,
                     max_depth=max((e["max_depth"] for e in self.work), default=0),
                     stop=self.work[-1]["stop"] if self.work else HALT,
                     pairs=sum(e["pairs"] for e in self.work), episodes=count,
                     inputs=sum(self.inputs), outputs=len(self.out) - sum(self.inputs),
                     halted=sum(e["stop"] == HALT for e in kept),
                     step_capped=sum(e["stop"] == STEPS for e in kept))
        turns = [e for e in self.work if not e["private"]]
        supplied = sum(e["input_size"] or 0 for e in turns)
        committed = [e for e in turns if e["committed"]]
        telemetry = dict(sources=self.sources, executions=self.work,
                         input_coverage=sum(len(e["positions"]) for e in turns) / supplied if supplied else None,
                         cross_turn_reads=sum(len(e["cross_turn_reads"]) for e in turns),
                         prelude_reads=sum(len(e["prelude_reads"]) for e in turns),
                         complete_transition=sum(e["stop"] == HALT for e in committed) / len(committed)
                         if committed else None,
                         peak_retained_pairs=max((e["retained_pairs"] for e in self.work), default=0),
                         state_caps=sum(e["state_capped"] for e in self.work),
                         supervised_bytes=sum(self.mask), transition_commit=self.spec.transition_commit,
                         empty_event_policy=self.spec.empty_event_policy)
        row = dict(out=bytes(self.out), mask=bytes(self.mask), ends=self.ends,
                   n_inputs=self.inputs, attempts=self.attempts, role_ids=bytes(self.roles),
                   event_ids=self.ids, stats=stats, telemetry=telemetry)
        if self.memory:
            row["snapshots"] = self.snapshots
            self.memory_metrics(row, turns)
        row["replay_digest"] = _digest(self.contract, row)
        return row

    def memory_metrics(self, row, turns):
        # Keep the learner mask intact. Only the separate reward view is budgeted.
        budget = self.spec.target_budget
        reward = bytearray(self.mask)
        targets = sum(reward)
        if budget is not None and targets > budget:
            left = budget
            for i, bit in enumerate(reward):
                if not left:
                    reward[i] = 0
                else:
                    left -= bit
        row["reward_mask"] = bytes(reward)
        slots = {(e["role"], k) for e in turns for k in e["write_slots"]}
        row["telemetry"].update(
            program_reads=sum(len(e["program_reads"]) for e in turns),
            local_reads=sum(len(e["local_reads"]) for e in turns),
            distinct_program_written_slots=len(slots),
            committed_write_turns=sum(bool(e["committed_slots"]) for e in turns),
            rolled_back_write_turns=sum(bool(e["rolled_back_slots"]) for e in turns),
            partial_write_turns=sum(bool(e["committed_slots"]) and e["stop"] != HALT for e in turns),
            suppressed_write_turns=sum(bool(e["suppressed_slots"]) for e in turns),
            prelude_mode=self.spec.prelude_mode, input_exposure=self.spec.input_exposure,
            target_budget=budget, reward_targets=sum(reward),
            target_shortfall=max(0, budget - targets) if budget is not None else 0)


def _expand(value, n):
    if value is None or isinstance(value, (bytes, str)):
        return [value] * n
    if len(value) != n:
        raise ValueError("one prelude per row")
    return value


def _episodes(execute, programs, seeds, *, buffers=None, spec=None, **options):
    s = _options(spec, **options)
    n = len(programs)
    if len(seeds) != n or (buffers is not None and len(buffers) != n):
        raise ValueError("one seed and schedule per row")
    if buffers is not None and s.input_schedule is not None:
        raise ValueError("choose either buffers or input_schedule")
    finite = buffers is not None or s.input_schedule is not None
    if s.input_source != "auto" and finite != (s.input_source == "finite_buffer"):
        raise ValueError("input source and schedule disagree")
    rows = []
    for j, (program, seed, setup) in enumerate(zip(programs, seeds, _expand(s.prelude, n))):
        data = s.input_schedule if buffers is None else tuple(map(_buffer, buffers[j]))
        local = replace(s, prelude=setup, input_schedule=None)
        row = _Row(execute, seed, local, {"body": (program, s.body_origin),
                   "body_prelude": (setup, s.prelude_origin)}, data)
        base = row.initialize("body", setup) if s.T else None
        i = empty = pending_bytes = 0
        while base is not None and row.remaining and len(row.out) < s.T and (data is None or i < len(data)):
            if i % s.turns == 0:
                table = base
                row.updated["body"].clear()
                if row.memory:
                    # Unanswered writes cannot explain a different trajectory's answer.
                    row.pending.clear()
                    pending_bytes = 0
            buf = None if data is None else data[i]
            r, table = row.call("body", program, buf, table, i)
            x = (r["trace"] if buf is None else buf) if s.expose_inputs else b""
            if x and buf is not None and s.input_exposure == "accessed":
                x = bytes(buf[k] for k in r["positions"])
            event = (i, x, r["out"], 0, 1)
            i += 1
            if not r["out"]:
                empty += 1
                if s.empty_event_policy == "retain_public_input" and x:
                    pending_bytes += len(x)
                    if pending_bytes >= s.T - len(row.out):
                        break
                    row.pending.append(event)
                if data is None and (empty >= 4*s.turns or
                                     (s.turns == 1 and not r["trace"] and not r["coins"])):
                    break
                continue
            empty = pending_bytes = 0
            if not row.flush([event], truncate=True):
                break
        rows.append(row.finish())
    return rows


def _interact(execute, environments, agents, seeds, *, spec=None, initial_inputs=None, **options):
    s = _options(spec, **options)
    n = len(seeds)
    if initial_inputs is None:
        initial_inputs = [b""] * n
    if len(environments) != n or len(agents) != n or len(initial_inputs) != n:
        raise ValueError("one environment, agent and starting message per row")
    if s.input_source == "random" or s.input_schedule is not None:
        raise ValueError("interaction inputs come from initial_inputs and previous messages")
    rows = []
    for world, policy, seed, first, wp, ap in zip(environments, agents, seeds, initial_inputs,
                                                _expand(s.prelude, n), _expand(s.agent_prelude, n)):
        first = _buffer(first)
        if len(first) > s.message_limit:
            raise ValueError("initial input exceeds message_limit")
        sources = {"environment": (world, s.body_origin), "agent": (policy, s.agent_origin),
                   "environment_prelude": (wp, s.prelude_origin), "agent_prelude": (ap, s.prelude_origin)}
        row = _Row(execute, seed, replace(s, prelude=wp, agent_prelude=ap), sources, first)
        env = row.initialize("environment", wp) if s.T else None
        agent = row.initialize("agent", ap) if env is not None else None
        action = first
        pending_bytes = 0
        for i in range(s.turns):
            if env is None or agent is None or not row.remaining or len(row.out) == s.T:
                break
            obs, env = row.call("environment", world, action, env, i, message=True)
            answer, agent = row.call("agent", policy, obs["out"], agent, i, message=True)
            if answer is None:
                break
            action = answer["out"]
            events = []
            for role, code, value in (("environment", 2, obs["out"]), ("agent", 3, action)):
                if value and role in s.observable_roles:
                    supervised = role in s.supervised_roles
                    events.append((i, b"" if supervised else value, value if supervised else b"", code, code))
            if any(e[2] for e in events):
                pending_bytes = 0
                if not row.flush(events, truncate=False):
                    break
            elif s.empty_event_policy == "retain_public_input":
                row.pending.extend(events)
                pending_bytes += sum(len(e[1]) for e in events)
                if pending_bytes >= s.T - len(row.out):
                    break
        rows.append(row.finish())
    return rows


def interact_batch(environments, agents, seeds, **options):
    """One closed-loop trajectory per row. Only messages cross role boundaries."""
    return _interact(_python_call, environments, agents, seeds, **options)


def _diagnose_memory(execute, program, inputs, *, seed=0, spec=None, change_turn=0,
                     replacement=None, target_turn=None):
    """Compare raw target calls, never packed offsets, across six paired replays."""
    if inputs is None:
        if spec is None or spec.input_schedule is None:
            raise ValueError("supply inputs or a scheduled spec")
        inputs = spec.input_schedule
        spec = replace(spec, input_schedule=None)
    inputs = tuple(map(_buffer, inputs))
    if target_turn is None:
        target_turn = len(inputs) - 1
    if (type(change_turn) is not int or type(target_turn) is not int
            or not 0 <= change_turn < target_turn < len(inputs)):
        raise ValueError("choose an earlier input and a later target")
    if spec is None:
        spec = EpisodeSpec(version="v6.1", turns=len(inputs))
    if (spec.version != "v6.1" or spec.input_source == "random" or spec.input_schedule is not None
            or spec.suppress_writes or spec.reset_between_turns or len(inputs) > spec.turns):
        raise ValueError("supply one finite trajectory and an unrestricted v6.1 spec without a schedule")
    original = inputs[change_turn]
    if replacement is None:
        if not original:
            raise ValueError("empty input requires an explicit replacement")
        replacement = original[:-1] + bytes([original[-1] ^ 1])
    replacement = _buffer(replacement)
    if replacement == original:
        raise ValueError("replacement must change the earlier buffer")
    changed = inputs[:change_turn] + (replacement,) + inputs[change_turn + 1:]
    sources = {"body": (program, spec.body_origin), "body_prelude": (spec.prelude, spec.prelude_origin)}

    def replay(s, schedule):
        row = _Row(execute, seed, s, sources, schedule)
        table = row.initialize("body", s.prelude)
        answers = []
        for i in range(target_turn + 1):
            if table is None or not row.remaining:
                break
            r, table = row.call("body", program, schedule[i], table, i)
            answers.append(r["out"])
        # A missing or resource-truncated answer must never look like a silent halt.
        complete = len(answers) == target_turn + 1 and row.work[-1]["stop"] == HALT
        return dict(outputs=tuple(answers), complete=complete, executions=row.work, snapshot=table,
                    replay_digest=_digest(row.contract, row.work, answers, table))

    trials = {}
    for name, mode in (("baseline", spec), ("suppressed", replace(spec, suppress_writes=True)),
                       ("reset", replace(spec, reset_between_turns=True))):
        trials[name] = tuple(replay(mode, schedule) for schedule in (inputs, changed))

    def differs(pair):
        a, b = pair
        if not (a["complete"] and b["complete"]):
            return None
        return a["outputs"][-1] != b["outputs"][-1]

    sensitive = differs(trials["baseline"])
    suppressed = differs(trials["suppressed"])
    reset = differs(trials["reset"])
    eliminated = sensitive is True and suppressed is False
    reset_eliminates = sensitive is True and reset is False
    return dict(public_input_sensitive=sensitive, w_suppression_eliminates_effect=eliminated,
                reset_eliminates_effect=reset_eliminates,
                conclusive=None not in (sensitive, suppressed, reset),
                useful_writable_memory=eliminated and reset_eliminates, trials=trials)


def diagnose_memory(program, inputs=None, **options):
    """Probe earlier public input dependence with paired write suppression and RAM reset."""
    return _diagnose_memory(_python_call, program, inputs, **options)


if __name__ == "__main__":
    import sys
    sys.setrecursionlimit(100000)
    version = "v4"
    args = sys.argv[1:]
    if len(args) >= 2 and args[0] in ("--v1", "--v2", "--v3", "--v4", "--v4.1", "--v5", "--v5.1", "--v6", "--v6.1"):
        version, args = args[0][2:], args[1:]
    print(Machine(seed=1, limit=16, version=version).run(args[0]))
