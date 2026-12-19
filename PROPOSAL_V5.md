# ByteLisp v5 · 33 symbols, five opt-in execution choices

Observable, halting transducers are compact in v4.1, while nested evaluation, indexed scans, and private setup are verbose. Keep exactly the v4.1 prior over source strings. Change what a caller can supply, what it observes, and how long the table lives. A recursive grammar already fits in 48 bytes. A grid update benefits much more from cheap indexing than from another arithmetic operator.

## 1. Language contract

**Delta from v4.1 is zero.** The ordered 32-byte body alphabet is `_0,xyz$:^vAD'+-.!=?<*UHN@X%>WRCB`. Append `F` for 33 symbols. The table below groups symbols with identical arity. All descriptions apply to ordinary execution. Sections 2 and 3 specify the opt-ins.

| Bytes | Arity | Value or action |
|---|---:|---|
| `_` | 0 | NIL, the only false value and the empty list |
| `0` | 0 | Byte zero, true |
| `,` | 0 | Next random byte, or next finite input byte |
| `x y z` | 0 | Most recent through third most recent non-NIL statement values |
| `$` | 0 | Current argument, initially NIL |
| `:` | 0 | First top-level loop marker, NIL in expressions |
| `^ v` | 1 | Increment or decrement mod 256 |
| `A D` | 1 | First or second of a pair, NIL on non-pairs |
| `'` | 1 | Return the unevaluated operand as data |
| `H` | 1 | History at index 0 through 255, newest first |
| `R` | 1 | Read one of 256 RAM slots, initially NIL |
| `+ - * X` | 2 | Sum, difference, product, XOR mod 256 |
| `% >` | 2 | Unsigned remainder or logical right shift, zero for divisor zero or shift ≥8 |
| `< =` | 2 | Return 1 or NIL. Unsigned comparison, or exact byte/NIL equality with pairs always unequal |
| `.` | 2 | Construct a pair |
| `!` | 2 | Evaluate first value as code with second value bound to `$` |
| `U` | 2 | Evaluate count once, then collect that many evaluations of the body in order |
| `N` | 2 | Evaluate both operands once, repeat the second value count times |
| `@` | 2 | Top-level private-state loop. Nested occurrences yield NIL without evaluating operands |
| `W` | 2 | Write second value at first index and return the value |
| `C` | 2 | Private random byte, even selects left and odd right. Evaluate only that operand |
| `B` | 2 | Copy a list from emitted bytes, or address a finite buffer with NIL offset |
| `?` | 3 | Evaluate test, then only the second operand if true or the third if false |
| `F` | — | End source before this byte, ignore suffix |

Parse prefix expressions in sequence. Fill every missing operand with `_`, including under quote. Every string over the alphabet parses. A quoted leaf is its ASCII byte. A quoted application is a proper list of its opcode byte and operand trees. Invalid code values under `!` yield NIL. Missing arguments in computed trees yield NIL data. The report's list shorthand mentions `T`. ByteLisp uses `D` for tail. There is no `T` opcode.

Arguments are eager left to right except as specified. Non-bytes coerce to zero in arithmetic, counts, indices and ordinary slices. Output flattens pairs left to right, skipping NIL. Push a non-NIL statement value onto the 256-entry history before emitting. At end, loop after the first marker if there is a following statement and the last result is non-NIL. Top-level `@ init trans` evaluates init once and repeatedly evaluates trans with state in `$`. A pair replaces state with its first part and presents its second part as output if non-NIL. A non-pair stops the loop with last result NIL. Subexpressions never emit.

**Compatibility.** Existing entry points keep their defaults. `Machine` uses Python's `random.Random` unless given an RNG. The CLI accepts `--v5`. Numba's `run_batch`, `run_reference` and both persistent round runners accept `version="v5"` with the ordinary v4.1 semantics. In particular, computed code and incomplete programs retain their meanings. v1 through v4 retain their own operator sets and 16 slots. v4.1 and v5 use 256. The v5 choices below are explicit. In ordinary mode even the source probabilities, arities and ordering for mutation are unchanged.

## 2. Single execution

Both modules expose the same call.

```python
run_traced(program, seed=0, *, T=4095, max_steps=1 << 20, max_pairs=1 << 16,
           buffer=None, indexed=False, emit_last=False, version="v5")
```

The result is a dict containing unpadded bytes `out`, successful comma reads `trace` as bytes, and integers `steps`, `max_depth` (simultaneously active `!` calls), `pairs` and `stop`. Seeds are reduced mod 2⁶⁴. The high byte of each SplitMix64 result supplies the draw. With no buffer, `,` and `C` advance the same stream. Only evaluated commas enter the trace, including through `!`. Quoted commas, skipped branches and the choice draw are invisible. Privacy here describes the training mask and trace, not statistical secrecy. A program can reveal a choice through its output.

The Python `Machine` accepts the same three mode keywords and `trace=True`. Its explicit evaluator stack also handles recursion beyond the host recursion limit. Numba uses an explicit frame and pair arena. The batch packer compiles the shared packing loop and runs rows in parallel.

1. **Finite input.** Supply `buffer` as 0–255 bytes, including the distinct empty buffer `b""`. Longer buffers are rejected at the API boundary so a length always fits a byte. Comma returns the next byte and advances only on success. At EOF it returns NIL forever without a draw or trace entry. `C` still uses the private RNG. `B` evaluates both arguments. With a NIL first value, a NIL second value returns length (`B__`), a byte reads that zero-based position (`B_0` reads the first byte), and a pair or out-of-range byte returns NIL. Indexed reads neither advance the cursor nor append to the comma trace. This reuses the slice operator's previously redundant NIL address. A numeric offset including zero always selects ordinary output. Without a buffer all offsets retain the old meaning. The ordinary slice of length q starts at max(0, L − p − 1) and ends before min(L, start + q) for L bytes already emitted **in this call**.
2. **Indexed unfold.** With `indexed=True`, the count of `U` sees the caller's argument and each body sees its own zero-based counter in `$`. Nested `U` and `!` shadow that binding locally. The caller's value is restored afterwards. This removes the need to keep a counter in RAM and leaves `@` available for general state.
3. **Private computation.** With `emit_last=True`, only the final parsed statement emits, on every visit, including each output of a final `@`. Earlier results still update history, RAM and loop control. They consume no emission steps or output capacity and never enter `B`'s output history. A final NIL or marker gives no answer. A private definition can thus be quoted once, named by `x` and called repeatedly inside one answer. `y`, `z` and `H` reach older bindings. These are history references, not captured closures.

A tick visits a statement position (including end), expression, `@` iteration, emitted tree node, or copied cell of `N` or ordinary `B`. `U` charges the body evaluation and one pair per completed iteration. Dynamic pairs from `.`, `U`, `N`, and copies count, parsed trees and inherited RAM do not. At a tick a full output wins over exhausted steps. A failed allocation stops before creating the pair. Codes 0/1/2/3 mean halt/output/steps/memory. A cap returns the emitted prefix, even if it splits a tree. Filling T exactly counts as output stop on the next tick. Budgets are independent of source length and exclude parsing.

## 3. Packed rows and state lifetime

```python
from bytelisp_numba import pack_batch  # or from bytelisp
row, = pack_batch(["W0+R0,"], [7], T=16, turns=2,
                  buffers=[[b"\x02", b"\x03", b"\x04"]])
assert row["out"] == bytes([2, 2, 3, 5, 4, 4])
assert row["mask"] == bytes([0, 1, 0, 1, 0, 1])
assert row["ends"] == [2, 4, 6]
```

`pack_batch(programs, seeds, **options)` takes one source and seed per row and returns a list of row dicts. Defaults are `T=4095, cap=256, steps=65536, row_steps=1048576, pairs=65536, expose=True, mask_inputs=True, turns=1, prelude=None, buffers=None, indexed=False, emit_last=False, version="v5"`. T and row_steps are row budgets. Positive cap and steps and nonnegative pairs are per call, including the prelude. Each call gets min(steps, remaining row steps). Each attempted execution takes the next SplitMix64 output of the row seed stream as a fresh VM seed. No work is shared between rows.

4. **Row latent.** Supply one `prelude` program or one per row. With positive row capacity and budget, execute it once before the bodies using the first derived seed, fresh RAM, no buffer and all statements private. A supplied empty program still runs. Both comma and choice draws are private here. Charge its work, discard history and output, and snapshot only the 256 RAM slots, including any reachable trees. A capped initializer returns an empty row and its stop reason. Each trajectory starts from this same immutable snapshot. With no prelude, use empty RAM and spend no seed. The mathematical latent z need not equal the language's `z` history register.
5. **Trajectory.** `turns=K` groups consecutive attempts in K-tuples, allowing a final short group. A turn gets the preceding turn's RAM within the group, including writes completed before a cap. Cursor, RNG, evaluation stack, history, emitted bytes and budgets restart. Silent attempts count as turns. Only RAM survives. At K=1 episodes are independent given the row latent. The compiled arena copies prior nodes within a trajectory, so very long K can incur quadratic copying. Keep K and row_steps bounded.

**Packing policy.** With `buffers=None` use fresh random comma inputs until the row fills or the budget ends. Stop after four consecutive empty attempts at K=1, or immediately on a draw-free empty result there. For K>1 allow 4K consecutive empty attempts. With `buffers[row][attempt]` supply a finite sequence of buffers per row. Stop at schedule exhaustion, even for an empty schedule. In this mode skip silent attempts without the early-empty heuristic. Every attempt counts against the budget, even a discarded one.

For each nonempty answer, concatenate the public input then the output, delimiter-free. Public input is the successful comma trace in stream mode or the **whole supplied buffer once** in finite mode, so an index-only task exposes the problem in original order. `expose=False` omits public input. Never truncate public input. If it leaves no room for one output byte, stop before adding either part. Otherwise output may be truncated to fill T. Mask bytes are 1 for answers, 0 for inputs unless `mask_inputs=False`. No prelude bytes are packed.

`out` and `mask` are unpadded bytes. Lists `ends` (exclusive offsets), `n_inputs` (visible lengths) and `attempts` (zero-based invocation numbers excluding setup) align with retained episodes. Use divmod(attempt, K) for trajectory and turn. `stats` follows the shim's order of length, steps, max_depth, stop, pairs, episodes, inputs, outputs, halted, step_capped. Work totals, maximum depth and last stop include discarded attempts and setup. Halt and step-stop counts cover retained episodes only.

**Shim migration.** The old external `_episode_vm.py` checks the SHA of the original kernel source and will reject a changed kernel at import. Replace that shim import with `from bytelisp_numba import pack` for the stateless array call. It accepts the original positional arguments, empty table (all −1), empty arena, optional zero-width ends array, and a 10 × batch stats array. Only populated prefixes are written. The native implementation re-executes deterministic calls instead of caching a draw-free answer. It charges the same logical work. A comparison with the pinned shim and 9128c13 on 128 programs in three exposure/mask configurations matched all 384 rows, masks, ends and stats. The external repository is unchanged.

## 4. Worked source lengths

These are executable **upper bounds** on description length under fixed interfaces. No minimality is assumed. Each ASCII source byte costs one symbol. No trailing F is needed. Count the prelude once and the body once. Host flags, turn count, schedule, framing, seeds and data are side information. A prior over interfaces must charge for those choices separately, including a way to split setup from body. Under the requested weight 2^−|p| with length measured in symbols, saving d symbols multiplies the weight by 2^d. A uniform 32-way body code instead costs five bits per symbol before termination. The unchanged alphabet incurs no extra symbol cost.

| Space and calculation | v4.1 B | v5 B | Saved | v5 source or construction |
|---|---:|---:|---:|---|
| S10 recursive conditional grammar | 48 | 48 | 0 | `U^^^0,B^^0^^0!W0'?$.?<A$AxC0^0CA$N^^0A$!R0D$_H^0` |
| S11a four cumulative sums | 10 | 6 | 4 | `W0+R0,`, K=4 |
| S11b reverse | 13 | 11 | 2 | `B__UxB_-vx$` |
| S11c 4×4 north XOR west CA | 67 | 26 | 41 | `^^^^0UB__XB_-$x?=%$x00B_v$` |
| S11c grid DP | 47 | 30 | 17 | `^^^^0UB__W$+B_$+R-$x?=%$x00Rv$` |
| S11d swap two ASTs' operands and run both | 34 | 32 | 2 | `'.A$.ADD$.AD$_.!!x'-0,_!!x'-^0,_` |
| S11e length-prefixed checksum | 13 | 10 | 3 | `U,W0+R0,R0` |
| S11f four row-conditioned XOR answers | 15 | 10 | 5 | setup `W0C0^0` (6), body `X,R0` (4) |

The demo's `PAIRS` contains both sources for each row. The tests execute the old programs on a supplied stream to compare values. The legacy sums and latent examples simulate a fixed group in one call. They do not provide the new interleaved interface or resets. The original v4.1 REPL can also persist RAM with external orchestration. These comparisons are conditional on the stated protocols.

* **S10.** The first two statements draw three bytes with `U` then copy the first two via `B`. `!W0'…H^0` installs and calls a self-recursive rule on the original list. Against pivot `Ax`, smaller heads produce 0 or 1 and other heads produce one or two copies via `C` and `N`. `!R0D$` advances toward NIL. Three bytes yield four nested calls including the base case. On [4,2,5] with finite input and seed 1, the output is [4,2,5,4,2,4,4,0,5]. Ordinary v4.1 has the same grammar on random public commas.
* **S11a.** `,+x,+x,+x,` unrolls four steps. The six-byte update instead persists the running sum in slot zero for any K. The demo repeats [2,4,9,3] twice and obtains [2,6,15,18] twice.
* **S11b.** `A._U,W0.,R0R0` builds a reversed list from a length-prefixed stream. With finite input, indexed unfold and private setup, `x` holds length and each index is length − 1 − i. The demo also executes counting sort over all 256 keys (27 B), first-zero search with 255 for absence (23), palindrome (24), balanced one-type parentheses (43), binary regex `0*1*` (26), byte/count runs (30) and a restricted LZ encoder for even-sized inputs (58). It emits tag 1 to copy the previous two bytes or tag 0 and two literals. The parser tasks encode open as 0 and close as 1. In the regex, 0 and 1 denote bytes.
* **S11c.** Work row-major at width four, zero outside the north and west boundaries. The CA reads a frozen input and the DP writes each result, cell + north + west mod 256, to RAM. Both use finite input, private width and indexed unfold. v4.1 stages the CA input then scans it with `@0?<$*^^^^0^^^^0.^$AW$,_@0?<$*^^^^0^^^^0.^$XR-$^^^^0?=%$^^^^000Rv$_`. Its streaming DP is `@0?<$*^^^^0^^^^0.^$W$+,+R-$^^^^0?=%$^^^^000Rv$_`. The 33-byte graph example follows a successor array for at most n edges to test reachability of vertex n−1 from zero, assuming a nonempty array of valid vertex indices.
* **S11d.** Let S be `'.A$.ADD$.AD$_`. It rebuilds a binary application with the same head and exchanged arguments. v4.1 concatenates `.!!W0`, S, and `'-0,_!!R0'-^0,_`. Private setup instead stores S in history. Both `!x` calls see the same rule during one statement, then outer calls execute the rewritten code. Inputs 9 and 4 give 9−0 and 4−1. For longer lifetimes `W` and `R` already store callable trees. No new call opcode is necessary.
* **S11e.** v4.1 prefixes `A._` to hide an unfold. With private setup the unfold accumulates modulo 256 and only the final read emits. For a positive count n it can spend n iterations and n allocated cells before a one-byte answer. The explicit leading count remains part of both sources' input protocol.
* **S11f.** The old `!'U^^^^0X,$C0^0` binds one random bit for four draws. With the prelude, z is an equiprobable bit stored in slot zero for the entire row, and each episode returns x XOR z. Before observing a pair, the two predictions have equal mass. A single example fixes the posterior at z = x XOR y. Subsequent answers follow without re-sampling z. Seeds 0 and 1 demonstrate both rules on identical inputs. A noisy version can use `X,XR0C0C0^0` to flip with probability 1/4 per episode.

## 5. Mutation, composition and reachability

These behavioral classes overlap. A halting arithmetic echo is already in S9. Membership in S10 requires executed behavior, including actual eval depth. A quoted `!` alone establishes nothing.

The demo implements single-character mutations (insertion, substitution, deletion) over the ByteLisp body alphabet. For positive maximum M, uniformly choose among insertion if n < M, substitution and deletion if n > 0. Then choose one of n+1 gaps or n positions uniformly. Insert uniformly from 32 bytes or substitute uniformly from the 31 alternatives. With 0 < n < M a particular insertion event has probability 1/[3(n+1)32], a substitution 1/[3n31], and a deletion 1/[3n]. Different events can yield the same string. Empty parents force insertion and full parents exclude insertion. The edit graph is connected via deletion then insertion. That fact says little about accepted paths under selection.

**Executed path.** Seed 42 selects actual proposals until each named edit occurs. The last column uses public buffer [8,3].

| Move | Body | Answer |
|---|---|---|
| S2 start | `,x` | 8,8 |
| S3 insert `^` at 1 | `,^x` | 8,9 |
| Substitute `,` at 2 | `,^,` | 8,4 |
| S9 insert `+` at 0 | `+,^,` | 12 |
| Delete `^` at 2 | `+,,` | 11 |
| Wrap as quoted evaluation | `!'+,,_` | 11 |

The wrapper is a multi-edit construction. Append the complete S10 tree for a 54-byte program, tested with [8,3,4,2,5]. Append `UB__B_-vB__$` for an indexed reversed suffix (66 B). Splice the `X,R0` predictor around that suffix's indexed read, relocating its slot to 1 because the tree owns 0. Add the private seven-byte `W^0C0^0` prelude (77 B combined). The suffix is now tied across two stochastic episodes. The demo separately replays a crossover combining the `,x,:y,,x,x` prefix with the `-yx` substring of `,x,-yx,x,x`. The child `,x,:y,-yx` packs 12 episodes at cap 256, with 1,032 public and 3,063 answer bytes in T=4,095.

| Neighborhood | Local changes and ways to cross |
|---|---|
| S2 / S3 | Substitute `x` with `y` for delay. Insert `^` for a recurrence, or a binary head to consume two statements. Swap `+` for `X` to alter the law. |
| S4 / S5 | Prefix two expressions with `C` for private choice. Replace the coin with `?` plus a test and keep the alternatives. Swap `<` and `=` to change the partition. |
| S6 / S7 | Swap `U` and `N` for resampling versus sharing, `A` and `D` for projection. Change `H` to `R` and extend with a matching `W` to build a cache. `B` reuses emitted motifs. |
| S8 / S9 | Quote an expression and wrap it in `!`. Replace the quote by a slot read to call a saved rule. A second call inside its body gives nested depth. Deleting a loop marker can move a transducer from output stop to halt. |
| S10 | Combine a guarded recursive slot call, data-dependent test and lazy stochastic leaves. Edit a leaf, its repetition count or the recursive projection. Changing `D` to `A` can alter termination, so inspect the stop code. |
| S11a / f | Vary a RAM recurrence or splice in a predictor reading the initial table. Mutate setup and body as separate programs. A slot edit can decouple them. K and whether a prelude runs are host choices. |
| S11b / c | Change a `B` offset to NIL for input access in finite mode. Wrap a read in indexed `U`, change stride or boundary test, and introduce `W` plus neighbor reads for DP. |
| S11d / e | Quote a reusable rule in private history. Substitute a projection in the rewritten term, reuse the rule with multiple `!` calls, or append a final reduction to hide intermediate results in last-only mode. |

A second executed chain replaces the selector in `C0^0` with `?<,,`, wraps the classifier with `U^^0`, prefixes `W0`, appends `DR0`, then appends the nested reducer `!'!'+A$AD$R0_`. On [3,7,9,4] the two flags [0,1] become a count of 1. Switching on private setup exposes only that count.

Changing arity regroups the suffix. This enables jumps and also breaks useful fragments. Wrapping, concatenation and in-stream recombination can preserve complete expressions but are separate from one draw of mutate. A body edit cannot itself toggle execution flags. Compare mutations within a fixed protocol or explicitly budget a search over protocols.

**Measured neighborhood.** NumPy seed 20261218, 128 proposals from each of seven fixed parents (`,x`, `+,,`, tree, reverse, grid, checksum and predictor), body cap 96, VM seed 1, T=32, 512 steps, 128 pairs. Count distinct output byte strings including empty, and count hits with multiplicity. The deeper column requires a nonempty halt and at least two active eval levels.

| Protocol | Draws | Distinct programs | Distinct outputs | Nonempty halts | Deeper hits |
|---|---:|---:|---:|---:|---:|
| v4.1 | 896 | 624 | 84 | 579 | 46 |
| v5 defaults | 896 | 624 | 84 | 579 | 46 |
| v5 finite [4,2,5,1,3], indexed, last only | 896 | 624 | 69 | 574 | 14 |

The matched defaults are a compatibility control. The third run changes three variables, including the input. This sample shows fewer distinct answers and deep halts. It cannot establish an improvement in training or a general ranking of mutation policies. The directed path above establishes reachability under the named operations.

## 6. Reproduce

```sh
python -m pytest -q
python examples/frontier_v5_mutations.py
```

The suite compares the original recursive oracle, stack-based reference and compiled batch where applicable. It also checks 800 randomized traced programs and schedules, exact caps, EOF, RAM scope, hidden draws, finite algorithm oracles and the executable demo.
