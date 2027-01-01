# API reference

This page documents the public API exported from `quport.__all__` plus the most
commonly used lower-level helpers. It is intentionally descriptive rather than
auto-generated so it can explain validation, modeling assumptions, and how return
objects should be interpreted.

All public validators reject booleans where an integer or numeric value is expected.
This matters because Python treats `bool` as a subclass of `int`, but QuPort treats
boolean values as almost always accidental in numerical configuration.

## Package marker

QuPort ships `py.typed`, so type checkers can consume the package's inline type
annotations when it is installed from a built distribution. Public annotations are
therefore part of the developer-facing API and should not be weakened just to make
negative tests easier to write.

## Configuration and architecture

### `MultiQPUConfig`

```python
MultiQPUConfig(
    n_qpus=10,
    compute_qubits_per_qpu=8,
    comm_qubits_per_qpu=1,
    intra_topology="clique",
    inter_topology="switch",
    inter_degree=2,
    link_capacity=1,
    switch_parallel_links=1_000_000,
    switch_reconfig_delay=0.0,
    async_classical=True,
    async_overlap=0.5,
    grid_rows=None,
    grid_cols=None,
    basis_gates=("rz", "sx", "x", "cx"),
    optimization_level=3,
    layout_method="sabre",
    routing_method="sabre",
)
```

Primary architecture/transpiler configuration. Use `total_physical_qubits()` and
`capacity_per_qpu()` to derive aggregate sizes. The dataclass validates fields that
can be checked locally in `__post_init__`, while topology-specific validation occurs
when graph/coupling-map builders are invoked.
Hardware counts and physical or QPU indices require integer scalars that
support indexing, including NumPy integers.
JSON and YAML config round trips preserve exact integral switch
reconfiguration delays, including large floating-point values.

### `LatencyModel`

```python
LatencyModel(oneq=1.0, twoq=10.0, swap=30.0, epr_gen=200.0,
             classical_rtt=20.0, remote_gate_overhead=50.0,
             epr_success_prob=1.0)
```

Cost model used by mapping costs and schedule estimators. `estimate_latency(...)`
returns a finite non-negative scalar latency proxy. It uses the same component
calculation as `estimate_cost`, which also reports the local, remote, and depth
costs separately. Each component and the total round independently after the
calculation with integer operation counts. The depth penalty uses one tenth of
the two-qubit latency per unit of depth. Use consistent units for coefficients
within a study. Integer latency coefficients retain their value through the
cost calculation, including integers that cannot be represented exactly as floats.
The coarse, layered, and entanglement schedulers also retain exact integer
one-qubit, two-qubit, and SWAP durations through their gate-time calculations.

`epr_success_prob` is the heralded entanglement success probability per attempt, in
`(0, 1]`. `expected_epr_time(hops)` returns `hops * epr_gen / epr_success_prob`, the
expected time to distribute one pair across `hops` links. It rounds the final
duration to a float. The entanglement scheduler accumulates these distributions
before rounding the reported times. The default of `1.0` models a deterministic
link. The probability applies only to entanglement scheduling.

### `MultiQPUArchitecture`

```python
arch = MultiQPUArchitecture(cfg)
```

Builds physical and QPU-level topology from `MultiQPUConfig`.

Important methods:

- `qpu_of_phys(p) -> int`: map a physical qubit index to a QPU id; rejects out-of-range indices.
- `block_of_qpu(qpu_id) -> QPUBlock`: return compute and communication qubits for one QPU.
- `all_blocks() -> list[QPUBlock]`: return all QPU blocks in QPU-id order.
- `build_coupling_map() -> CouplingMap`: build full directed global coupling map.
- `build_intra_coupling_map(qpu_id) -> CouplingMap`: build local directed coupling map.
- `qpu_shortest_paths() -> QpuShortestPaths`: compute QPU-level shortest paths.

`QpuShortestPaths.path` and `path_edges` check recorded distances against the
available adjacency, including when an edit shortens a route or connects a
previously disconnected pair.
Schedulers accept custom shortest-path tables with NumPy integer distances.
Both scheduling and auditing use the links in those tables, including when
the distance-one pairs supply the adjacency.

`QPUBlock` has `compute` and `comm` lists. Those lists contain physical qubit indices,
not logical qubit indices.
For custom blocks, the QPU adjacency and physical coupling map include links
only where the topology's required communication ports exist at both endpoints.
Scheduling and aggregation use each custom block's available communication
ports by default, even when the nominal configuration has zero ports.

### `topology_metrics`

```python
from quport import MultiQPUConfig, topology_metrics
from quport.network import build_qpu_graph

metrics = topology_metrics(build_qpu_graph(MultiQPUConfig(inter_topology="ring")))
```

Computes validated inter-QPU graph diagnostics as a `TopologyMetrics` dataclass.
Fields include `n_qpus`, `edges`, `min_degree`, `max_degree`, `average_degree`,
`connected`, `components`, `diameter`, `average_shortest_path`, and
`unreachable_pairs`. Distances are calculated over reachable unordered QPU pairs;
`unreachable_pairs` makes disconnected or zero-port topologies explicit instead of
folding them into the average.

## Mapping pipeline

### `map_and_transpile`

```python
map_and_transpile(qc, cfg, latency=None, seed=None, strategy="balanced",
                  temporal_decay=None) -> MapResult
```

End-to-end global mapping flow:

1. validate circuit capacity and optional non-negative integer seed;
2. translate to configured basis gates;
3. partition logical qubits;
4. compute layout hints;
5. run Qiskit transpilation on the global coupling map;
6. compute metrics and cost.

When the initial placement puts a gate across disconnected coupling-map
components, global routing removes provably unreachable work inside stock
control flow before invoking Qiskit. It preserves the control structure and
reports reachable gates that still need a path between components.

Supported strategies: `balanced`, `cluster`, `ebit`, `tpccap`, `tpccap_sa`.

`temporal_decay` selects the interaction weighting for the topology-aware
strategies and applies to `tpccap`, `tpccap_sa`, and `ebit` alike, so a run isolates
the annealing rather than also changing the objective's inputs. Leaving it `None`
keeps the historical split, in which `tpccap` uses uniform counts while
`tpccap_sa` and `ebit` use a decay of `0.98`; that default is unchanged so existing
benchmark numbers do not move. See
[Partitioning strategies](concepts.md#partitioning-strategies) for why this
matters when interpreting benchmark output.

`MapResult` fields:

| Field | Meaning |
|---|---|
| `mapped_circuit` | routed Qiskit `QuantumCircuit` on the global coupling map |
| `cfg` | architecture config used for the run |
| `partition` | logical-qubit-to-QPU assignment |
| `partition_cut` | cut of `partition` under the interaction weights the strategy partitioned with: gate counts for `balanced` and `cluster`, time-decayed weights for `tpccap_sa` and `ebit` (and for `tpccap` when `temporal_decay` is given), so it does not compare across strategies; `-1.0` for `transpile_baseline`, which has no partition |
| `strategy` | partitioning strategy name |
| `partition_diagnostics` | topology-aware diagnostics when available |
| `mapping_time_s` | partition/layout-hint time |
| `transpile_time_s` | Qiskit transpilation time |
| `metrics` | `CircuitMetrics` for the mapped circuit |
| `cost` | `CostBreakdown` estimated from metrics and latency model |

Important edge cases:

- If `qc.num_qubits > cfg.total_physical_qubits()`, `ValueError` is raised.
- If `seed` is provided, it must be a non-negative integer and not a boolean.
- Unknown strategies are rejected before layout/transpilation.

### `benchmark_random_circuits`

```python
benchmark_random_circuits(cfg, n_logical, depth, trials, seed=0,
                          latency=None, out_csv=None,
                          strategies=("baseline", "balanced", "tpccap"))
```

Runs random-circuit benchmarks and optionally writes a numeric-friendly CSV.
Strategies may include `baseline`, `balanced`, `cluster`, `ebit`, `tpccap`, and `tpccap_sa`.
The returned rows include trial, seed, method id, strategy, SWAPs, remote-2Q count,
depth, size, costs, and timing columns.

Validation highlights:

- `n_logical`, `depth`, `trials`, and `seed` must be non-negative integers.
- `strategies` must be a non-string sequence of strings.
- Duplicate and unknown strategies are rejected.
- Zero trials are allowed and still write a header when `out_csv` is provided.

### `sweep_topologies`

```python
sweep_topologies(n_logical, depth, trials, seed, out_csv,
                 intra_topologies=("clique", "line", "ring"),
                 inter_topologies=("switch", "ring", "degree_d", "clos"),
                 comm_ports=(1, 2), compute_per_qpu=8,
                 n_qpus=10, inter_degree=2,
                 strategies=("baseline", "balanced", "tpccap"))
```

Sweeps topology and communication-port settings and writes a summary CSV with mean
SWAPs, remote 2Q operations, depth, cost, and transpilation time, plus the median
cost, which is skewed enough across random circuits to need both. Configurations
whose physical capacity cannot fit `n_logical` are skipped.

## Distributed compilation

### `compile_distributed`

```python
compile_distributed(qc, cfg, latency=None, seed=None,
                    strategy="tpccap_sa", temporal_decay=0.98) -> DistributedCompileResult
```

Distributed compilation flow that preserves cross-QPU operations as explicit remote
events. The optional seed is validated as a non-negative integer before Qiskit calls.
Supported strategies: `balanced`, `cluster`, `ebit`, `tpccap`, `tpccap_sa`.
Communication-port placement includes the operand links used to gather
top-level control-flow blocks on one QPU.

The `temporal_decay` argument is used for topology-aware strategies. It must be in
`(0, 1]` when applicable. Values closer to `1` behave more like uniform interaction
weights; smaller values emphasize earlier two-qubit interactions more strongly.

Global and per-QPU routing support `break_loop` and `continue_loop`. Any
routing swaps within a loop body restore the wire order before an early exit can
skip the rest of the body. Compilation orders each exit against the operations
and classical writes in its nearest loop. It gives a shadowing branch-local
variable a fresh name when the exit needs to capture the outer variable.
If the local variable also serves as a nested typed loop index, the loop keeps
its original binding. Optimized routing keeps the typed loop's input binding
intact when some of the loop's qubits are idle.
Compilation preserves delays on their routed wires, including durations that
refer to declared stretches. It also preserves integer-tick expressions and
positive subnormal durations that the SDK's unit conversion would round.
Uncalibrated compilation preserves the label and authored unit of delays
whose durations it can verify.
Zero delays keep their authored duration and unit alongside delays in a
different clock unit. Exact cancellation can eliminate one clock's terms
across successive additions and subtractions in a constant delay expression.
Combining nonzero device ticks and SI delays in one scope still requires a
calibrated clock, including in a nested scope or one with a stretch. A single
delay expression also needs calibration when both clock components remain nonzero.
Compilation rejects nonfinite literals, provably negative durations, and
provably zero divisors in delays and boxes, including a zero duration used
as the divisor of a ratio between durations.
These checks also apply when a calibrated target supplies the clock. Constant
grouped and scaled mixed-clock durations inside delays and boxes are checked
using the target's whole-tick rounding. A duration that resolves to a negative
number of ticks is rejected even if intermediate rounding hides its sign.
When a nonzero divisor rounds to zero in binary64 or an intermediate result
overflows, compilation uses exact arithmetic to establish the duration, using
the target's clock when needed.
A provably zero duration divided by a known nonzero duration in a different
clock needs no calibration. The resulting zero delay adds no schedule time.
Negating a mixed-clock sum preserves both of its clock components for
cancellation before timing conversion.
When the native timing pass cannot evaluate a constant typed expression,
calibrated compilation converts its exact duration directly to whole ticks.
Recovered top-level delays round once using the effective clock supplied by the
target, an explicit `dt`, or the backend.
Calibrated top-level delays beyond binary64's consecutive integer range round
directly to signed device ticks to preserve the exact tick count.
Timed boxes preserve exact wide tick counts through routing, including when
calibration recovers their duration from a typed expression.
OpenQASM reload recovers the written integer when parser rounding would move a
valid device-tick literal out of that range.
In timing expressions, an unsigned cast of a floating-point value truncates
toward zero when the result fits. A Boolean cast tests for a nonzero value.
Bitwise operations preserve the exact unsigned value when binary64 arithmetic
fails before the cast.
OpenQASM export preserves the exact result when it can express the duration as
a literal or equivalent arithmetic.
In a duration expression, a Boolean operand that is decisive under both
exact and rounded evaluation short-circuits `&&` and `||`. Divisors in an
unevaluated branch do not affect the duration.
Without a calibrated clock, an unbound SI delay retains its authored unit for
later parameter binding. Compilation preserves a constant SI delay expression
when rounding intermediate results would change the final duration.
OpenQASM import still depends on the syntax supported by the installed Qiskit
parser.

Classical registers retain their source names through layout and routing.
When a classical register is named `q`, QuPort gives the physical quantum
register a distinct name. This also applies to registers referenced inside
control-flow blocks. Inlining a custom instruction also retains captures of
the caller's existing variables and stretches. Classical aliases created
during inlining keep operand order and receive fresh names when needed.

With the optional OpenQASM 3 parser installed, CLI import supports comparisons,
Boolean predicates, and explicit unsigned casts involving loop indices declared
as `uint[width]`.
Declarations such as `input bool enabled;` and `input uint[3] mode;` load as
runtime variables. A `float[64]` input used by a supported classical comparison,
initializer, or assignment also loads as a runtime variable. Local `float[64]`
declarations and assignments retain their typed expressions, including nested
casts. Nested scopes capture runtime inputs. Float and angle inputs used only
as gate arguments remain bindable gate parameters.
When the SDK uses a parameter for an unused unsigned index, its verified width
survives compilation and export to OpenQASM and the bundle manifest. Reassembly
checks the recorded width and iteration values against the imported declaration.
The loader accepts Boolean literals and casts, whole-register truth tests, and typed
bitwise operations, shifts, and unsigned arithmetic in classical predicates.
A nonnegative comparison literal can widen a standalone unsigned variable or
whole bit register for the comparison. Bit views and sized loop indices use
their declared widths for implicit comparisons. The loader preserves large
integer literals in unsigned expressions and signed comparisons. Quoted
bitstrings retain their declared width and exact bits through stores, indexing,
and comparisons, including values wider than 64 bits.
One-bit values read from integers can be compared with `bit[1]` registers,
literals, and expressions of the same width.
Export and remote manifests record legacy bit-register equality values as exact
integers.
Direct assignments to declared bits, bit registers, and writable indexed bits
retain their value types and control-flow scopes on export and reload.
A final constant index into nested register views writes the original bit
selected by those views, including when the view reverses or reorders bits.
Global `bit` and `bit[n]` declarations can initialize their values with the
same expressions supported in later assignments. Explicit casts to these types
preserve the bit pattern of supported inputs. Measurement pairs a scalar qubit
with a scalar bit, or pairs qubit and bit arrays of equal width in order.
The loader treats `0` and `1` as scalar bit values in assignments and lowers
compound bitwise and shift assignments to a single typed store.
Bitwise expressions accept `0` and `1` on either side of a scalar bit operand.
One-bit `bit[1]` registers support `&`, `|`, and `^` with indexed integer
reads in both direct expressions and compound assignments.
Ordered comparisons of individual bits use one-bit unsigned values.
Shifts of scalar bits use one-bit unsigned arithmetic in both ordinary
expressions and compound assignments.
Writable standalone unsigned variables also support `+=`, `-=`, `*=`, and `/=`
as single typed stores. Negation of a compound unsigned expression wraps at
the operand's width before the result is stored. Division promotes the operands
before computing the quotient. A narrower destination can receive the result
when the unsigned numerator's type guarantees the quotient fits. A constant
right shift can likewise narrow its result when the shift guarantees that it fits.
The loader also preserves standalone `bool` and explicitly sized `uint` declarations
and their assignments in the declaring scope. Declared stretches can be used in
supported delay and box duration expressions. Export preserves a box's stretch
expression when the SDK leaves its unit unspecified.
If a declaration shadows a name already captured by the current block, the
loader gives the new declaration a fresh internal name and preserves the
binding of each earlier reference. Export also protects uses of outer wires
and input parameters from declarations brought to the start of a block.
Export and bundle reassembly preserve explicitly widened unsigned operands in
arithmetic, comparisons, bitwise operations, Boolean expressions, and shifts,
including nested expressions. Value expressions retain implicit conversions
when their width or Boolean type affects the result.
For `int[width]` and `uint[width]` loop declarations, the loader checks that
every value the loop reaches fits the declared type, including when the body
does not read the index.
An in-range literal index can select a bit from a typed unsigned expression.
A bit read from a constant unsigned expression can supply a wire selector or
a gate modifier count when cast to an integer. The bit and its index must be
provable at compile time.
Bit reads and slices of a signed constant expression use its evaluated
two's-complement representation. Read indices can be runtime unsigned values.
A bit read from an integer variable or expression can initialize or be assigned
to a one-bit `bit[1]` register, including when the index is evaluated at runtime.
Widened indexed reads and switch selectors keep their declared widths when
those widths affect the read or the type of the selector.
Equality and inequality preserve inclusive classical bit slices in compound
predicates and switch targets, including slices written in descending order.
A discrete bit selection uses the written order in predicates and switch
targets, including when it reads the same source bit more than once.
A constant index into a reordered slice reads just its selected source bit.
A lossless unsigned cast of a constant index also reads only the selected bit.
A runtime index into a slice or a discrete selection of distinct classical bits
can serve as a single-bit assignment target. It uses the selection's written order.
A static slice or discrete selection of distinct classical bits can also receive
an equal-width bit array with `=`, `&=`, `|=`, or `^=`. It also supports `<<=`
and `>>=` with an unsigned shift count. Each update uses one store. Overlapping
reads use the original values, and writes follow the selected destination order.
These assignments can also update a static selection of distinct bits in an
unsigned variable. The single store preserves the unselected bits of the word.
An alias declared with `let` can name a single classical bit selected by a
constant index, including from a reordered view. Measurements and controls
through the alias use that bit in its original register.
Measurement targets and classical views also accept fixed indices and range
endpoints written as sized integer casts, such as `c[uint[2](2)]`.
Wire selectors, static loop values, and control counts accept provable untyped
integer quotients, remainders, and bounded nonnegative powers.
An index may add, subtract, multiply, divide, or take the remainder of sized
signed constants. Integer division truncates toward zero, and the remainder
uses that quotient. Both require a nonzero divisor. For sized signed operands,
every intermediate result, including the quotient, must fit the wider width.
Remainder also supports explicitly sized unsigned constant operands. Its result
keeps the wider operand's width, and the divisor must be nonzero.
Sized constant integers also support bounded nonnegative powers. An unsigned
result wraps at the wider operand's width. A signed result must fit that width.
Constant signed negation also requires its result to fit. Gates, resets, and
explicit barrier operands must select at least one qubit. An operandless barrier applies
to its current scope. A measurement between two empty views adds no operations.
A runtime index over a supported unsigned view uses the view's declared order.
Boolean casts test signed views for a nonzero value. A same-width unsigned cast
of a signed view preserves its bit pattern and bit order.
Casting a Boolean to a signed type yields zero or one when the value fits.
Casting an unsigned integer to a wider signed type preserves its value.
Widening a signed value preserves its sign. A repeated same-width signed cast
keeps the selected bits and their order.
Comparing signed operands of different widths sign-extends the narrower
operand to the wider type.
A signed one-bit cast such as `int[1](c[2])` reads a set bit as `-1` in
comparisons and switch cases.
Indexing into a sized signed value reads its bit pattern. A fixed index into
a reordered view preserves the corresponding source-bit access.
Nested casts and assignment values retain the width of each read. Assignment
targets retain their writable register or bit form.
It loads direct switches on Boolean and unsigned expressions and reloads
exported switches, including grouped labels and default branches. A switch can
read an unsigned loop index or a register bit indexed by it. QuPort exports wide
selectors and unsigned literal selectors through a temporary of the original
width. Constant classical-register indices refer to the selected bit in both
selector and access checks.
Negative indices on a fixed-width unsigned expression count from the end of
that expression's declared width.
Signed constant indices use the same relative addressing. A dynamic signed
index is supported when its full declared range fits the selected register
or expression.
A direct switch on a same-width signed cast uses the source bits and
two's-complement encodings of its case labels. Constant casts in selectors
and case labels preserve the declared width and the bit pattern of same-width
signed and unsigned conversions.
Conditions comparing same-width signed casts of bit views use signed
two's-complement order. Fitting signed integer constants can also appear in
those comparisons.
Register aliases created by `let` and direct ranged wire operands preserve
the direction of inclusive ranges, including relative endpoints. Equality and
inequality conditions on bare ranged bit views read the bits in that order.
Signed, unsigned, and Boolean casts of inline bit views preserve the
selection order and record the selected bits as their classical reads.
Views of sized unsigned expressions take that order from the declared width
of the expression, including after arithmetic on the value.
Bitstring literals keep their declared width when used in complements, shifts,
and indexed reads in compound conditions.
Literal bitwise AND, OR, and XOR indices with matching operand widths record
the selected bit as the dependency. The same applies to unsigned complements,
shifts, fixed-width arithmetic, literal comparisons, and Boolean logic that
resolve to a constant index.
Each index belongs to its loop and its nested scopes. A local alias can shadow
a loop index while sibling and enclosing scopes keep their existing bindings.
When Qiskit cannot represent a typed loop index or a required outer capture,
QuPort keeps the original range or discrete iteration set in a legacy `for`
loop. A typed local holds the authored index value during each iteration. The
private cursor belongs to the enclosing scope and advances before the authored
body so `break` and `continue` keep their usual behavior. Export can show the
local declaration and cursor operations. On SDKs that can store the iteration
set, the cursor and step preserve exact values wider than 64 bits.
A range with one iteration keeps its original stride and uses its sole index
directly, without advancing a cursor.
The QASM loader also keeps small additive offsets to symbolic global phases
and tiny numeric phases that Qiskit can round away, including when the
importer adds a dummy parameter reference. Consecutive numeric phase
statements retain corrections when wrapping or adding their binary64 angles
would otherwise erase part of the sum. When a scope has symbolic and numeric
phase statements, QuPort can accumulate their numeric terms separately while
preserving the grouping of symbolic terms during later binding. Large finite
scalar angles retain their unwrapped values through export and reload.
Canceled uses of named turn constants, such as `pi - pi`, leave the treatment
of the surrounding scalar phase unchanged.
Unary negation and possible loop exits preserve separately represented
symbolic phase offsets.
Custom gate formals and caller inputs with the same name bind in their own
lexical scopes when the gate applies a scalar phase.
Independently authored symbolic phases stay separate through parameter binding,
including in nested custom gates with their own numeric or symbolic phase
headers.
Stacks of positive controls, negative controls, and inverses preserve the
selected control state for these phases.
If numeric powers produce a final scalar angle too large for a single
binary64 value, the loader reduces it at high precision before conversion.
OpenQASM export writes symbolic phase coefficients with enough digits to
recover their binary64 values, uses real literals for oversized integer
spellings of those values, and preserves grouping for supported arithmetic,
including inside supported unary functions.
Exported ordinary gate calls with supported unary functions or powers carry
a comment so the QuPort loader can restore their argument expressions. This
also applies to calls inside custom gate definitions and control-flow bodies.
Bundle replay recognizes equivalent function names used by different Qiskit
versions, such as `Abs` and `abs`.
Export writes binary64 gate coefficients as real literals when Qiskit spells
them as integers outside its supported integer range.
Export also annotates symbolic `gphase` statements so the loader can restore
how circuit phases and explicit scalar gates respond to later parameter
binding. On legacy Qiskit, the loader
substitutes a custom gate's arguments together in supported symbolic phases
to preserve grouping, including bases raised to supported real literal powers
and finite positive literal bases raised to supported symbolic powers. It
also preserves grouped phases divided by finite nonzero literals.
When Qiskit shares gate objects across bindings in a control-flow block,
QuPort uses the instruction's stored operands for supported phase and
controlled rotation gates, including blocks inside authored definitions and
definitions wrapped in a single gate annotation.
This preserves the angles of the symbolic circuit
and of each bound copy during export, compilation, splitting, reassembly, and
tele-gate construction. Binding a circuit returned by splitting, reassembly,
or tele-gate construction leaves the input circuit's symbolic bodies intact.
An inconsistent authored gate definition can require a fresh copy of the
circuit from before binding.
Supported symbolic quotients and powers retain their grouping. Quotients
also preserve supported denominator constraints.
OpenQASM export keeps the sign of literal power bases, including signed zero.
When a legacy loop index is multiplied directly by an integer-valued float,
export keeps its floating-point spelling so large indices retain the authored
rounding. Live replay of a flat legacy loop with a single literal multiplier
checks both the multiplier's value and whether it was written as an integer
or a float.
For supported phases, export can recover grouping and exact coefficients
from the phase snapshot after a caller edits a substitution map.
Gate calls bind arguments in declaration order. A formal parameter can share
its name with an input or an enclosing gate's parameter because they occupy
separate scopes.
Other OpenQASM readers can parse the
phase statements as usual. The QuPort loader supports powers, trigonometric
functions, exponentials, and logarithms in scalar `gphase` arguments.
An unmarked `gphase(theta)` at program scope retains the supplied input angle
when it is bound. The loader can recover additive offsets that would otherwise
round away when added to an exact named full turn.
Bare inverse and power modifiers on scalar phases follow OpenQASM phase semantics.
Numeric modifiers retain correction terms when the powered angle requires
more than one binary64 value. Chained modifiers preserve the precision of
intermediate fractional angles that later powers amplify. Supported rational
multiples of named turns use their exact value at principal branch cuts.
Integer power stacks that exceed the binary64 coefficient range can retain
their factors for an unscaled symbolic input. OpenQASM export writes the
stack back out, and binding applies the exact scale to the supplied angle.
Export preserves these factors through nested zero-wire gate definitions and
reload restores them at the written position in a control-flow body.
Distributed control-flow records can retain the exact scale and scoped input
of an unbound deferred phase.
For a supported scalar phase, one input multiplied by integer-valued constants
retains its exact scale until binding when the scale's magnitude exceeds
`2**53`, even when the scale is finite in binary64.
Explicitly controlled phases can also defer the scale. Export and reload
preserve the control state, and binding applies the phase only to that state.
When the SDK can lose a scale on binding, supported phases also defer smaller
non-unit integer scales. A direct product with a fractional literal or a
quotient with a nonzero literal is evaluated in binary64 after binding the
input and before applying exact integer powers. Export preserves chains of
products and quotients that round each operation in its authored order.
Supported chains can include an oversized integer multiplier when binary64
represents that integer exactly.
If Qiskit rejects such a quotient while resolving a symbolic expression, the
loader can recover the quotient and keep top-level numeric offsets as separate
phases. Integer powers apply to the quotient and to each offset.
The compiler can apply an unscaled or doubled input phase or a signed
power-of-two attenuation before binding. It can also double a rounded
power-of-two attenuation by emitting that angle twice. This lowering uses
`p`, `u`, or `u3` for one or two controls and also requires `cx` for two.
Two successive signed halvings can compile before binding as a single division
by four. This works for scalar phases, one control in `p`, `u`, or `u3`, and
two closed controls with native `cp`.
With three to six controls, the compiler can
use parity rotations to avoid fixed-angle gates when lowering a bare symbolic
phase. Small bound phases in this width range can also use parity rotations
when the target basis can represent all their component angles exactly.
Other deferred phases require binding before basis translation.
A finite scale can also be deferred for supported trigonometric, exponential,
logarithmic, and square-root functions applied directly to one input.
One real input attenuated by a literal power of two can also defer its scale,
either directly or through one of these functions. This includes signed
power-of-two divisors and reciprocals. For a square root, binding rounds the
attenuation before taking the root. It can also preserve a square-root quotient
with an exactly representable finite nonzero literal divisor.
An overflowing scale on a compound symbolic expression produces an import
diagnostic. Finite scales on other compound expressions use Qiskit's symbolic
evaluation. OpenQASM controls apply the deferred scalar phases from a plain
custom gate only on the selected control state. For a plain gate that already
contains deferred wired phases, outer controls combine with the existing
control states in operand order.
A fractional power of an unbound phase requires its value before import can
determine the principal phase.
When Qiskit would round away those offsets, QuPort keeps them as separate
scalar instructions during compilation. This covers top-level phases, phases
in unconditional plain gate definitions, and phases in branches and loop
bodies. Phases after a possible `break` or `continue` stay on the side of the
exit where they originally execute. Compilation sums explicit numeric offsets
within each such segment and preserves phases introduced by gate decomposition.
Compilation reports an error if routing changes the order of the exits or moves
a protected gate across one. Basis translation also preserves the phase of an
annotated gate, including phases that become relative when the gate is controlled.
It preserves the principal branch when evaluating negative or sequential
fractional powers of a bound gate before synthesizing controls.
Basis translation preserves supported subnormal rotations when the component
angles are representable. Routing preserves those angles in native basis
gates through optimization.
For a bound zero-qubit phase or scalar matrix, the compiler and verifier apply
inverse and power modifiers to the scalar angle first. Basis translation then
places the result on the designated control state.
For a bound zero-qubit definition made of scalar phases, they sum the angles
before applying modifiers, preserving small terms between canceling phases.
For integer powers of bound one-angle rotations, supported Hamiltonians, and
supported Pauli matrix exponentials, it scales the exact angle products before
reducing and rounding them.
At large scales, it also evaluates ordered fractional and integer powers on
their eigenphases, applying each principal branch before rounding the result.
The scale check includes the generator coefficients, duration, and powers.
This includes Pauli matrix exponentials whose generator has at most two
distinct eigenvalues, such as one anticommuting sum plus a scalar or one
tensor product of projectors plus a scalar. A Pauli word restricted to a
projector subspace has two eigenphases on that subspace and the scalar
eigenphase elsewhere. The compiler and verifier can apply ordered powers
to all three phases before synthesis. For a controlled evolution, they
restrict each resulting rotation to its active control state.
Basis translation preserves the unitary on arbitrary input states, including
nonzero data wires next to a multi-controlled gate.
When a custom annotation supplies a bound matrix, basis translation validates
its width and unitarity and compiles that matrix.
An annotation that inherits Qiskit's matrix method uses the effective matrix
of its base gate, including inside control-flow blocks.
The same control treatment applies to integer powers of commuting projector
products and accompanying Pauli sums with an exact product synthesis.
For terms with a common local Pauli basis, the compiler can power their
joint spectrum over up to six active wires. For commuting Pauli sums, a
Clifford basis can reduce the joint spectrum to at most six independent
parity axes across a wider set of active wires. When several
commuting components each contain mutually anticommuting terms, the
compiler first rotates each component to a single Pauli axis. Compatible
projector terms can share that joint spectrum with the rotated Pauli terms.
Each eligible projector term expands over at most six projector factors before
the joint basis is reduced to independent parity axes.
Terms can share their common projector factors, allowing the compiler and
verifier to solve the remaining Pauli spectrum on the common support.
Compatible companion Pauli terms can contribute to the inside and outside
spectra in the same reduced basis before their phase difference is rounded.
For up to six compatible projector products, the compiler and verifier can
also compute the phases on their intersections directly across wider supports.
Integral powers of native Hadamard and Fourier gates use their exact
periods before adding controls.
Integral powers of binary linear gates with phase-free CX and SWAP
definitions use the binary map directly in compilation and verification.
For Pauli Hamiltonians with a supported conserved symmetry, the same ordered
powers are applied to the eigenphases within each symmetry sector, including
contributions from compatible commuting projectors.
Controlled integer powers can synthesize the rotations within each such
sector directly, preserving the scalar phase difference between sectors.
For a controlled single-component Pauli evolution, the computed scalar and
pivot phases apply directly on the joint control state. The same treatment
applies to ordinary, inverse, and integer-powered controlled Pauli products
with an exact sparse synthesis.
For built-in Lie–Trotter and Suzuki–Trotter synthesis, basis translation also
reduces large finite angles before decomposing each Pauli rotation. It keeps
the synthesis algorithm's order and step count. For large atoms, QuPort
multiplies the coefficients, duration, and Qiskit step weights exactly before
rounding the reduced rotation. For large, bound angles and commuting Pauli
terms, built-in matrix-exponential synthesis reduces each coefficient-times-
duration product before rounding its rotation angle. When each nonidentity
term acts on one qubit, a large, bound matrix exponential uses a closed-form
Pauli exponential for each qubit. This covers noncommuting terms and
single-qubit projectors. The compiler computes each rotation norm before
rounding the reduced angles to binary64. It also uses this path for ordinary
values on Qiskit releases that lack a dense matrix conversion for local
`SparseObservable` input. The compiler checks projector axes and Pauli parity
to identify commuting sparse projector products. It can separate those terms
from a Pauli sum that admits an exact synthesis and commutes with every
projector term. Projectors on one conserved wire can also select distinct
solvable Pauli sums in the two sectors. A large, bound diagonal `HamiltonianGate`
with its native definition reduces each eigenvalue-duration product before synthesis.
For a one-qubit Hermitian `HamiltonianGate`, the compiler and verifier can
also use its exact scalar and Pauli coefficients to reduce large angles.
The compiler and verifier apply the same reduction to independent two-state
blocks of a larger Hamiltonian, including blocks with nonadjacent basis indices.
Each block's eigenphases also support ordered integer and fractional powers.
When a sparse term has a single projector factor, a fallback can expand it
into two Pauli terms and try the exact Pauli solvers.
A group of pairwise anticommuting Pauli terms can be conjugated to a single
Pauli rotation with the same angle reduction. When such groups commute,
the compiler multiplies their exact evolutions. If both eigenspaces of a
conserved Pauli admit these products, the compiler synthesizes their evolutions
separately and preserves their relative phase. It checks single-qubit Paulis
and multi-qubit symmetries formed from products of terms in the generator.
Large bound angles in standard rotation and phase gates are reduced before
basis translation. Built-in QDrift can balance very small or large weights
against the evolution time while keeping its sampling settings. It preserves
a representable single-sample rotation when the positive sample count
underflows and emits no rotations for an exactly zero evolution.

On Qiskit 2.0.0–2.0.2, SABRE can fail while rebuilding control-flow blocks with
nested classical variables. QuPort reports that case as a routing diagnostic.
Qiskit 2.0.3 fixes the scope-handling error.

`DistributedCompileResult` fields:

| Field | Meaning |
|---|---|
| `physical_circuit` | basis-translated, physically laid-out circuit without global routing |
| `basis_circuit` | the circuit after basis translation, before layout: what `partition` and `packets` are indexed by |
| `cfg` | architecture config |
| `strategy` | partitioning strategy |
| `partition` | logical-qubit-to-QPU assignment |
| `partition_cut` | cut of `partition` under the interaction weights the strategy partitioned with: gate counts for `balanced` and `cluster`, time-decayed weights (a decay of 0.98 by default) for `tpccap`, `tpccap_sa` and `ebit`, each with the links that tie a top-level control-flow block's operands together (`block_operands=True`), so it does not compare across strategies |
| `partition_diagnostics` | topology-aware partition diagnostics when available |
| `anneal_diagnostics` | simulated annealing diagnostics for `tpccap_sa` and `ebit` |
| `program` | `DistributedProgram` containing local circuits and remote ops |
| `local_routed` | per-QPU locally routed circuits |
| `routed_remote_ops` | remote-op manifest re-expressed in `local_routed`'s labelling |
| `global_metrics` | metrics on the physical, not globally routed, circuit |
| `local_metrics` | per-QPU operation counts after local routing |
| `schedule` | topology-aware schedule summary |
| `schedule_plan` | detailed layer/round schedule trace |
| `packets` | distributable packets of the basis-translated circuit |
| `ebits` | `EbitReport` for the chosen partition, with unlimited ports |
| `aggregation` | `AggregationPlan` of EPR blocks under the real comm-port budget |
| `entanglement_schedule` | `EntanglementScheduleSummary` for that plan |
| `mapping_time_s` | partition/layout time |
| `local_transpile_time_s` | local per-QPU transpilation time |

### `split_into_qpus`

```python
split_into_qpus(mapped, arch) -> DistributedProgram
```

```python
remap_remote_ops_to_routed(remote_ops, local_routed) -> list[RemoteOp]
```

Each `RemoteOp` also carries `qpu0_marker` and `qpu1_marker`: the position of
its synchronization barrier among all barriers of that QPU's program, counting
from zero. Emitted QASM carries no labels, and routing can reorder barriers that
sit on disjoint qubits, so these are what let a consumer pair a manifest entry
with the right barrier.

Re-expresses a manifest in the labelling of routed local programs. Routing
permutes qubits inside a QPU unless the intra-QPU topology is a clique, so a
manifest recorded before routing points at the wrong qubits afterwards. The
routed circuits carry the answer: `split_into_qpus` labels each synchronization
barrier with the operation it marks, and the transpiler remaps those barriers
along with everything else. `compile_distributed` applies this automatically and
returns the result as `routed_remote_ops`.

Splits a mapped physical circuit into per-QPU local circuits and ordered remote
operation metadata. Local one-qubit and intra-QPU two-qubit operations are appended
to the owning QPU circuit. Cross-QPU operations become `RemoteOp` entries and
barriers are inserted on involved local circuits to mark synchronization points.

A zero-qubit barrier becomes a barrier on every local circuit. Any other operation
that acts on no qubit goes to QPU 0's circuit only, so it still runs once, as
does the circuit's global phase.
Multi-qubit operations that span multiple QPUs are conservatively represented as
remote composite operations.

### `DistributedProgram`

```python
DistributedProgram(local_circuits: dict[int, QuantumCircuit],
                   remote_ops: list[RemoteOp])
```

Methods:

- `remote_ops_payload() -> list[dict[str, Any]]`: JSON-safe remote-operation payload.

The local circuits currently use the full physical register for clarity. Downstream
consumers may shrink circuits if their execution environment prefers per-QPU local
registers only.

### `RemoteOp`

```python
RemoteOp(name, q0_phys, q1_phys, qpu0, qpu1, params, clbits, index,
         qpu0_marker=None, qpu1_marker=None, operands=(), markers=(),
         control=None, source_operands=(), index_without_phases=None,
         definition_sha256=None, qasm_input_aliases=None, unitary_body_sha256=None)
```

Represents one remote operation placeholder. `to_dict()` validates fields and
returns a deterministic JSON-safe representation. Non-finite floats, complex values,
bytes, sets, mappings, and nested sequences in parameters are encoded safely for JSON.

Field meanings:

- `name`: source operation name, such as `cx`;
- `q0_phys`, `q1_phys`: physical qubit indices involved in the remote operation;
- `qpu0`, `qpu1`: owning QPUs for those physical qubits;
- `params`: operation parameters converted through JSON-safe encoding;
  A verified standalone native unitary on two through six qubits stores its
  matrix as rows of complex values in the JSON record. The ordered `operands`
  give its width. Legacy records without `operands` use two qubits.
- `clbits`: classical bit indices associated with the source instruction;
- `index`: source instruction index in the physical circuit;
- `index_without_phases` gives the source index with explicit scalar gates
  skipped when the source has explicit scalar gates or a symbolic global
  phase. Reassembly uses it when OpenQASM import changes how those phases are
  represented.
- `definition_sha256` verifies a supported custom gate definition or two-wire
  phase, including a native `cp` with an open control. Supported custom gates
  include fully bound definitions and some authored symbolic definitions.
  For those phases, the digest covers the selected control state and a scoped
  angle with verifiable evaluation order.
  For a supported standalone native unitary, the digest covers the stored
  matrix and the portable OpenQASM gate body.
  A verified definition also allows the gate name to use its OpenQASM export
  spelling after reload. Finite closed arguments retain their numeric values
  in the JSON record and the OpenQASM call.
  Older digests of compound affine angles can omit evaluation order. A
  generated wrapper needs a supported angle shape to use its renamed gate
  during replay.
  On Qiskit versions that lose a scale when binding a tiny input, reassembly
  defers a verified single literal product until the input is bound. This
  preserves the legacy binary64 multiplication. Bind those inputs before
  compiling the reassembled circuit when the target basis needs the numeric
  angle.
- `unitary_body_sha256` records the portable gate body digest for a verified
  standalone native unitary. Together with `definition_sha256`, it lets replay
  verify the exact stored matrix across Qiskit versions. Replay from OpenQASM
  also verifies the imported gate body independently.
- `qasm_input_aliases` records the source and exported input names for a remote
  gate whose symbolic arguments use renamed inputs. Reassembly checks the
  names before comparing the complete parameter expressions. A validated
  remote alias can also reconnect the same input from an independently exported
  local program. When a gate argument reduces exactly to a literal or one
  parameter, the manifest keeps the value or name that OpenQASM writes.
  Symbolic arguments retain only the input aliases that appear in the emitted
  expression. For a partially bound gate, verified aliases restore the source
  input order used to record its gate definition.
- `qpu0_marker`, `qpu1_marker`: position of the operation's synchronization
  barrier among all barriers of each QPU's program (see `split_into_qpus` above);
- `operands`: every operand as a `(qpu, phys)` pair, in operand order;
- `source_operands`: the physical qubit indices of a control block before
  local routing, in the same operand order. This field is omitted for other
  operations and older manifests.
- `markers`: the marker position on every QPU the operation involves, as
  `(qpu, marker)` pairs in the order those QPUs first appear among the operands.
  An operation on three or more qubits can involve more QPUs than `qpu0` and
  `qpu1`. It is ready once its marker leads on each of them.
- `control` names the control operation and records conditions, switch
  selectors, and loop iteration values, including inside nested blocks.
  Typed indices record their width and lexical binding. Ordinary loop bindings
  record an unused index as `null` and a used index as a `loop_parameter`
  object with `used: true`, independent of the name Qiskit may regenerate.
  A loop's `index_set` is either a list or a compact range with `start`, `last`,
  and `step`.
  New manifests record a box's numeric duration and unit or its lack of a
  duration in `box_duration`. Reassembly verifies recorded durations in nested
  boxes and verifies body delays recorded in `delay_duration`. Evaluable
  compound values record their unit and both exact and rounded rational
  values. Each rational is a pair of hexadecimal numerator and denominator
  strings.
  Portable reset, measurement, and barrier statements record their operation
  and operands so reassembly can distinguish them.
  Reassembly checks these records and gets the executable operation from the
  mapped circuit. With `source_operands`, the `qubits` records pair each
  physical source qubit used in the body with its original operand slot.
  For a control block using classical bits, `source_clbits` pairs its
  original formal bit indices with their OpenQASM declaration positions
  when the registers are disjoint. `classical_accesses` records the declaration
  positions the block reads or writes. Reassembly uses those positions to
  verify actual accesses when OpenQASM drops unused formal operands or adds
  an implicit selector bit to the block's formal operands. The `clbits`
  records bind these declaration positions to the original slots and preserve
  the order of nested writes.
  Records without `source_clbits` use bit positions in the containing scope.
  A typed remote loop requires its binding metadata.
  `body_gates` records portable standard gates by block and statement
  position, including inside nested control blocks. Each record gives the gate
  name and its `angles`. It records finite numeric values and portable affine
  expressions with exact coefficients, scoped loop variables, and named inputs.
  For a verified product of one input and a literal multiplier, the record
  also verifies the product's evaluation shape. When a supported multiplier
  acts on the enclosing legacy loop index, `literal_scale_kind` records whether
  the multiplier is integral or floating-point. This check also covers gates
  inside nested control blocks when the loop index and multiplier can produce
  an integer outside binary64's consecutive-integer range. For a supported
  large floating-point coefficient, the exact binary64 value is checked against
  the emitted gate argument. Older records can omit the kind field.
  Other arguments use `null`.
  Supported fully bound custom gates add a `definition_sha256` digest of
  their portable definitions, including bound angles and internal operand order.
  The digest covers the exact sum of portable literal phases, including phases
  recorded as explicit scalar operations.
  For portable boxes inside a definition, the digest covers their durations
  and the operations on each wire.
  The digest includes any bound deferred controlled phase in those definitions.
  Supported two-wire phases also record the digest of their selected
  control state and scoped angle.
  `phase_segments` records numeric phases and the presence of symbolic
  phases for each body, with separate terms after a possible loop exit.
  `deferred_phases` records exact hexadecimal scales, scoped inputs, and
  intervals separated by possible exits.
  An entry with `evaluation` set to `binary64-division` divides the bound input
  by its literal divisor in binary64 before applying the exact integer scale.
  An entry with `binary64-multiplication` similarly rounds the literal product
  before applying that scale.
  A `binary64-chain` record also gives the number of ordered arithmetic steps
  applied to the input expression.
  A supported unary function around the quotient runs after the division and
  before the scale.
  The `control` record for a deferred controlled phase includes
  `deferred_controlled_phase` at the operation's entry. It records the width,
  hexadecimal control state, hexadecimal scale, scoped angle, and any ordered
  input arithmetic. The least significant control-state bit selects the first operand.
  Supported input quotients and square roots of quotients preserve integer
  power stacks even when an intermediate scale exceeds binary64 range.
  With `phase_encoding` set to `2`, it also records exact numeric entry
  phases, including the unwrapped sum for entries with large scalar angles.
  New entries use `raw_entry` for the exact unwrapped sum or `null` when
  there are no raw contributions.
  New `symbolic_bindings` records distinguish circuit phases, explicit scalar
  gates, and scalar gate definitions at each position relative to a loop exit.
  An empty record verifies the absence of those terms. When several statements
  share a binding mode, the record checks each phase term and detects coefficients
  moved between statements.
  It verifies portable affine, bounded polynomial, and bounded rational
  expressions by coefficient and parameter binding. When loading a bundle's
  OpenQASM, QuPort also checks denominator constraints in inline scalar phase
  statements before Qiskit simplifies them. For bounded rational expressions,
  reassembly can prove equivalence after factor cancellation when the values
  and denominator constraints agree. Other symbolic expressions are checked
  for presence and position.
  During OpenQASM loading, QuPort can recover an earlier rounded phase entry
  for comparison with an older manifest.

`to_dict()` writes `operands` and `markers` as lists of `{"qpu", "phys"}` and
`{"qpu", "marker"}` objects. Both are empty for an operation built without them,
and when present must agree with the endpoint fields. `split_into_qpus` fills
them, and `remap_remote_ops_to_routed` re-expresses them for routed programs.
Earlier manifests without an `operation` tag in their control record remain
readable. They can verify recorded selectors and typed loop values. Ordinary
top-level ranges are checked against `params`; ranges of nested ordinary loops
were omitted from those records.

### Writers

```python
write_remote_ops_json(remote_ops, path) -> None
write_distributed_program(program, path, *, include_empty_circuits=True) -> dict[str, Path]
```

`write_remote_ops_json` writes a standards-compliant JSON manifest with
`allow_nan=False`. `write_distributed_program` writes `qpu_<id>.qasm` files and a
`remote_ops.json` manifest to a directory. Before publication, it checks that
referenced QPUs have programs and recorded markers agree with those programs.
With `include_empty_circuits=False`, the writer still keeps a QPU file if
either its initial or final routing placement moves a qubit. An empty
instruction list can carry a permutation when routing absorbs a SWAP into
the output layout.
A program an earlier bundle left there -- a `qpu_<id>.qasm` for a QPU this one does
not write, or a routed `qpu_<id>_routed.qasm` -- is removed, and so are the
`layout.json` and schedule summaries a CLI run left, which describe its manifest; the
directory holds one bundle: a consumer finds the programs by name. A circuit whose
classical registers share bits is written with one backing bit array and an ordered
OpenQASM alias for each original register. QuPort reloads the register layout,
member order, and loose bits. A write through an alias updates the same bits seen
through any other alias. Each exported alias must contain at least one bit.
Publication checks for destination changes before moving existing files or
installing replacements. Before discarding backups, it checks the installed
artifacts and detects unexpected entries with recognized bundle names.
On failure, rollback preserves independent changes to artifacts it recorded as
installed, including removal. It retains their backups in staging when available
and restores the other recoverable entries.

For a local program without a routing layout, the writer declares loose qubits
and disjoint contiguous registers in physical index order. Interleaved or
overlapping quantum registers cannot be declared in the order required by the
manifest, so the writer rejects them before publication.
Classical declarations follow circuit bit order when their registers are
disjoint and contiguous and can keep their relative register order. For disjoint
classical registers, manifests continue to number loose bits before registered
bits for compatibility with existing bundles. For overlapping classical registers,
manifests use the backing array's order, which matches the circuit's bit order.

The writer preserves `for` loop iteration values, including descending ranges
and empty index sets. It gives loop indices distinct names whenever their
OpenQASM names would collide with another symbol in scope. Reassembly binds
free OpenQASM inputs back to the original circuit parameters. Input names
and declarations that Qiskit would render as invalid identifiers or built-in
constants receive portable aliases.
A nested operandless barrier is written over the qubits
of its own block. A block with no qubits cannot represent that barrier in
OpenQASM, so the writer refuses it before publication.
Control blocks retain otherwise idle quantum operands through zero-duration
delays in the exported body.
The writer uses a duration literal for supported constant arithmetic in
boxes and delays when one portable literal preserves the exact duration and
the scheduler's zero classification. It also uses exact literals or equivalent
arithmetic for durations with rounded-zero divisors or overflowing intermediate
results. The loader reconstructs supported constant duration expressions
that need to retain their arithmetic, including exact integer literals in
device cycles and scalar integer operands wider than 64 bits. Export spells
out implicit scalar casts in timing expressions so reloading keeps their
widths and rounding.
Bind numeric delay parameters before exporting the circuit.
Picosecond values whose nanosecond spelling would lose precision use an
equivalent duration quotient, including positive values below the smallest
representable nanosecond literal.
The loader preserves integral SI durations beyond binary64 integer precision.
The writer can spell those durations as sums of exactly representable terms.
For a calibrated top-level delay, QuPort rounds the proved duration once when
intermediate binary64 arithmetic would select a different device tick count.

`write_distributed_program` returns a mapping of artifact labels to `Path` objects.
Keys are stable (`qpu_<id>` and `remote_ops`) so callers can report or post-process
outputs without re-deriving file names.

## Scheduling API

Zero-duration delays add no modeled work or DAG layers. This includes
constant duration expressions with compatible units whose value is zero,
including supported constant unsigned bit operations and casts of constant
comparisons, Boolean expressions, and numeric values. The zero check accounts
for both exact arithmetic and binary64 rounding when a cast can round.
A constant bit index into an unsigned expression uses the selected bit in each
evaluation. When the exact word and offset are valid and the native evaluation
fails or rounds the offset out of range, the exact bit determines the duration.
Compilation reports a provably out-of-range offset even if the rounded offset
would fit.
Constant unsigned arithmetic retains an intermediate integer that fits its
declared width even when it exceeds the binary64 range. If
binary64 evaluation fails because a nonzero divisor rounds to zero or an
intermediate result overflows, the exact result determines whether the delay
is zero. The check also includes a stretch subtracted from itself or multiplied
by a constant zero. A constant delay that cancels both clock components also
contributes no modeled work when each available rounded result agrees.
QuPort can use these delays to preserve otherwise idle qubit references in
OpenQASM.
In an entanglement schedule, a nonzero delay on a root waits for earlier work
on its live cat copies and holds those copies until the delay finishes.

When the classical wires of a control block or store are known, scheduling
tracks the bits it actually reads or writes. A constant register index uses
the selected bit, and a dynamic index can depend on the entire register.
An `if` with a Boolean literal contributes dependencies from its selected arm.
An exhaustive `if` or `switch` whose every branch leaves the current loop body
ends the block's classical dependency scan at that statement.

### `estimate_parallel_makespan`

```python
estimate_parallel_makespan(mapped, arch, model) -> ScheduleSummary
```

Coarse synchronized QPU timeline estimator. It walks the circuit, accumulates local
operation costs per QPU, and synchronizes timelines when remote operations occur.
An operation that touches a classical bit also waits for the previous operation on
that bit, on whichever QPU it ran.

### `estimate_parallel_makespan_layered`

```python
estimate_parallel_makespan_layered(mapped, arch, model) -> ScheduleSummary
```

DAG-layer estimator with communication-port-limited remote rounds. It approximates
parallel local execution within each DAG layer and groups remote operations into
rounds according to available QPU communication ports. A remote gate incurs the
unschedulable penalty if any participating QPU has no communication port.

### `estimate_parallel_makespan_topology`

```python
estimate_parallel_makespan_topology(mapped, arch, model) -> TopologyScheduleSummary
```

Topology-aware estimator with QPU ports, link capacity, switch pair budgets,
reconfiguration delay, asynchronous classical overlap, and unschedulable penalties.
Use this estimator for network-resource studies.

### `estimate_topology_schedule_plan`

```python
estimate_topology_schedule_plan(mapped, arch, model) -> TopologySchedulePlan
```

Returns the topology-aware summary plus a detailed trace of layers and remote rounds.
Each layer and each remote round carries absolute `start_time` and `end_time` offsets,
so callers can render timelines or feed simulators without recomputing cumulative
durations. The `duration` field rounds from the modeled interval independently of
its published offsets.

### `estimate_entanglement_schedule`

```python
estimate_entanglement_schedule(mapped, arch, model, *, plan=None,
                               ports_per_qpu=None) -> EntanglementScheduleSummary
```

Event-driven as-soon-as-possible schedule over aggregated EPR blocks, with one
timeline per physical qubit and per classical bit, a pool of comm ports held for a
whole block, per-link channels, and hop-scaled probabilistic entanglement
distribution. Unlike the
layer-based estimators it imposes no global barrier between layers and charges one
transaction per block rather than per gate, so its makespan is not comparable with
theirs.
A zero-duration transfer or port reservation preserves the resource's previous
next free time. A fully instantaneous single-gate block runs when the gate's
inputs and any other blocks serving the gate are ready. It adds no interval to
the host port's occupancy.

`plan` defaults to `aggregate_remote_operations(mapped, arch, ports_per_qpu=...)`.
A supplied plan has to fit the schedule's port budget, as one built with that same
budget always does. A plan that needs more ports at once than exist -- more live cat
copies than a QPU has, or no port left for an entangler -- raises `ValueError`
rather than silently reporting the work as unschedulable.

See [Entanglement model](entanglement.md).

### `audit_topology_schedule_plan`

```python
audit_topology_schedule_plan(plan, arch, model, mapped=None) -> tuple[str, ...]
```

Re-derives a `TopologySchedulePlan`'s numbers and returns one description per
inconsistency. An empty tuple means every figure was reproduced. The audit checks
whether the summary, trace, and resource budgets agree.

- Adjacent layer and round intervals share a published boundary in newly
  generated traces. The audit checks cumulative timing and also recognizes
  earlier traces that rounded each round's `start_time + duration` separately.
- A layer lasts `max(local_duration, sum of its round durations)`. Its local
  duration is zero or one of the modeled local gate durations. With the standard
  physical layout, every round uses distinct gate operands within the whole
  layer, and any local gate needs enough remaining physical qubits on a QPU.
- Each round's `qpu_ports_used` and `link_utilization` are exactly what routing its
  `qpu_pairs` consumes, within `comm_qubits_per_qpu` and `link_capacity`.
- Each round lasts as long as its slowest placed operation.
- The six summary fields agree with the trace.

Passing `mapped` also checks the local duration and required QPU pairs for each
layer. The audit checks feasibility under the supplied architecture and latency
model. Multiple round packings may satisfy those constraints.

`quport compile-dist` runs this before writing `schedule_trace.json` and refuses to
write a manifest that does not add up.

### `audit_entanglement_schedule`

```python
audit_entanglement_schedule(summary, mapped, arch, model, *,
                            plan=None, ports_per_qpu=None) -> tuple[str, ...]
```

The counterpart for `estimate_entanglement_schedule`, which returns aggregates and
no trace — so instead of replaying events, this checks what the aggregates must
satisfy whatever the timing:

- A QPU with `P` ports can use at most `P` simultaneously. Its port-busy time
  is bounded by peak usage times the makespan. When the first possible host
  hold starts later or the last hold must leave time for local gates on its
  source qubit, the audit narrows the available occupancy window. A link with
  `C` channels can accrue at most `C * makespan` of link-busy time. The audit
  accounts for rounding in the reported times.
- `entanglement_time` is the total occupation of all links before rounding
  the link totals for `link_busy_time`. The audit verifies both against the
  plan's link traffic. Each transfer needs one channel for its full duration,
  which gives another lower bound on the makespan. The audit also checks groups
  of pairwise-conflicting routes. Each pair shares a link that limits their
  combined concurrent transfers, even when the pairs share different links.
  Each such group needs time for its earliest source preparation, combined
  transfers, and shortest remaining protocol and gate work.
  A contested link needs time for the earliest source preparation before its
  first transfer and the remaining protocol and gate work after its last.
  After a release, local work on another wire also counts toward that deadline
  when a barrier, local multi-qubit gate, or classical feedforward makes it
  depend on the root.
  Groups of later-ready transfers need enough time after their own source
  preparation as well.
  Later-ready holds at the same QPU also need enough time on its communication
  ports, even when the transfers use different links.
  A teleport return becomes ready after the teleported operand's host gate
  finishes. The audit accounts for that release time on links and ports.
  Outbound holds also need enough time after their collective port use for
  the dependent remote gates and return trips.
  A live cat copy holds its host port while a common wire performs local work
  between two scoped barriers that both synchronize its root.
  The audit accounts for source and receiver reservations that use the
  remaining ports on a live copy's host during its hold. A receiver reservation
  counts through its last served gate when that gate must finish before the
  outer hold ends. When link or port contention lengthens a hold, the audit
  includes dependent work on the root before setup and after release in its
  completion bound.
  Barriers over all used quantum wires separate phases, even when idle physical
  wires lie outside the barriers. The audit adds the strongest link,
  route-conflict, gate-dependency, or complete port-hold bound from each phase
  to bound the makespan. A live cat copy spanning both boundaries of a phase
  occupies a host port throughout that phase, contributing to the required
  port-busy time even during work unrelated to the copy.
  A scoped barrier that includes every root using a QPU's ports also separates
  the complete port holds on that QPU into successive phases.
  When scoped barriers synchronize the roots of link transfers, the audit adds
  the strongest single-link or route-conflict bound from the resulting phases
  for those roots. It also combines these phases with global barrier boundaries
  that constrain those routes. Shared wires order consecutive scoped barriers
  even when their operand lists differ. A local multi-qubit gate or a classical
  dependency can also connect the work ordered by successive barriers. The
  bound allows local work and link work between the same barriers to overlap.
  A barrier on a gate's physical host operands also gives the outward transfer
  a deadline. It can still overlap local work before the gate uses it. The audit
  includes any remaining protocol and gate work that must follow the last
  transfer before a shared barrier deadline.
- Every gate on a qubit occupies that qubit's timeline. Teleported operands
  also occupy their original qubits for the full round trip. The busiest qubit's
  own work gives a lower bound on the makespan. A second bound follows
  dependencies through barriers, classical accesses, and planned cat copies,
  including protocol setup, remote gate execution, returns, and unschedulable
  penalties. Setup may overlap independent work on other qubits.
- `remote_gates` is the circuit's own count of operations spanning more than one
  QPU, and no more gates can be unschedulable than there are remote ones;
- every unschedulable gate is charged `UNSCHEDULABLE_PENALTY`, so a summary with
  any cannot finish sooner;
- Times and counts are finite and non-negative. Every listed link appears once
  and belongs to the interconnect. Peak port use counts positive intervals,
  including intervals whose published busy time rounds to zero.
  A timed source or receiver reservation adds to the peak when it must overlap
  one or more live cat copies on the same QPU.
  When several live copies overlap a group of reservations, the audit deducts
  the ports all those copies hold before bounding the time the reservations need.
  Reservations can share that bound when an additional copy overlaps some of
  them.
  The audit also checks groups of reservations when every pair would exceed
  capacity together with its enclosing copies. When a receiver is already
  among the other reservation's enclosing copies, its port counts once.
- the summary describes the plan: its blocks and EPR pairs, the gates it leaves
  unserved or routes through a block no link can serve, the traffic its blocks put
  on every link, the gate time on each QPU, and at least the port time its blocks
  hold. This includes the host's port throughout each block and the root QPU's
  receiver port for a teleport return. For a QPU that only supplies source
  ports, the audit checks its total busy time against setup and return times.
  Host holds, source setups, and returns must also fit as uninterrupted
  reservations within the reported peak. Host holds for copies serving the
  same gate must coexist when they occupy a common interval. A timed local or
  remote operation also overlaps holds that span its physical host wires. A
  hold spanning several wires still occupies one port. Holds spanning a
  serial chain of gates, classical feedforward, and teleport returns set a
  lower bound on total port-busy time.
  Source reservations on one physical qubit cannot overlap. Host reservations
  for a root must account for the order in which it releases its copies.
  Barriers also bound overlap
  when their scope covers the relevant roots.

`plan` and `ports_per_qpu` must be whatever the schedule was produced with; the
defaults rebuild the plan and read the architecture's port budget, as the
estimator does. Monotonicity —
that widening a resource never lengthens a schedule — is a property of the
estimator rather than of one result, so it is obtained by scheduling one fixed
`plan` twice and comparing; `tests/test_entanglement_schedule.py` does exactly
that for ports, link channels, `epr_gen`, and `epr_success_prob`.

Earlier summaries can contain small rounding differences. The audit allows
for this drift. Regenerate a summary if its earlier clock rounded a positive
port reservation all the way to zero.

`quport compile-dist` and `quport ebits --out` both run this before writing
`entanglement_plan.json`.

### Entanglement API

```python
diagonal_positions(operation) -> frozenset[int]
build_distributable_packets(qc, *, symmetric_root="greedy") -> PacketDecomposition
ebit_cost(decomposition, part, n_qpus) -> int
ebit_objective(decomposition, part, n_qpus, dist=None) -> tuple[int, float]
ebit_report(decomposition, part, n_qpus) -> EbitReport
ebit_traffic_matrix(decomposition, part, n_qpus) -> list[list[float]]
aggregate_remote_operations(mapped, arch, *, ports_per_qpu=None,
                            max_block_gates=None) -> AggregationPlan
```

- `diagonal_positions` reports which operand positions commute with `Z`, the
  condition under which a cat copy of that operand survives an operation. It
  can prove this directly from sparse generators for native Pauli matrix
  exponentials and Lie or Suzuki product formulas with stock atomic evolution.
- `build_distributable_packets` extracts placement-independent packets; `ebit_cost`
  scores any partition against them with the λ−1 metric, and `ebit_objective` adds
  the hop-weighted variant used by the `ebit` strategy.
  Directly constructed packets require an increasing list of gate indices and
  a partner list that matches first use. A decomposition accepts each gate
  index once, checks that all operand indices fit its declared qubit count, and
  requires its two-qubit gate count to cover the listed two-qubit operations.
- `ebit_report` returns `EbitReport(ebits, baseline_ebits, reduction, packets,
  active_packets, packed_gates, cut_gates, unpackable_ebits, peak_cat_copies,
  pair_ebits)`.
- `aggregate_remote_operations` turns a mapped circuit into `RemoteBlock` objects
  under a real comm-port budget, evicting the least recently used cat copy when a
  port is needed. With unlimited ports its `epr_pairs` equals `ebit_cost` whenever
  every cross-QPU gate's root is forced, as for `cx`; symmetric gates (`cz`, `cp`)
  leave the root free, and the two models can then choose differently.
  Both models charge zero EPR pairs for loop `break` and `continue` instructions
  in standalone circuit bodies.

`tpccap_partition` and `tpccap_sa_partition` accept `packets`, `w_ebit`, and
`congestion_source`. `w_ebit=0.0` and `congestion_source="gates"` (the defaults)
leave their historical objectives unchanged and only fill in the `ebits` and
`weighted_ebit_distance` diagnostics. `congestion_source="ebits"` routes EPR demand
rather than gate demand through the congestion term, and requires `packets`. With
uniform weights and gates a cat copy can serve, gate demand upper-bounds EPR demand,
because aggregation only ever removes transactions; a teleported gate costs two EPR
pairs, and decayed weights shrink gate demand, so neither bounds the other in
general.
The search compares congestion scores before rounding the routed demands and
squared link loads. The published diagnostics remain floating-point values.
Large integer objective coefficients retain their precision when comparing
candidate placements. All weight contributions to the same logical pair count
when input indices normalize to the same qubits.
Shortest-path distances and next hops must be square tables of ordered integer
rows. NumPy matrices and NumPy rows are accepted.
If a full placement has a cut above the floating-point range, the balanced and
topology-aware partitioners may use successive capacity-preserving swaps to reach
a reportable cut. If swaps stall, the balanced partitioner can move a qubit into
spare capacity when the move reduces the exact cut. If the first TPCCAP
refinement still leaves an overflowing cut, it can make a second bounded attempt
from the same balanced placement, ranking overflowing candidates by exact cut
weight.
Annealing keeps a constant temperature exact and bounds interpolated
temperatures by their configured endpoints. A step halfway between the
endpoints uses the correctly rounded geometric mean. When the endpoints are close
enough to prove the rounded geometric temperature, the interpolation uses
exact arithmetic to resolve its rounding. Endpoints with the same binary
significand also give exact geometric steps wherever the interpolated binary
exponent is an integer.

`ebit_partition(n, weights, n_qpus, capacity, comm_ports_per_qpu, sp, packets, seed=None)`
is the `ebit` strategy itself: `tpccap_sa_partition` with `w_dist=0`, `w_ebit=1`,
`w_port=0`, `w_cong=anneal_w_cong=0.05`, and `congestion_source="ebits"`. Both
`map_and_transpile` and `compile_distributed` partition through it, so
`strategy="ebit"` names one objective in either pipeline.

`compile_distributed` returns `packets`, `ebits`, `aggregation`, and
`entanglement_schedule` alongside its existing fields.

### Exact partitioning

```python
optimal_partition(n, n_qpus, capacity, *, objective="cut", weights=None,
                  packets=None, max_nodes=DEFAULT_MAX_NODES) -> ExactPartition
partition_gap(part, n_qpus, capacity, *, objective="cut", weights=None,
              packets=None, max_nodes=DEFAULT_MAX_NODES) -> PartitionGap
```

Branch and bound over set partitions of at most `n_qpus` blocks, for both
objectives QuPort optimises: `"cut"` (needs `weights`) and `"ebits"` (needs
`packets`). Symmetry is broken by restricted-growth canonical form, which is valid
because both objectives are invariant under relabelling QPUs and the capacity is
uniform. With capacity one, every feasible placement puts each qubit on its own
QPU, so the first feasible placement proves optimality without a search.

- `ExactPartition(part, objective, proved_optimal, nodes)`. `proved_optimal` is
  false when `max_nodes` ran out first. The objective is then an upper bound on
  the optimum, and `part` is the best feasible placement found. A cut beyond the
  floating-point range is displayed as `math.inf`, including when proved optimal.
- `PartitionGap(heuristic, optimal, proved_optimal)` with `absolute` and `relative`
  properties. `relative` is `0.0` when the heuristic is optimal and `math.inf` when
  the optimum is zero and the heuristic is not. `partition_gap` raises if `part` is
  infeasible, or if it scores below a proved optimum — which would mean one of the
  two implementations is wrong. If the search exhausts its node budget, the
  reported bound includes the cost of the supplied feasible partition. A cost of
  zero proves optimality for either objective, including on the last
  permitted search node. Bounds on remaining branches can also certify a
  positive optimum without using another node visit. Either cost displays as
  `math.inf` when its cut exceeds the floating-point range. The
  absolute and relative gaps are each rounded from their exact values.

The tree is over set partitions, so this terminates on roughly a dozen qubits. It
exists to calibrate the heuristics, not to compile.

### Time-varying placement

```python
split_windows(decomposition, count) -> tuple[TemporalWindow, ...]
static_temporal_partition(part, windows) -> TemporalPartition
temporal_ebit_cost(decomposition, partition, n_qpus, *,
                   migration_cost=1) -> TemporalCost
optimize_temporal_partition(decomposition, part, n_qpus, capacity, windows, *,
                            migration_cost=1, max_passes=8,
                            seed=None) -> TemporalResult
```

Prices letting qubits move between QPUs mid-circuit, in the same e-bit model.
A zero-cost stationary placement eliminates the need for a multi-window search.
The optimizer skips full scoring when a candidate's migration charge alone
reaches the incumbent cost.
`static_temporal_partition` validates the window geometry and requires
nonnegative integer QPU labels before constructing the plan.

- `TemporalWindow(start, stop)` is a half-open instruction range; windows must be
  contiguous and the first must start at 0. `split_windows` cuts the stream into
  windows of similar communication content, returning fewer than asked for when
  the circuit has too few relevant gates.
- `TemporalPartition(windows, assignments)` holds one assignment per window, with
  `migrations()` and `to_dict()`. It copies the window and assignment sequences.
  Window bounds and QPU labels supplied as
  integral scalars are stored as Python integers for exact migration arithmetic
  and JSON output.
- `TemporalCost(packet_ebits, unpackable_ebits, migration_ebits, moves)` and its
  `total`. Cat copies are counted over *root epochs*, so a copy survives a window
  boundary when its root does not move.
- `TemporalResult(partition, cost, static_cost, stationary_cost, passes)` with
  `saved` / `reduction` against the seed, and `migration_saved` /
  `migration_reduction` against the best migration-free placement the search
  reached by the single-window search or by holding a visited window assignment
  for the whole circuit. `cost.total <= stationary_cost <= static_cost` holds by
  construction, and a plan that moves qubits is strictly cheaper than every
  placement it contains. Both report classes store integral scalar counts as
  Python integers so totals and savings remain exact.

With refinement enabled, a circuit that fits on one QPU can reach zero cost
with a stationary placement on that QPU. With `max_passes=0`, the optimizer
reports the supplied placement's cost directly, including for sparse QPU labels.

With one window, or the same assignment in every window, `temporal_ebit_cost`
returns exactly `ebit_cost` for that assignment.

### Reassembly and verification of a distributed program

```python
reassemble_distributed_program(mapped, local_routed, remote_ops, arch, *,
                               restore_layout=True,
                               routing_permutation=None) -> QuantumCircuit
verify_distributed_program(mapped, local_routed, remote_ops, arch, *,
                           seed=0, atol=1e-9, routing_permutation=None) -> bool
```

`reassemble_distributed_program` is the inverse of `split_into_qpus`: it merges
per-QPU programs and a remote-op manifest back into one circuit and, with
`restore_layout=True`, undoes each QPU's routing permutation so the result is
directly comparable with the mapped circuit, global phase included as far as
Qiskit's local routing keeps it (at optimization levels 2 and 3 its two-qubit
peephole pass can drop one). Classical bits
and registers are carried across, so measurements and conditioned operations
survive the round trip. Reassembly requires the per-QPU programs to retain the
mapped circuit's direct measurements, including final writes with no later
reader. The verifier returns `False` for a missing measurement. Each remote
operation runs as the mapped circuit has it,
and a manifest entry naming another gate, other parameters, other classical bits,
or a marker position other than where its marker sits is refused with
`ValueError` (a branch body or a matrix in a manifest read back from JSON, written
as unstable text, is checked by its type). `verify_distributed_program` records
each measured basis value in an ancilla for its classical bit. It compares
the probability of each outcome and the conditional state of the unmeasured
data. This allows Qiskit's measurement-aware optimizations, such as dropping
a diagonal gate before measurement or moving a measurement across a SWAP.

Each measured bit and each active qubit count toward the 24-qubit simulation
limit. Barriers and delays may follow a terminating measurement. The verifier
raises `ValueError` for mid-circuit measurement, reset, and classical control
in the mapped reference, including measurements and resets inside custom
definitions. It identifies these operations by their Qiskit classes. The
verifiers check the effective matrix for width and unitarity on custom gates,
custom annotations, and Qiskit `UnitaryGate` matrices of up to ten qubits.
The verifiers simulate wide annotations with controls, inverses, and small
integer powers using synthesized circuits when possible, including annotations
that inherit Qiskit's matrix method. When an annotation reads a bare operation
as its base, an authored array takes precedence. Instructions inside a
definition use Qiskit's stored native matrix when applicable. Some matrices
and powers require a dense Qiskit operator within the same qubit limit.

A distributed program is a **partial** order. Within a QPU the constraint is per
qubit, so instructions on disjoint qubits may run in either order, and two QPUs
can list the same remote operations in opposite orders. Merging follows qubit
dataflow: an instruction runs once it leads on every qubit it touches, and a
remote operation once its marker leads on every QPU in `markers`. Classical bits are shared
across the programs, and the order of their accesses across QPUs is taken from
`mapped`. An instruction that reads or writes a classical bit waits for every
earlier access to that bit, including accesses through control-flow conditions
and switch targets. Empty loops, unselected arms of constant branches, and
tails after guaranteed loop exits contribute no runtime accesses.
Top-level stores to existing classical bits or registers and control blocks
without quantum operands run once in QPU 0's program. Stores in a control block
with quantum operands stay with its local program or remote manifest event.
Reassembly checks the stores' targets, values, and ordering. After a matched
direct `break` or `continue`, terminal stores and ordinary wire gates are
unreachable. Reload preserves wire-bearing barriers in these terminal tails
when the jump covers all their wires, including tails with idle-wire padding
added by the exporter. Previously saved marker positions still match.
A control-flow instruction with an executed store can own initialized `bool`
and `uint` declarations. Reassembly identifies those variables by lexical
scope, declaration order, and type. For local scopes that access no shared
classical bits, reassembly matches each scope by its effects, physical wires,
and order among the private scopes. It also checks the scope's order relative
to remote markers that share a source wire. On an isolated wire with stationary
placement, reassembly can compare the Clifford action, up to global phase, of
fixed native gates, one-qubit definitions built from those gates, and boxes with
a literal Boolean selecting a branch. For other unmarked gates it follows the
wire dependencies in the routed per-QPU program. The final routing permutation
can locate private scopes in a terminal suffix when every quantum operation on
that QPU in either program acts on at most one wire. A preceding or following
remote marker can locate a private one-wire scope within an interval that
preserves the marked operand's placement. A descendant block can read
or write an ancestor variable in the same operation once a preceding
whole-variable store has initialized it. The split format rejects standalone
declarations at program scope and stretches.
When a local static `for` loop is unrolled and its only classical effects are
measurements, each emitted measurement counts as a separate write to its bit.
This includes nested loops, boxes, and custom definitions whose classical
effects are entirely known measurements. A retained loop or box is one ordered
access on each bit it uses, with its measurement count checked against the
mapped circuit. Reassembly also checks the measurement count of a provably
selected constant branch, including when the local program flattens that branch.
A `break` counts the measurements before it in the first iteration. A
`continue` in a static `for` counts the preceding writes once per iteration.
This also covers jumps reached through provably selected `if` and `switch`
arms. Each nested loop handles its own jumps.
An unrolled flat loop can also contain retained `if`/`else` reads, including
reads interleaved with measurements, when the branches contain straight-line
operations with no classical accesses. Reassembly checks the order of reads
and writes on each bit before merging the programs.
Reading each program strictly linearly
can deadlock; `reassemble_distributed_program` raises when the programs
genuinely contradict each other.

Pass `routed_remote_ops` with `local_routed`, or `program.remote_ops` with
`program.local_circuits`. A mapped circuit reloaded from OpenQASM may reorder
a control block's formal qubit operands. Manifests with `source_operands`
match the block by physical qubit and retain the original endpoint order.
The `source_clbits` control field also allows OpenQASM to reorder explicit
classical operands and place loose bits before registered bits. Manifests
with `classical_accesses` preserve the dataflow when the importer changes
which bits appear as formal operands.
Reassembly requires the original mapped circuit for older manifests and
checks that reloaded blocks retain all their operands. Older or external
OpenQASM files can omit idle formal wires from a block.
For per-QPU programs read back from OpenQASM, reassembly
uses the manifest's marker positions when the barriers have no labels. It
matches unregistered classical bits in declaration order. Register widths and
declaration order identify registered bits when the exporter renames their
registers. The library bundle writer and the `split` and `compile-dist` commands
reuse the mapped circuit's OpenQASM input names in each per-QPU file. An input
has the same name even when it appears on just one QPU and the manifest is
empty. Reassembly restores the original Qiskit parameters, including
parameter-vector elements, when the exported names identify them unambiguously.
New QPU exports record the original input names in an OpenQASM comment. The
QuPort loader retains this information so reassembly against a live mapped
circuit can match surviving aliases after local optimization removes inputs.
Resaving a loaded program preserves the recorded names for inputs that remain
free. A newly added independent input receives a distinct name even when its
escaped name would match an existing alias.
For controlled gates that pass every free parameter as a bare argument,
OpenQASM preserves the argument positions used by the remote manifest. Other
arguments can include fixed angles, repeated inputs, and expressions of those
parameters. Resaving the loaded gate preserves those positions. A controlled
Pauli word is represented by its gate body in OpenQASM and retains its word in
the manifest. This includes multi-control Pauli gates whose definitions use the
legacy Qiskit 2.0 MCX synthesis. Older records without a definition digest can
replay stock Pauli words with up to six controls when the saved body establishes
the word, control state, and ordered wires.
For plain gates with distinct bare arguments and bodies made directly of
supported standard gates, reassembly checks the gate body and each parameter's
argument position. This allows it to verify a gate renamed during OpenQASM
export. Supported authored gates with compound call arguments also retain their
original formal parameter order. The exporter and manifest writer check the
formal body against its current binding before using it.
For supported gates with one or two inputs bound numerically after import,
OpenQASM includes the numeric values as annotated constants. QuPort restores
the original call before applying those bindings, preserving the order in
which Qiskit evaluates the remaining expressions.
For a file loaded without that information, supply the saved mapped OpenQASM
as the reference if the live input names are ambiguous.
Standard OpenQASM omits routing metadata. The library bundle writer records
both the initial and final positions in a comment when either layout moves a
qubit. Resaving a loaded circuit preserves that comment. Reassembly uses the
saved or live initial layout before running that QPU's program and uses the
final positions to restore its output wires.
For per-QPU files with a final permutation sidecar, pass
`routing_permutation=layout["routing_permutation"]` to reassembly or
verification, where `layout` is the decoded `layout.json`. Entry `i` gives the
final physical position of physical qubit `i`, including unused ancillas.
Reassembly checks that the layouts stay within each QPU and that the sidecar
agrees with any saved or live final layout. Older sidecars record only input
qubit positions and can leave the ancilla permutation ambiguous. Pass
`restore_layout=False` to retain routed positions during reassembly.

### Protocol emission and verification

```python
build_telegate_circuit(mapped, arch, plan=None, *, coherent=True,
                       ports_per_qpu=None) -> TelegateProgram
verify_telegate_equivalence(mapped, arch, plan=None, *, seed=0, atol=1e-9,
                            ports_per_qpu=None) -> bool
```

`build_telegate_circuit` expands an aggregation plan into the circuit that
performs it. `coherent=True` (default) emits unitary protocol gadgets using
deferred measurement. `coherent=False` emits protocol measurements with `if`
feedforward and `reset`, suitable for OpenQASM 3 export. Both forms preserve
operations, classical declarations, and captures from the mapped circuit.
Ancillas are recycled between blocks, so the emitted width follows the number
of concurrently live blocks.
A delay on a root with live cat copies synchronizes the root and its copies
before and after the delay, unless the duration is provably zero.
A `for` with an empty iteration set and a `while` with a provably false
predicate leave cat copies in place and consume no schedule time.
Cat copies end before a possible `break` or `continue` in the body being
expanded. If a Boolean or unsigned selector can be evaluated exactly, an
`if` or `switch` can end a copy only for an exit in the selected arm. This
includes comparisons between finite floating-point literals and explicit
casts of those literals to Boolean or to an unsigned type that can represent
the value after truncation toward zero. An unmatched selector or an empty
selected arm with zero global phase leaves copies in place and consumes no
schedule time. A conditional exit spans the
protocol circuit's qubits and classical bits to preserve the order of cleanup,
gates, and stores during compilation.
This ordering also applies to local circuits that need no protocol ancillas. A
cross-QPU operation that can exit that loop counts as unschedulable because it
can skip the return trip for teleported operands.

`TelegateProgram(circuit, n_data, ancillas, blocks, epr_pairs,
unschedulable_gates, measured)` — the first `n_data` qubits of `circuit` are the
mapped circuit's, in order; the rest are protocol ancillas that start and end in
the ground state. `n_ancillas` is a convenience property.

`verify_telegate_equivalence` simulates the unitary form on a pseudo-random
product input. It compares the joint output with the mapped circuit's data
state and every ancilla in `|0>`. For stock Lie and Suzuki product formulas,
it simulates rotations synthesized from the gate's current settings. It
raises for plans with unschedulable gates and when active data qubits plus
protocol ancillas exceed
`quport.protocol.MAX_VERIFIABLE_QUBITS` (24).
A supplied plan must name instructions between each block's root and remote
QPU, gather all operands of every served gate onto one QPU, and account for
its blocks' EPR pairs. Its emitted blocks must fit the communication-port
budget. Pass `ports_per_qpu` if the plan uses a different budget from the
architecture. `build_telegate_circuit` also requires every operation
on a live cat copy's root to be diagonal on that root.
A cross-QPU gate with a missing block or an unavailable network route counts
toward `unschedulable_gates` and is emitted verbatim. When a gate requires
several blocks, its protocol is emitted only if every block can reach its host.
The protocol builder and the entanglement scheduler use the same reachability
information when an architecture supplies custom shortest paths.

Both verifiers refuse a circuit with unbound parameters, and take `atol` as a
tolerance on `1 - fidelity` in `[quport.protocol.MIN_VERIFICATION_ATOL, 1)`.
The minimum of `1e-12` allows for floating-point rounding. The simulated
outputs must also have unit norm within Qiskit's statevector tolerance.
The verifiers use stable angle reduction for supported large matrix-exponential
gates and diagonal `HamiltonianGate` operations, including ones inside a custom gate
definition with annotated modifiers, before simulating the resulting rotations.
If a custom gate supplies a matrix, the verifier uses it. If the matrix method
defers to a definition, the verifier applies angle reduction inside that definition.
Basis translation and verification preserve Qiskit's matrix precedence for
bound custom gates inside annotations. An annotated base's array
representation takes precedence when Qiskit evaluates it as a bare
operation. Instructions inside a definition use their instruction matrices.
On definition-driven Qiskit releases, this also applies
to small cached native definitions whose Hamiltonian and duration match the
current gate. A wide controlled power can use a matrix for the
small, angle-reduced base and synthesize the controls separately.

### Schedule dataclasses

- `ScheduleSummary(makespan, steps, remote_ops)`
- `TopologyScheduleSummary(makespan, layers, remote_ops, remote_rounds, peak_link_util, peak_qpu_ports_used)`
- `RemoteRoundTrace(layer_index, round_index, qpu_pairs, duration, qpu_ports_used, link_utilization, unschedulable_ops=0, start_time=0.0, end_time=0.0)`
- `LayerScheduleTrace(layer_index, local_duration, remote_ops, remote_rounds, duration, start_time=0.0, end_time=0.0)`
- `TopologySchedulePlan(summary, layers)`
- `EntanglementScheduleSummary(makespan, blocks, epr_pairs, remote_gates, unschedulable_gates, entanglement_time, peak_ports_in_use, port_busy_time, qpu_busy_time, link_busy_time)`

`TopologyScheduleSummary`, `RemoteRoundTrace`, `LayerScheduleTrace`, and
`TopologySchedulePlan` provide `to_dict()` methods that return stable JSON-ready
payloads. The conversion normalizes tuple-heavy fields such as QPU pairs and link
utilization into ordinary JSON arrays/objects, so command-line schedule exports and
downstream simulators can consume traces without depending on Python dataclass
serialization details. The serializers also revalidate manifest fields and reject
non-finite timings, negative counts, booleans in integer fields, malformed QPU/link
pairs, and self-loop pairs before emitting payloads.

The schedulers accumulate modeled durations exactly using the binary values of
the latency inputs. The topology and entanglement schedulers compute effective
classical RTT before rounding, and the entanglement scheduler does the same for
the expected EPR distribution. Public timing fields round to the nearest Python
float. The same fields and JSON number types carry these timings in saved
schedules.

An entanglement schedule charges only the gate penalty when a gate needs
multiple transfers and any required transfer is unroutable. The block and
EPR counts still describe the requested aggregation plan.

`LayerScheduleTrace.start_time` and `end_time` are the absolute offsets of the
DAG layer. Remote rounds are serialized from the layer start, with each round's
published `start_time` equal to the previous round's `end_time` or the layer
start for the first round. The layer ends when both local work and its remote
rounds have finished. Each offset rounds from its cumulative time independently
of the reported `duration`, so `end_time - start_time` can differ from `duration`
and may be zero for a positive duration at a large offset. Use `duration` when
measuring the work in an individual layer or round.

## Interaction and metrics helpers

### `WeightValue`

`WeightValue` is a type alias for values accepted by validated interaction-weight
APIs: `SupportsFloat | SupportsIndex | str`. Runtime validation still rejects
booleans, non-finite values, negative values, invalid edge keys, and out-of-range
logical indices.

### `degree`

```python
degree(weights, n) -> list[float]
```

Computes weighted degree for `n` logical nodes. Self-loops and zero-weight edges are
ignored after validation.

### `cut_weight` / `compute_cut`

```python
cut_weight(weights, part) -> float
compute_cut(weights, part) -> float
```

Computes the total weight of interactions crossing partition boundaries. `part`
must be a list of non-negative integer QPU assignments and must be long enough for
all logical indices referenced by `weights`.

### `CircuitMetrics`

```python
CircuitMetrics(swaps, depth, size, n_1q, n_2q, remote_2q)
```

Returned by `compute_metrics(qc, arch)` and embedded in mapping/distributed results.
Physical operands of counted instructions must fit within the architecture.
`remote_2q` is derived by comparing the QPU ownership of each two-qubit operation's
physical operands. Instructions inside control-flow bodies are counted on the
qubits the block applies them to, once each and in every reachable branch.
Zero-iteration loops, tails after guaranteed loop exits, and unselected arms of
`if` and `switch` with provable constant selectors contribute no gate counts or
gate-level interaction weight. For `depth` and `size`, QuPort omits top-level
control instructions with no runtime work, including those that select an empty
arm with zero global phase. Qubits and classical bits used only in inactive
instructions contribute no depth dependency. Other formal
operands and predicates use Qiskit's depth accounting.
`count_ops` tallies the authored instructions inside control-flow bodies as well
as the blocks.

`swaps` counts standard SWAP instructions, which makes it basis-dependent.
Adapters derived from `SwapGate` retain this classification when their matrix
interfaces preserve the exact SWAP permutation.
The default `basis_gates` of `("rz", "sx", "x", "cx")` has no `swap`, so Qiskit
rewrites routing SWAPs into CX gates and `swaps` is `0` for every run, with the
routing overhead appearing in `n_2q` instead. Include `"swap"` in `basis_gates` to
keep the instructions and make the metric meaningful.

A standard SWAP instruction counts toward both `swaps` and `n_2q`, so in `estimate_cost`
the `swap` latency is an overhead on top of the two-qubit cost: a surviving SWAP
costs `twoq + swap`, which is `40` under the default `LatencyModel` rather than `30`.

## Lower-level modules worth knowing

Although not all lower-level helpers are exported from `quport.__all__`, advanced
users may import from submodules directly:

- `quport.pipeline.random_benchmark_circuit` for deterministic random circuits;
- `quport.config.load_config` and `quport.config.dump_config` for JSON/YAML configs;
- `quport.metrics.compute_metrics` and `quport.metrics.count_ops` for direct analysis;
- `quport.interaction.extract_twoq_weights` and `extract_temporal_twoq_weights` for partition diagnostics;
- `quport.layout.compute_layout_hints` selects communication logicals using the
  ports declared by each occupied QPU block, including custom blocks.
  NumPy integer QPU labels are stored as Python integers in the returned hints.
  Layouts from custom blocks use distinct physical positions on the assigned QPUs.
  `choose_comm_logicals` and `choose_comm_logicals_diverse` compare external
  traffic totals in exact arithmetic, including totals above floating-point range.
  The diverse selector scores every candidate, including qubits with no
  external traffic.
- `quport.network.build_qpu_graph` for QPU-level topology inspection;
- `quport.network.prepare_routing_tables` and `route_prepared_link_loads` to route many traffic matrices over one interconnect without re-validating the shortest-path tables each time, and `accumulate_traffic` / `accumulate_boundary_counts` for the same reason on edge weights. These reproduce their validating counterparts exactly; the caller takes on the input contract;
  Both routing entry points use the rounded midpoint when mirrored traffic
  values differ within the allowed symmetry tolerance. Validation compares
  wide integer demands to that tolerance before rounding.
- `quport.entanglement.acts_diagonally` and `breaks_cat_copy` for custom cat-copy analyses;
- `quport.hypergraph.DistributablePacket` for inspecting individual packets.
