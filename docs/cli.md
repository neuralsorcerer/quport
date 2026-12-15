# CLI reference

The package installs the `quport` command. The CLI is intended for quick
experiments, reproducible benchmark generation, and artifact export. For complex
custom workflows, use the Python API documented in [API reference](api-references.md).

## General conventions

- Command names use hyphens, for example `gen-config` and `compile-dist`.
- Strategy values use the Python strategy names, for example `tpccap_sa`.
- Config paths may be JSON or YAML. YAML requires the `yaml` extra.
  Config fields must be unique within each mapping, including the source of a
  YAML merge. Explicit fields can override merged defaults.
- Output directories are created when possible by artifact-writing commands.
- A bad option value is a usage error, exit code 2, naming the option. That
  includes an output path that is checked before any work and found unusable:
  an empty `--out-dir`, or an empty `--out` on a command that always writes
  one; a directory, or a name ending in one such as `out/`, where a file is to
  be written; an `--out-dir` that is not a directory; a path under something
  other than a directory, a broken link included; an output file that is a
  broken link nothing can be written through -- one that loops, names a
  directory, points into a missing one, or chains more links than the system
  follows; and two outputs of one command naming the same regular file, or one
  reached through the other as a directory. A broken link to a new file in an
  existing directory is written, and `ebits` may write both of its outputs to
  the null device (`/dev/null` on Unix or `NUL` on Windows). A circuit or config
  that the library rejects and a failed write each report a message and exit
  code 1. If a second output resolves to the first file after it exists, the
  command reports the collision and keeps the first output.
- A file output cannot overwrite its input circuit, config, or a file included
  by an OpenQASM 2 input, including through a symbolic link or a hard link.
  `split` and `compile-dist` also protect inputs
  from replacement or cleanup when the input names or aliases a bundle artifact.
  Both commands prepare all artifacts before replacing any file in the bundle.
  If the output directory's symlink points somewhere else during publication,
  recovery uses the originally selected directory.
  `compile-dist` audits both schedules before replacement. Existing links at
  artifact names are replaced as directory entries, leaving their targets intact.
  Before compiling, both commands check for pending recovery and artifact paths
  that would block publication.
  Only one command can publish to a directory at a time. It restores the
  previous artifacts if a replacement fails. If restoration also fails, the
  error identifies the staging directory containing the saved originals.
  Read the bundle after the command finishes publishing it.
- Commands that operate on one circuit (`map`, `schedule`, `split`, `ebits`,
  `optimal`, `migrate`, and `compile-dist`) can either generate a random
  benchmark with `--n-logical` or
  load a user OpenQASM 2/3 circuit with `--input-qasm path/to/circuit.qasm`.
  OpenQASM 2 supports parameterized gates in nested include files and reports
  non-finite gate arguments while loading the input. OpenQASM 3 requires
  Qiskit's optional `qiskit_qasm3_import` package. QuPort also loads Boolean predicates
  using `&&`, `||`, and `!` in `if` and `while` statements.
  As with `QuantumCircuit.from_qasm_file`,
  gates Qiskit's exporter writes but `qelib1.inc` lacks (`sx`, `swap`, `cp`, ...)
  read as Qiskit's, while a program's own `gate` definition of any name is kept.
  A Qiskit standard gate declared `opaque` with that gate's signature -- the usual
  way to declare a native gate such as `ecr` -- reads as Qiskit's gate. Some
  Qiskit versions reserve `store` internally. If the CLI reports that error,
  rename the custom `store` gate in its declaration and calls.

## `quport gen-config`

```bash
quport gen-config
```

Writes an example config to `quport_config.json` and prints the resolved
`MultiQPUConfig`. The format follows the `--out` extension, whatever its case;
`.yaml`/`.yml` requires the `yaml` extra.
Use this as the safest starting point for editing architecture fields because it
contains all current config keys.

Every command that writes a file creates the directory the path names, so
`--out` and `--out-dir` can point into a results directory that does not exist
yet. A `--config` file is checked as it is read, and a file that cannot be read,
parsed, or turned into an architecture is reported as an error naming the file.

## `quport topology-info`

```bash
quport topology-info --config quport_config.json
```

Builds the configured inter-QPU graph and prints structural metrics before any
circuit compilation work is performed. Reported values include edge count, degree
range, connectivity, component count, reachable-pair diameter, average shortest
path over reachable QPU pairs, and unreachable unordered QPU pairs. Use this as a
quick sanity check when comparing switch, ring, degree-bounded, Clos, and fat-tree
models.

## `quport map`

```bash
quport map --n-logical 6 --depth 5 --seed 1 --strategy balanced --config quport_config.json --out mapped.qasm
```

Generates a random circuit, maps/transpiles it on the global architecture, prints
SWAP/remote/depth/cost/timing metrics, and optionally writes OpenQASM 3.

Options:

- `--n-logical`: logical qubit count;
- `--depth`: random circuit depth;
- `--seed`: random circuit and transpiler seed;
- `--strategy`: `balanced`, `cluster`, `ebit`, `tpccap`, or `tpccap_sa`;
- `--config`: optional JSON/YAML config path;
- `--input-qasm`: optional OpenQASM 2/3 file to map instead of generating a random circuit;
- `--out`: optional mapped OpenQASM 3 output.

Use this command when you want to see the globally routed circuit that Qiskit
produces for one architecture and one partitioning strategy.

## `quport bench`

```bash
quport bench --n-logical 8 --depth 20 --trials 10 --strategies baseline,balanced,tpccap --out results.csv
```

Runs random-circuit benchmarks and writes one CSV row per trial/strategy. The CSV
is suitable for pandas, spreadsheets, and plotting tools.

Important columns include:

- `trial` and `seed` for reproducibility;
- `method` and `strategy` for grouping;
- `swaps`, `remote_2q`, `depth`, and `size` for mapped circuit metrics;
- `cost_total`, `cost_local`, and `cost_remote` for latency-model costs;
- `mapping_time_s` and `transpile_time_s` for runtime comparisons.

## `quport sweep`

```bash
quport sweep --n-logical 8 --depth 20 --trials 5 --out sweep.csv --plot sweep.png
```

Sweeps built-in topology and port settings. The circuit must fit at least one
setting. The largest built-in configuration has 100 physical qubits. `--plot`
requires `quport[viz]`. The plot's extension picks its format, and a name without
one gets `.png` in place of any trailing dots, as matplotlib adds it. The command
reports the file it wrote.
The plot reads `--out` as a local UTF-8 CSV file. With `--plot`, that path must
name a regular file. The CSV contains one aggregate row per setting and strategy -- means, plus a
median of the cost -- rather than one row per random circuit. Use `bench` when
you need raw per-trial rows.

## `quport schedule`

```bash
quport schedule --n-logical 6 --depth 5 --seed 1 --strategy tpccap
```

Maps a random or `--input-qasm` circuit and prints a layered makespan estimate.
This is a fast way to compare whether a mapped circuit's remote operations are
likely to serialize under communication-port limits.

## `quport split`

```bash
quport split --n-logical 6 --depth 5 --seed 1 --strategy tpccap --out-dir distributed_out
```

Maps a random or `--input-qasm` circuit globally, splits the mapped circuit into
per-QPU local QASM files, and writes `remote_ops.json` and `layout.json` -- the
physical qubit each input qubit starts on and the one holding it when the programs
end, which the OpenQASM files cannot record. The `routing_permutation` field is
the identity because splitting adds no local routing. The directory then holds
this one bundle: a `qpu_<id>.qasm` an earlier run left there for a QPU this run does
not write is removed, and so are the routed programs and the `schedule.json`,
`schedule_trace.json` and `entanglement_plan.json` a `compile-dist` run left, whose
manifest this one has replaced. `compile-dist` likewise removes stale programs.
Generated filenames use ASCII decimal QPU IDs without leading zeros.

This command is useful for inspecting how a globally routed circuit is decomposed,
but it is not the preferred distributed-compilation workflow. Prefer `compile-dist`
when you want to avoid cross-QPU global routing and keep remote operations explicit
from the compilation flow.

## `quport ebits`

```bash
quport ebits --n-logical 16 --depth 20 --seed 0 --strategy ebit --out entanglement_plan.json
```

Reports EPR-pair demand after communication aggregation: cross-QPU gates, EPR pairs
with and without aggregation, the saving, block count, port evictions, peak cat
copies per QPU, the port-unconstrained e-bit count, and both the entanglement-aware
and topology-aware makespans. `--out` writes the full plan, including each block's
root qubit, host QPU, protocol, and served gate indices — after
`audit_entanglement_schedule` has checked it against the port and link budgets it
claims to respect, the circuit's own cross-QPU operation count, and the plan it
came from: its blocks, the gates it leaves unserved, and the link traffic and gate
time it fixes. An inconsistent schedule is reported and not written.

`--emit-qasm PATH` additionally writes the executable protocol circuit as
OpenQASM 3, with explicit EPR pairs, mid-circuit measurement, and `if`
feedforward. `--verify` simulates the unitary form of that circuit and confirms
it reproduces the mapped circuit. Both options require a schedulable plan,
including enough communication ports and a route for each remote operation.
Use `--out` by itself to save the report for an unschedulable plan.
Verification also reports a failure if the circuit is too wide to simulate.

With `--out` and `--emit-qasm` writing files, QuPort prepares both before
publishing. If the QASM publication fails, it attempts to restore the prior
readable plan or remove the newly created plan. For either readable file
written in place through a link, QuPort attempts to restore the previous
contents when it can verify the partial write. If an output's directory alias
changes during the write, QuPort checks the original location for recovery.
It also checks the original plan location when the alias changes after plan
publication. If a saved backup cannot be restored safely, the error identifies
its location.

See [Entanglement model](entanglement.md) for what these numbers mean.

Staged single-file outputs also attempt to restore readable prior contents
after an interrupted in-place write, when QuPort can verify the partial write.

## `quport optimal`

This command and `quport migrate` below use a small architecture -- four QPUs of
three qubits each -- saved as `small.json`:

```json
{
  "n_qpus": 4,
  "compute_qubits_per_qpu": 2,
  "comm_qubits_per_qpu": 1
}
```

```bash
quport optimal --n-logical 9 --depth 10 --config small.json --strategy ebit --out gap.json
```

Scores a strategy's partition against the exact optimum, under both the classical
cut objective and the e-bit objective, by solving the same instance with branch and
bound. Reports the heuristic's cost, the optimum, the relative gap, and whether the
optimum was proved.

`--max-nodes` bounds the search. When the budget runs out the "optimal" column is
only an upper bound on the true optimum, so the gap is rendered as `>= x%` and a
warning is printed; `--out` records `proved_optimal` for each objective. The command
exits non-zero if a heuristic scores *below* a proved optimum, since one of the two
would then be wrong.

The tree is over set partitions, so keep the instance small -- roughly a dozen
qubits. This calibrates the heuristics; it is not a compile path.

## `quport migrate`

```bash
quport migrate --n-logical 12 --depth 20 --windows 4 --config small.json --out plan.json
```

Reports what letting qubits move between QPUs mid-circuit would save. Cuts the
instruction stream into `--windows` windows, gives each its own placement, and
charges `--migration-cost` EPR pairs (one by default) for every qubit whose QPU
changes between neighbouring windows.

The command prints the seed placement's cost, the best migration-free cost, and
the best cost with migration allowed. The migration-free cost includes the
single-window search and each visited window assignment held for the whole
circuit. "Saved by migration" compares the last two costs, so
re-placement the search found is never credited to migration, and is the number
that answers whether teleport-based migration is worth having. Each migration is listed as
`qubit q: QPU a -> b after window w`.

`--out` writes the plan: windows, per-window assignments, migrations, and the
cost breakdown.

The plan is an analysis, not a compile artifact — `compile-dist` still emits a
single static placement.

## `quport compile-dist`

```bash
quport compile-dist --n-logical 6 --depth 5 --seed 1 --strategy tpccap_sa --temporal-decay 0.98 --out-dir compile_out
```

Runs distributed compilation without cross-QPU SWAP routing. Use `--input-qasm`
to compile an application circuit from OpenQASM 2/3 instead of generating a random
benchmark. Output artifacts:

- `qpu_<id>_routed.qasm`: locally routed per-QPU programs;
- `remote_ops.json`: ordered remote operation manifest, in the routed programs' physical-qubit labelling (local routing permutes qubits inside a QPU unless the intra-QPU topology is a clique, so the pre-routing indices would point elsewhere);
- `layout.json` records the initial and final physical positions of each input qubit. Its `routing_permutation` field maps every physical qubit to its final position after local routing, including ancillas.
- `schedule.json`: topology-aware schedule summary emitted from `TopologyScheduleSummary.to_dict()`;
- `schedule_trace.json`: detailed per-layer/per-round communication plan emitted from `TopologySchedulePlan.to_dict()`, with absolute `start_time` / `end_time` offsets for layers and remote rounds;
- `entanglement_plan.json`: aggregated EPR blocks, the e-bit report for the chosen partition, and the entanglement-aware schedule summary (audited before writing, like the schedule trace). Blocks are planned on the physical circuit, before local routing: `root_phys` is a position in that labelling, and `gate_indices` match the manifest's `index` field, whose entry gives the root's routed position at each gate.

The `Local SWAPs:` figure it prints counts instructions named `swap` in the routed
programs, so under the default `basis_gates`, which contain no `swap`, it reads `0`
even when local routing inserted SWAPs: Qiskit has rewritten them into CX gates.
Add `"swap"` to `basis_gates` to count them.

The schedule JSON writers use `allow_nan=False` and the schedule serializers
validate timings, counts, QPU pairs, and link-utilization pairs before export.

Before `schedule_trace.json` is written, `audit_topology_schedule_plan` re-derives
every figure in it independently — layer and round intervals, per-round port and
link usage against the configured budgets, round durations, and all six summary
aggregates. For each circuit layer it also checks local duration and the QPU
pairs that need communication. A manifest that does not add up is reported and
not written, and the command exits non-zero.

Recommended checks after running:

```bash
python -m json.tool compile_out/remote_ops.json >/dev/null
python -m json.tool compile_out/schedule.json >/dev/null
python -m json.tool compile_out/schedule_trace.json >/dev/null
python -m json.tool compile_out/entanglement_plan.json >/dev/null
```

## Choosing between CLI commands

| If you need... | Use... |
|---|---|
| inter-QPU graph sanity metrics | `quport topology-info` |
| one globally routed Qiskit circuit | `quport map` |
| repeated global-routing comparisons | `quport bench` |
| topology/port aggregate summaries | `quport sweep` |
| quick makespan estimate | `quport schedule` |
| EPR-pair budget and communication plan | `quport ebits` |
| value of moving qubits between QPUs mid-circuit | `quport migrate` |
| how far a partition is from optimal | `quport optimal` |
| per-QPU split of a globally mapped circuit | `quport split` |
| explicit distributed compile artifacts | `quport compile-dist` |
