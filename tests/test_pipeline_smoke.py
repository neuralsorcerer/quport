# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import numpy as np

pytest.importorskip("qiskit")

from quport.config import LatencyModel, MultiQPUConfig
from quport.pipeline import map_and_transpile, random_benchmark_circuit


def test_map_and_transpile_smoke() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=1,
        intra_topology="ring",
        inter_topology="ring",
    )
    qc = random_benchmark_circuit(n_logical=6, depth=5, seed=1)
    res = map_and_transpile(
        qc, cfg, latency=LatencyModel(), seed=1, strategy="balanced"
    )
    assert res.mapped_circuit.num_qubits == cfg.total_physical_qubits()
    assert res.metrics.depth > 0


def test_public_compilation_and_benchmarks_use_a_falsey_latency_model() -> None:
    from qiskit import QuantumCircuit

    from quport.compiler import compile_distributed
    from quport.pipeline import benchmark_random_circuits, transpile_baseline

    class ZeroLocalLatency(LatencyModel):
        def __bool__(self) -> bool:
            return False

    model = ZeroLocalLatency(oneq=0.0, twoq=0.0, swap=0.0)
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    circuit = QuantumCircuit(1)
    circuit.x(0)

    assert map_and_transpile(circuit, cfg, latency=model, seed=0).cost.local == 0.0
    assert transpile_baseline(circuit, cfg, latency=model, seed=0).cost.local == 0.0
    result = compile_distributed(circuit, cfg, latency=model, seed=0)
    assert result.schedule.makespan == 0.0
    assert result.entanglement_schedule.makespan == 0.0
    (row,) = benchmark_random_circuits(
        cfg, 2, 4, 1, latency=model, strategies=("baseline",)
    )
    assert row["size"] > 0
    assert row["cost_local"] == 0.0


def test_baseline_partition_reports_qpu_assignments() -> None:
    from quport.pipeline import transpile_baseline

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
    )
    qc = random_benchmark_circuit(n_logical=4, depth=1, seed=7)

    res = transpile_baseline(qc, cfg, latency=LatencyModel(), seed=7)

    assert res.partition == [0, 0, 0, 1]
    assert all(0 <= qpu < cfg.n_qpus for qpu in res.partition)


def test_tpccap_sa_layout_uses_idle_comm_ports_for_capacity() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
    )
    qc = random_benchmark_circuit(n_logical=2, depth=0, seed=11)

    res = map_and_transpile(
        qc, cfg, latency=LatencyModel(), seed=11, strategy="tpccap_sa"
    )

    assert len(res.partition) == qc.num_qubits
    assert res.mapped_circuit.num_qubits == cfg.total_physical_qubits()


def test_benchmark_writes_header_for_zero_trials(tmp_path: Path) -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    out = tmp_path / "empty.csv"

    rows = benchmark_random_circuits(
        cfg,
        n_logical=1,
        depth=0,
        trials=0,
        out_csv=str(out),
        strategies=("baseline",),
    )

    assert rows == []
    assert out.read_text(encoding="utf-8").startswith("trial,seed,method,strategy")


@pytest.mark.parametrize("seed", [2**53, 2**64])
def test_benchmark_records_large_seeds_exactly(tmp_path: Path, seed: int) -> None:
    import csv

    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    out = tmp_path / "large-seeds.csv"
    rows = benchmark_random_circuits(
        cfg,
        n_logical=2,
        depth=3,
        trials=2,
        seed=seed,
        out_csv=str(out),
        strategies=("baseline",),
    )

    assert [row["seed"] for row in rows] == [seed, seed + 1]
    with out.open(encoding="utf-8", newline="") as csvfile:
        assert [int(row["seed"]) for row in csv.DictReader(csvfile)] == [seed, seed + 1]


def test_benchmark_checks_capacity_before_generating_a_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quport.pipeline as pipeline

    def unexpected(*args: object) -> None:
        pytest.fail("generated a circuit that could never fit the architecture")

    monkeypatch.setattr(pipeline, "random_benchmark_circuit", unexpected)
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    with pytest.raises(ValueError, match="Logical qubits=3 exceed physical qubits=2"):
        pipeline.benchmark_random_circuits(cfg, n_logical=3, depth=1, trials=1)


def test_benchmark_keeps_a_previous_csv_if_writing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import csv

    from quport.pipeline import benchmark_random_circuits

    def fail(*args: object) -> None:
        raise OSError("CSV write failed")

    out = tmp_path / "previous.csv"
    out.write_text("previous results\n", encoding="utf-8")
    monkeypatch.setattr(csv.DictWriter, "writerows", fail)

    with pytest.raises(OSError, match="CSV write failed"):
        benchmark_random_circuits(
            MultiQPUConfig(), n_logical=0, depth=0, trials=0, out_csv=str(out)
        )

    assert out.read_text(encoding="utf-8") == "previous results\n"
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("width", [0, 4])
def test_qiskit_routing_is_reproducible_with_a_seed_wider_than_64_bits(
    width: int,
) -> None:
    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    seed = 2**65 + 1
    qc = random_benchmark_circuit(width, 4, seed)
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="line",
    )

    first = transpile_baseline(qc, cfg, seed=seed)
    assert first.mapped_circuit == transpile_baseline(qc, cfg, seed=seed).mapped_circuit
    mapped = map_and_transpile(qc, cfg, seed=seed)
    assert mapped.mapped_circuit == map_and_transpile(qc, cfg, seed=seed).mapped_circuit
    compiled = compile_distributed(qc, cfg, seed=seed, strategy="balanced")
    assert (
        compiled.local_routed
        == compile_distributed(qc, cfg, seed=seed, strategy="balanced").local_routed
    )


def test_sweep_writes_reproducible_topology_labels(tmp_path: Path) -> None:
    from quport.pipeline import sweep_topologies

    out = tmp_path / "sweep.csv"

    # One trivial trial: a sweep with no trials writes no summary rows, since a
    # row of zeros would read as a measured cost.
    sweep_topologies(
        n_logical=1,
        depth=0,
        trials=1,
        seed=5,
        out_csv=str(out),
        intra_topologies=("clique",),
        inter_topologies=("switch",),
        comm_ports=(0,),
        compute_per_qpu=1,
        n_qpus=1,
    )

    csv_text = out.read_text(encoding="utf-8")
    assert "intra,inter,ports,method" in csv_text
    assert "clique,switch" in csv_text


def test_benchmark_rejects_negative_trials() -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    with pytest.raises(ValueError, match="trials must be non-negative"):
        benchmark_random_circuits(cfg, n_logical=1, depth=0, trials=-1)


def test_benchmark_rejects_unknown_strategy() -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    with pytest.raises(ValueError, match="Unknown benchmark strategies"):
        benchmark_random_circuits(
            cfg,
            n_logical=1,
            depth=0,
            trials=1,
            strategies=("baseline", "not-a-strategy"),
        )


def test_sweep_writes_header_when_all_configs_are_skipped(tmp_path: Path) -> None:
    from quport.pipeline import sweep_topologies

    out = tmp_path / "skipped.csv"

    sweep_topologies(
        n_logical=2,
        depth=0,
        trials=0,
        seed=5,
        out_csv=str(out),
        intra_topologies=("clique",),
        inter_topologies=("switch",),
        comm_ports=(0,),
        compute_per_qpu=1,
        n_qpus=1,
    )

    assert out.read_text(encoding="utf-8") == (
        "intra,inter,ports,method,swaps_mean,remote_2q_mean,depth_mean,"
        "cost_mean,cost_median,transpile_time_mean\n"
    )


def test_load_config_rejects_non_mapping_json(tmp_path: Path) -> None:
    from quport.config import load_config

    config_path = tmp_path / "bad.json"
    config_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a mapping/object"):
        load_config(str(config_path))


def test_load_config_rejects_unknown_fields(tmp_path: Path) -> None:
    from quport.config import load_config

    config_path = tmp_path / "bad.json"
    config_path.write_text('{"n_qpus": 2, "unknown": 3}', encoding="utf-8")

    with pytest.raises(ValueError, match="unknown field"):
        load_config(str(config_path))


def test_optional_module_available_handles_missing_parent() -> None:
    from quport.config import optional_module_available

    assert optional_module_available("quport_missing_dependency.child") is False


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_logical": -1, "depth": 0, "seed": 1}, "n_logical must be non-negative"),
        (
            {"n_logical": True, "depth": 0, "seed": 1},
            "n_logical must be a non-negative integer",
        ),
        ({"n_logical": 1, "depth": -1, "seed": 1}, "depth must be non-negative"),
        ({"n_logical": 1, "depth": 0, "seed": -1}, "seed must be non-negative"),
    ],
)
def test_random_benchmark_circuit_rejects_invalid_integer_inputs(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        random_benchmark_circuit(**kwargs)  # type: ignore[arg-type]


def test_benchmark_rejects_string_strategy_sequence() -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    with pytest.raises(ValueError, match="strategies must be a sequence of strings"):
        benchmark_random_circuits(
            cfg,
            n_logical=1,
            depth=0,
            trials=0,
            strategies="baseline",
        )


def test_benchmark_rejects_non_sequence_strategies() -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    with pytest.raises(ValueError, match="strategies must be a sequence of strings"):
        benchmark_random_circuits(
            cfg,
            n_logical=1,
            depth=0,
            trials=0,
            strategies=None,  # type: ignore[arg-type]
        )


def test_benchmark_rejects_non_string_strategy_entry() -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    with pytest.raises(ValueError, match=r"strategies\[1\] must be a string"):
        benchmark_random_circuits(
            cfg,
            n_logical=1,
            depth=0,
            trials=0,
            strategies=("baseline", 1),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_qpus": 0}, "n_qpus must be positive"),
        ({"compute_per_qpu": -1}, "compute_per_qpu must be non-negative"),
        ({"inter_degree": -1}, "inter_degree must be non-negative"),
        ({"comm_ports": (True,)}, r"comm_ports\[0\] must be a non-negative integer"),
        ({"comm_ports": 1}, "comm_ports must be a sequence"),
        ({"intra_topologies": "clique"}, "intra_topologies must be a sequence"),
        (
            {"inter_topologies": ("switch", 3)},
            r"inter_topologies\[1\] must be a string",
        ),
        ({"intra_topologies": ("typo",)}, r"Unknown intra_topologies\[0\]"),
        (
            {"n_logical": 3, "trials": 1, "inter_topologies": ("typo",)},
            r"Unknown inter_topologies\[0\]",
        ),
    ],
)
def test_sweep_rejects_invalid_api_inputs(
    tmp_path: Path, kwargs: dict[str, object], match: str
) -> None:
    from quport.pipeline import sweep_topologies

    base: dict[str, object] = {
        "n_logical": 1,
        "depth": 0,
        "trials": 0,
        "seed": 1,
        "out_csv": str(tmp_path / "out.csv"),
        "intra_topologies": ("clique",),
        "inter_topologies": ("switch",),
        "comm_ports": (0,),
        "compute_per_qpu": 1,
        "n_qpus": 1,
        "inter_degree": 0,
    }
    base.update(kwargs)

    with pytest.raises(ValueError, match=match):
        sweep_topologies(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [-1, True])
def test_mapping_entrypoints_reject_invalid_optional_seeds(seed: object) -> None:
    from quport.pipeline import transpile_baseline

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    qc = random_benchmark_circuit(n_logical=1, depth=0, seed=0)

    with pytest.raises(ValueError, match="seed"):
        map_and_transpile(qc, cfg, seed=seed)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        transpile_baseline(qc, cfg, seed=seed)  # type: ignore[arg-type]


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize(
    ("strategy", "decay", "message"),
    [
        ("unknown", 1.0, "Unknown strategy"),
        ([], 1.0, "Unknown strategy"),
        ("tpccap", 1.5, "temporal_decay"),
    ],
)
def test_mapping_strategies_are_validated_before_basis_translation(
    distributed: bool, strategy: object, decay: float, message: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate

    from quport.compiler import compile_distributed

    qc = QuantumCircuit(1)
    qc.append(Gate("opaque_unsupported", 1, []), [0])
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    run = compile_distributed if distributed else map_and_transpile
    with pytest.raises(ValueError, match=message):
        run(qc, cfg, strategy=strategy, temporal_decay=decay)  # type: ignore[arg-type]


def test_benchmark_supports_tpccap_sa_strategy() -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
    )

    rows = benchmark_random_circuits(
        cfg,
        n_logical=3,
        depth=1,
        trials=1,
        seed=2,
        strategies=("tpccap_sa",),
    )

    assert len(rows) == 1
    assert rows[0]["strategy"] == "tpccap_sa"
    assert rows[0]["method"] == 3.0


def test_sweep_can_include_tpccap_sa_strategy(tmp_path: Path) -> None:
    from quport.pipeline import sweep_topologies

    out = tmp_path / "sweep_tpccap_sa.csv"

    sweep_topologies(
        n_logical=1,
        depth=0,
        trials=1,
        seed=5,
        out_csv=str(out),
        intra_topologies=("clique",),
        inter_topologies=("switch",),
        comm_ports=(0,),
        compute_per_qpu=1,
        n_qpus=1,
        strategies=("tpccap_sa",),
    )

    rows = out.read_text(encoding="utf-8").splitlines()[1:]
    assert [row.split(",")[3] for row in rows] == ["3.0"]


def test_benchmark_preserves_requested_strategy_order() -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
    )

    rows = benchmark_random_circuits(
        cfg,
        n_logical=3,
        depth=0,
        trials=1,
        seed=4,
        strategies=("tpccap_sa", "baseline"),
    )

    assert [row["strategy"] for row in rows] == ["tpccap_sa", "baseline"]
    assert [row["method"] for row in rows] == [3.0, 0.0]


@pytest.mark.parametrize(
    ("strategies", "match"),
    [
        ((), "at least one strategy"),
        (("baseline", "baseline"), "duplicate strategies: baseline"),
        (("not-a-strategy",), "Unknown benchmark strategies: not-a-strategy"),
    ],
)
def test_benchmark_rejects_invalid_strategy_sequences(
    strategies: tuple[str, ...], match: str
) -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    with pytest.raises(ValueError, match=match):
        benchmark_random_circuits(
            cfg,
            n_logical=1,
            depth=0,
            trials=0,
            strategies=strategies,
        )


@pytest.mark.parametrize(
    ("strategies", "match"),
    [
        ((), "at least one strategy"),
        (("tpccap", "tpccap"), "duplicate strategies: tpccap"),
        (("bad",), "Unknown sweep strategies: bad"),
    ],
)
def test_sweep_rejects_invalid_strategy_sequences(
    tmp_path: Path, strategies: tuple[str, ...], match: str
) -> None:
    from quport.pipeline import sweep_topologies

    with pytest.raises(ValueError, match=match):
        sweep_topologies(
            n_logical=1,
            depth=0,
            trials=0,
            seed=5,
            out_csv=str(tmp_path / "sweep.csv"),
            intra_topologies=("clique",),
            inter_topologies=("switch",),
            comm_ports=(0,),
            compute_per_qpu=1,
            n_qpus=1,
            strategies=strategies,
        )


def test_benchmark_supports_cluster_strategy(tmp_path: Path) -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    out = tmp_path / "cluster.csv"

    rows = benchmark_random_circuits(
        cfg,
        n_logical=1,
        depth=0,
        trials=1,
        out_csv=str(out),
        strategies=("cluster",),
    )

    assert len(rows) == 1
    assert rows[0]["strategy"] == "cluster"
    assert rows[0]["method"] == 4.0
    assert "cluster" in out.read_text(encoding="utf-8")


def test_benchmark_method_labels_are_stable_copy() -> None:
    from quport.pipeline import benchmark_method_labels

    labels = benchmark_method_labels()
    labels[4.0] = "mutated"

    assert benchmark_method_labels()[4.0] == "cluster"


def test_sweep_supports_cluster_strategy(tmp_path: Path) -> None:
    from quport.pipeline import sweep_topologies

    out = tmp_path / "sweep_cluster.csv"

    sweep_topologies(
        n_logical=1,
        depth=0,
        trials=1,
        seed=5,
        out_csv=str(out),
        intra_topologies=("clique",),
        inter_topologies=("switch",),
        comm_ports=(0,),
        compute_per_qpu=1,
        n_qpus=1,
        strategies=("cluster",),
    )

    header, *rows = out.read_text(encoding="utf-8").splitlines()
    assert header == (
        "intra,inter,ports,method,swaps_mean,remote_2q_mean,depth_mean,"
        "cost_mean,cost_median,transpile_time_mean"
    )
    # A one-qubit, depth-0 circuit: nothing to swap, route, or pay for.
    assert len(rows) == 1
    assert rows[0].startswith("clique,switch,0.0,4.0,0.0,0.0,0.0,0.0,0.0,")


def test_sweep_with_zero_trials_writes_no_summary_rows(tmp_path: Path) -> None:
    """No trials means no sample; a row of zeros would read as a measured cost.

    ``benchmark_random_circuits`` writes only its header in the same case.
    """
    from quport.pipeline import sweep_topologies

    out = tmp_path / "sweep_empty.csv"

    sweep_topologies(
        n_logical=1,
        depth=0,
        trials=0,
        seed=5,
        out_csv=str(out),
        intra_topologies=("clique",),
        inter_topologies=("switch",),
        comm_ports=(0,),
        compute_per_qpu=1,
        n_qpus=1,
        strategies=("cluster",),
    )

    assert out.read_text(encoding="utf-8") == (
        "intra,inter,ports,method,swaps_mean,remote_2q_mean,depth_mean,"
        "cost_mean,cost_median,transpile_time_mean\n"
    )


def test_benchmark_preserves_cluster_strategy_order() -> None:
    from quport.pipeline import benchmark_random_circuits

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)

    rows = benchmark_random_circuits(
        cfg,
        n_logical=1,
        depth=0,
        trials=1,
        seed=4,
        strategies=("cluster", "baseline"),
    )

    assert [row["strategy"] for row in rows] == ["cluster", "baseline"]
    assert [row["method"] for row in rows] == [4.0, 0.0]


@pytest.mark.parametrize("strategy", ["balanced", "cluster", "tpccap", "tpccap_sa"])
@pytest.mark.parametrize("intra_topology", ["line", "ring", "grid2d"])
def test_mapped_circuit_respects_coupling_map_and_preserves_the_unitary(
    strategy: str, intra_topology: str
) -> None:
    """Global mapping must be legal on the device *and* semantics-preserving.

    Every two-qubit operation has to land on a real directed coupling-map edge,
    and undoing the transpiler's layout must recover the input circuit's unitary
    (padded with identity on the ancilla qubits).
    """
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        intra_topology=intra_topology,
        inter_topology="switch",
        optimization_level=1,
    )
    arch = MultiQPUArchitecture(cfg)
    circuit = random_benchmark_circuit(n_logical=3, depth=3, seed=4)

    mapped = map_and_transpile(circuit, cfg, seed=4, strategy=strategy).mapped_circuit

    edges = set(arch.build_coupling_map().get_edges())
    position = {qubit: index for index, qubit in enumerate(mapped.qubits)}
    for instruction in mapped.data:
        if getattr(instruction.operation, "_directive", False):
            continue
        if len(instruction.qubits) == 2:
            pair = tuple(position[qubit] for qubit in instruction.qubits)
            assert pair in edges, f"{instruction.operation.name} on non-edge {pair}"

    padded = QuantumCircuit(mapped.num_qubits)
    padded.compose(circuit, qubits=list(range(circuit.num_qubits)), inplace=True)
    assert Operator.from_circuit(mapped).equiv(Operator(padded))


def test_transpile_baseline_reports_partition_cut_as_not_applicable() -> None:
    """The baseline does no partitioning, so its cut is the -1 sentinel.

    Reporting 0.0 instead would read as a genuinely perfect partition in the
    benchmark CSV.
    """
    from quport.pipeline import transpile_baseline

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
        optimization_level=0,
    )
    result = transpile_baseline(random_benchmark_circuit(4, 3, 1), cfg, seed=1)

    assert result.partition_cut == -1.0
    assert result.strategy == "baseline"
    assert result.partition_diagnostics is None


def test_sweep_means_are_averaged_over_that_strategy_only(tmp_path: Path) -> None:
    """Each summary row averages its own strategy's trials, not every row.

    Dividing by the whole snapshot would scale every mean down by the number of
    strategies in the sweep.
    """
    import csv
    import statistics

    from quport.config import LatencyModel
    from quport.pipeline import (
        _BENCHMARK_METHOD_IDS,
        benchmark_random_circuits,
        sweep_topologies,
    )

    out = tmp_path / "sweep.csv"
    strategies = ("balanced", "cluster")
    kwargs = dict(n_logical=4, depth=2, trials=3, seed=5)

    sweep_topologies(
        out_csv=str(out),
        intra_topologies=("clique",),
        inter_topologies=("switch",),
        comm_ports=(1,),
        compute_per_qpu=3,
        n_qpus=4,
        strategies=strategies,
        **kwargs,
    )

    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
        inter_degree=2,
    )
    trials = benchmark_random_circuits(
        cfg=cfg, latency=LatencyModel(), out_csv=None, strategies=strategies, **kwargs
    )

    with out.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(strategies)
    for strategy in strategies:
        own = [r for r in trials if r["strategy"] == strategy]
        assert len(own) == kwargs["trials"]
        row = next(
            r for r in rows if float(r["method"]) == _BENCHMARK_METHOD_IDS[strategy]
        )
        for csv_key, trial_key in (
            ("swaps_mean", "swaps"),
            ("remote_2q_mean", "remote_2q"),
            ("depth_mean", "depth"),
            ("cost_mean", "cost_total"),
        ):
            expected = statistics.mean(float(r[trial_key]) for r in own)
            assert float(row[csv_key]) == pytest.approx(expected)

        expected_median = statistics.median(float(r["cost_total"]) for r in own)
        assert float(row["cost_median"]) == pytest.approx(expected_median)


def _tpccap_partition_for(strategy: str, temporal_decay: float | None) -> list[int]:
    from quport.pipeline import map_and_transpile, random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="ring",
        optimization_level=0,
    )
    circuit = random_benchmark_circuit(n_logical=10, depth=8, seed=4)
    return map_and_transpile(
        circuit, cfg, seed=4, strategy=strategy, temporal_decay=temporal_decay
    ).partition


def test_temporal_decay_default_preserves_the_historical_weighting() -> None:
    """`None` must reproduce the shipped per-strategy behaviour exactly.

    Historically `tpccap` used uniform interaction counts while `tpccap_sa` used
    a decay of 0.98. That asymmetry is preserved by default so existing
    benchmark numbers do not move.
    """
    assert _tpccap_partition_for("tpccap", None) == _tpccap_partition_for("tpccap", 1.0)
    assert _tpccap_partition_for("tpccap_sa", None) == _tpccap_partition_for(
        "tpccap_sa", 0.98
    )


def test_temporal_decay_applies_to_both_topology_aware_strategies() -> None:
    """An explicit value weights `tpccap` and `tpccap_sa` the same way.

    That is what makes a comparison between them an ablation of the annealing
    rather than of the annealing plus a different objective input.
    """
    # tpccap_sa defaults to 0.98, so asking for uniform weights must change it.
    assert _tpccap_partition_for("tpccap_sa", 1.0) != _tpccap_partition_for(
        "tpccap_sa", None
    )
    # tpccap defaults to uniform, so asking for decay must change it.
    assert _tpccap_partition_for("tpccap", 0.5) != _tpccap_partition_for("tpccap", None)


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.5, float("nan"), float("inf"), True])
def test_temporal_decay_rejects_values_outside_the_valid_range(bad: object) -> None:
    from quport.pipeline import map_and_transpile, random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        optimization_level=0,
    )
    circuit = random_benchmark_circuit(n_logical=3, depth=2, seed=0)

    with pytest.raises(ValueError, match="temporal_decay"):
        map_and_transpile(
            circuit, cfg, seed=0, strategy="tpccap", temporal_decay=bad  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("strategy", ["balanced", "cluster"])
def test_temporal_decay_does_not_affect_non_topology_strategies(strategy: str) -> None:
    assert _tpccap_partition_for(strategy, None) == _tpccap_partition_for(strategy, 0.5)


@pytest.mark.parametrize("strategy", ["balanced", "cluster"])
def test_temporal_decay_is_ignored_not_rejected_for_strategies_that_skip_it(
    strategy: str,
) -> None:
    """Validation timing must match `compile_distributed`.

    That function deliberately ignores an out-of-range decay for strategies
    which never consult it; the same argument on the same kind of call should
    not behave differently here.
    """
    from quport.compiler import compile_distributed
    from quport.pipeline import map_and_transpile, random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        optimization_level=0,
    )
    circuit = random_benchmark_circuit(n_logical=3, depth=2, seed=0)

    mapped = map_and_transpile(
        circuit, cfg, seed=0, strategy=strategy, temporal_decay=1.5
    )
    assert mapped.strategy == strategy

    distributed = compile_distributed(
        circuit, cfg, seed=0, strategy=strategy, temporal_decay=1.5
    )
    assert distributed.strategy == strategy


def test_temporal_decay_of_one_matches_uniform_interaction_counts() -> None:
    """`decay = 1.0` gives `1.0 ** t == 1.0`, i.e. exactly the plain counts."""
    from quport.interaction import extract_temporal_twoq_weights, extract_twoq_weights
    from quport.pipeline import _translate_to_basis, random_benchmark_circuit

    cfg = MultiQPUConfig()
    circuit = _translate_to_basis(
        random_benchmark_circuit(n_logical=8, depth=6, seed=2), cfg.basis_gates, 2
    )

    uniform = {
        key: float(value) for key, value in extract_twoq_weights(circuit).items()
    }
    decayed = {
        key: float(value)
        for key, value in extract_temporal_twoq_weights(circuit, decay=1.0).items()
    }

    assert uniform == decayed


@pytest.mark.parametrize("trials", [4, 5])
def test_sweep_reports_a_real_cost_median(tmp_path: Path, trials: int) -> None:
    """The median column earns its place only if it can disagree with the mean.

    Estimated cost is heavily skewed across random circuits, which is why both are
    reported: a few hard instances can pull the mean past the median far enough to
    reverse which strategy looks better.

    Both parities are covered because they take different branches -- an even count
    averages the two middle values -- and the comparison is against
    `statistics.median`, which also sorts, so an unsorted implementation fails here
    rather than only on inputs that happen to arrive ordered.
    """
    import csv
    import statistics

    from quport.config import LatencyModel
    from quport.pipeline import (
        _BENCHMARK_METHOD_IDS,
        benchmark_random_circuits,
        sweep_topologies,
    )

    out = tmp_path / "sweep.csv"
    strategies = ("baseline", "tpccap")
    kwargs = dict(n_logical=6, depth=6, trials=trials, seed=0)

    sweep_topologies(
        out_csv=str(out),
        intra_topologies=("clique",),
        inter_topologies=("switch",),
        comm_ports=(1,),
        compute_per_qpu=3,
        n_qpus=3,
        strategies=strategies,
        **kwargs,
    )

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
    )
    rows = benchmark_random_circuits(
        cfg, latency=LatencyModel(), strategies=strategies, **kwargs
    )

    with out.open(newline="", encoding="utf-8") as handle:
        summary = list(csv.DictReader(handle))
    assert len(summary) == len(strategies)

    disagreed = False
    for strategy in strategies:
        row = next(
            r for r in summary if float(r["method"]) == _BENCHMARK_METHOD_IDS[strategy]
        )
        own = [float(r["cost_total"]) for r in rows if r["strategy"] == strategy]
        assert len(own) == trials
        assert float(row["cost_median"]) == pytest.approx(statistics.median(own))
        assert float(row["cost_mean"]) == pytest.approx(statistics.mean(own))
        if float(row["cost_median"]) != pytest.approx(float(row["cost_mean"])):
            disagreed = True

    assert disagreed, "expected the median and mean to differ on at least one row"


@pytest.mark.parametrize("entry", ["map_and_transpile", "transpile_baseline"])
def test_global_routing_refuses_a_machine_it_cannot_route_on(entry: str) -> None:
    """With no comm ports no path joins the QPUs, and Qiskit failed deep inside."""
    from qiskit import QuantumCircuit

    from quport.pipeline import transpile_baseline

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0, optimization_level=0
    )
    qc = QuantumCircuit(4)
    for qubit in range(3):
        qc.cx(qubit, qubit + 1)

    with pytest.raises(ValueError, match="global routing cannot connect QPUs"):
        if entry == "map_and_transpile":
            map_and_transpile(qc, cfg, seed=0)
        else:
            transpile_baseline(qc, cfg, seed=0)


def test_global_routing_accepts_a_disconnected_machine_it_does_not_route_across() -> (
    None
):
    """Only operations whose operands land in different parts are refused."""
    from qiskit import QuantumCircuit

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0, optimization_level=0
    )
    qc = QuantumCircuit(2)
    qc.cx(0, 1)

    res = map_and_transpile(qc, cfg, seed=0, strategy="cluster")
    assert res.metrics.remote_2q == 0


def test_sweep_names_a_setting_global_routing_cannot_connect(tmp_path: Path) -> None:
    """The failure says which setting of the grid could not be routed."""
    from quport.pipeline import sweep_topologies

    out = tmp_path / "sweep.csv"
    with pytest.raises(
        ValueError,
        match=r"\(intra=clique, inter=ring, ports=0\): global routing cannot connect",
    ):
        sweep_topologies(
            n_logical=4,
            depth=3,
            trials=1,
            seed=0,
            out_csv=str(out),
            intra_topologies=("clique",),
            inter_topologies=("ring",),
            comm_ports=(1, 0),
            compute_per_qpu=2,
            n_qpus=2,
        )
    assert not out.exists()


def test_a_zero_qubit_benchmark_circuit_is_empty_and_maps() -> None:
    from quport.compiler import compile_distributed

    qc = random_benchmark_circuit(n_logical=0, depth=5, seed=0)
    assert qc.num_qubits == 0
    assert qc.size() == 0

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1, optimization_level=0
    )
    assert map_and_transpile(qc, cfg, seed=0).metrics.remote_2q == 0
    assert compile_distributed(qc, cfg, seed=0).routed_remote_ops == []


@pytest.mark.parametrize("compute_qubits", [0, 2])
def test_classical_only_mapping_preserves_stores_and_the_empty_input_layout(
    compute_qubits: int,
) -> None:
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr

    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(
        QuantumRegister(0, "q"), ClassicalRegister(2, "q_1"), global_phase=0.25
    )
    qc.store(qc.clbits[0], True)
    with qc.if_test(expr.lift(qc.clbits[0])):
        qc.store(qc.clbits[1], True)
    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=compute_qubits, comm_qubits_per_qpu=0
    )

    for run in (map_and_transpile, transpile_baseline):
        mapped = run(qc, cfg, seed=0).mapped_circuit
        assert mapped.num_qubits == cfg.total_physical_qubits()
        assert mapped.global_phase == 0.25
        assert mapped.clbits == qc.clbits
        assert list(mapped.data) == list(qc.data)
        if compute_qubits:
            assert mapped.layout.initial_index_layout(filter_ancillas=True) == []
            assert mapped.layout.final_index_layout() == []


def test_zero_qubit_architecture_keeps_local_classical_control() -> None:
    from qiskit import QuantumCircuit

    from quport.compiler import compile_distributed

    qc = QuantumCircuit(0, 1, global_phase=0.125)
    with qc.if_test((qc.clbits[0], 0)):
        with qc.box():
            pass
    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=0, comm_qubits_per_qpu=0)

    result = compile_distributed(qc, cfg, seed=0)

    assert result.partition == []
    assert result.routed_remote_ops == []
    assert result.local_metrics == {0: {"if_else": 1, "box": 1}, 1: {}}
    assert result.local_routed[0].num_qubits == 0
    assert result.local_routed[0].global_phase == 0.125
    assert result.local_routed[1].global_phase == 0.0


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("routing_method", "missing_plugin", "routing_method"),
        ("basis_gates", ("x", "ccx"), "basis_gates entry 'ccx'"),
    ],
)
def test_zero_quantum_wires_still_require_valid_routing_settings(
    key: str, value: object, message: str
) -> None:
    from qiskit import QuantumCircuit

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=0,
        comm_qubits_per_qpu=0,
        **{key: value},  # type: ignore[arg-type]
    )
    qc = QuantumCircuit(0)
    for run in (map_and_transpile, transpile_baseline, compile_distributed):
        with pytest.raises(ValueError, match=message):
            run(qc, cfg, seed=0)


def test_zero_quantum_wire_compilation_validates_its_own_layout_method() -> None:
    from qiskit import QuantumCircuit

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=0,
        comm_qubits_per_qpu=0,
        layout_method="missing_plugin",
    )
    qc = QuantumCircuit(0)
    for run in (map_and_transpile, transpile_baseline):
        with pytest.raises(ValueError, match="layout_method"):
            run(qc, cfg, seed=0)
    assert compile_distributed(qc, cfg, seed=0).partition == []


@pytest.mark.parametrize(
    ("n_logical", "strategies"),
    [(1, ("baseline", "balanced", "tpccap")), (4, ("baseline",))],
)
def test_sweep_runs_a_disconnected_setting_its_circuits_never_cross(
    tmp_path: Path, n_logical: int, strategies: tuple[str, ...]
) -> None:
    """One qubit has nothing to route; the identity layout keeps four on QPU 0."""
    from quport.pipeline import benchmark_random_circuits, sweep_topologies

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        inter_topology="ring",
    )
    assert benchmark_random_circuits(
        cfg, n_logical, 5, 2, seed=0, strategies=strategies
    )

    out = tmp_path / "sweep.csv"
    sweep_topologies(
        n_logical=n_logical,
        depth=5,
        trials=2,
        seed=0,
        out_csv=str(out),
        intra_topologies=("line",),
        inter_topologies=("ring",),
        comm_ports=(0,),
        compute_per_qpu=4,
        n_qpus=2,
        strategies=strategies,
    )
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1 + len(strategies)


def _disconnected_cfg(**overrides: object) -> MultiQPUConfig:
    settings: dict[str, object] = dict(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        basis_gates=("rz", "sx", "x", "cx", "if_else", "measure"),
    )
    settings.update(overrides)
    return MultiQPUConfig(**settings)  # type: ignore[arg-type]


def test_global_routing_accepts_a_block_that_only_acts_locally_on_each_side() -> None:
    """A control-flow block spans both QPUs but couples nothing across them."""
    from qiskit import QuantumCircuit

    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(4, 1)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
        qc.x(2)

    cfg = _disconnected_cfg()
    assert (
        transpile_baseline(qc, cfg, seed=0).mapped_circuit.count_ops()["if_else"] == 1
    )
    assert map_and_transpile(qc, cfg, seed=0, strategy="cluster").partition == [
        0,
        0,
        1,
        1,
    ]


def test_global_routing_explains_a_gate_inside_a_block_it_cannot_route() -> None:
    from qiskit import QuantumCircuit

    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(4, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.cx(1, 2)

    with pytest.raises(ValueError, match=r"cannot connect QPUs \[0, 1\]"):
        transpile_baseline(qc, _disconnected_cfg(), seed=0)


@pytest.mark.parametrize("entry", ["baseline", "map"])
@pytest.mark.parametrize("loop_exit", [None, "break_loop", "continue_loop"])
def test_global_routing_rejects_a_disconnected_gate_left_in_a_loop(
    entry: str, loop_exit: str | None
) -> None:
    """A loop can survive Qiskit's routing with a gate on isolated qubits."""
    from qiskit import QuantumCircuit

    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(2, 1)
    with qc.for_loop(range(1)):
        qc.cx(0, 1)
        qc.measure(0, 0)
        if loop_exit is not None:
            getattr(qc, loop_exit)()

    cfg = _disconnected_cfg(compute_qubits_per_qpu=1, optimization_level=0)
    transpile = transpile_baseline if entry == "baseline" else map_and_transpile
    with pytest.raises(ValueError, match=r"cannot connect QPUs \[0, 1\]"):
        transpile(qc, cfg, seed=0)


def test_global_routing_allows_an_early_exit_on_both_isolated_qubits() -> None:
    from qiskit import QuantumCircuit

    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(2)
    with qc.for_loop(range(1)):
        qc.x(0)
        qc.x(1)
        qc.break_loop()

    cfg = _disconnected_cfg(compute_qubits_per_qpu=1, optimization_level=0)
    mapped = transpile_baseline(qc, cfg, seed=0).mapped_circuit
    (loop,) = mapped.data
    (body,) = loop.operation.blocks
    assert body.count_ops() == {"x": 2, "break_loop": 1}


@pytest.mark.parametrize("entry", ["baseline", "map"])
@pytest.mark.parametrize(
    "kind",
    ["if_else", "computed_if", "switch_case", "for_loop", "while_loop", "loop_tail"],
)
def test_global_routing_prunes_dead_gates_across_disconnected_qpus(
    entry: str, kind: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ControlFlowOp
    from qiskit.circuit.classical import expr

    from quport.metrics import count_ops
    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(2)
    qc.x(0)
    if kind in ("if_else", "computed_if"):
        condition = expr.equal(0, 1) if kind == "computed_if" else expr.lift(False)
        with qc.if_test(condition) as otherwise:
            qc.cx(0, 1)
        with otherwise:
            qc.x(1)
    elif kind == "switch_case":
        with qc.switch(expr.lift(2)) as case:
            with case(1):
                qc.cx(0, 1)
            with case(case.DEFAULT):
                qc.x(1)
    elif kind == "while_loop":
        with qc.while_loop(expr.lift(False)):
            qc.cx(0, 1)
    else:
        with qc.for_loop(range(int(kind == "loop_tail"))):
            if kind == "loop_tail":
                with qc.if_test(expr.lift(True)):
                    qc.continue_loop()
            qc.cx(0, 1)

    compile_circuit = transpile_baseline if entry == "baseline" else map_and_transpile
    cfg = _disconnected_cfg(compute_qubits_per_qpu=1, optimization_level=0)
    result = compile_circuit(qc, cfg, seed=0)
    (control,) = [
        item.operation
        for item in result.mapped_circuit.data
        if isinstance(item.operation, ControlFlowOp)
    ]
    assert control.name == qc.data[1].operation.name
    assert count_ops(qc)["cx"] == 1
    assert count_ops(result.mapped_circuit)["cx"] == 0
    assert result.metrics.n_2q == 0
    assert result.metrics.n_1q == 1 + int(
        kind in ("if_else", "computed_if", "switch_case")
    )


def test_global_routing_pruning_respects_custom_control_flow() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import IfElseOp
    from qiskit.circuit.classical import expr

    from quport.pipeline import _prune_unreachable_routing_work

    class CopyingIf(IfElseOp):
        @property
        def blocks(self) -> tuple[QuantumCircuit, ...]:
            return tuple(block.copy() for block in super().blocks)

    body = QuantumCircuit(2)
    body.cx(0, 1)
    qc = QuantumCircuit(2)
    qc.append(CopyingIf(expr.lift(True), body), qc.qubits, copy=False)

    assert type(qc.data[0].operation) is CopyingIf
    assert _prune_unreachable_routing_work(qc) is qc


def test_global_routing_explains_a_box_qiskit_panics_on() -> None:
    """Qiskit's SABRE router panics, rather than raising, on a box whose gates
    span disconnected QPUs, and the Rust panic reached the caller as is."""
    from qiskit import QuantumCircuit

    from quport.pipeline import map_and_transpile, transpile_baseline

    qc = QuantumCircuit(4)
    with qc.box():
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.cx(2, 3)
        qc.cx(3, 0)

    with pytest.raises(ValueError, match="cannot connect QPUs"):
        transpile_baseline(qc, _disconnected_cfg(), seed=0)
    with pytest.raises(ValueError, match="cannot connect QPUs"):
        map_and_transpile(qc, _disconnected_cfg(), seed=0, strategy="balanced")


def test_global_routing_leaves_a_gate_qiskit_optimizes_away_to_qiskit() -> None:
    """A self-cancelling pair across the gap never reaches routing at level 3."""
    from qiskit import QuantumCircuit

    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(1, 2)

    mapped = transpile_baseline(qc, _disconnected_cfg(optimization_level=3), seed=0)
    assert mapped.metrics.remote_2q == 0


def test_a_config_holding_numpy_integers_compiles_everywhere() -> None:
    """Validators accepted it, but the partitioners require a plain int."""
    import numpy as np

    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(
        n_qpus=np.int64(2),  # type: ignore[arg-type]
        compute_qubits_per_qpu=np.int32(3),  # type: ignore[arg-type]
        comm_qubits_per_qpu=np.uint8(1),  # type: ignore[arg-type]
        link_capacity=np.int64(2),  # type: ignore[arg-type]
    )
    assert type(cfg.n_qpus) is int and type(cfg.comm_qubits_per_qpu) is int

    qc = random_benchmark_circuit(n_logical=4, depth=4, seed=0)
    for strategy in ("balanced", "cluster", "ebit", "tpccap", "tpccap_sa"):
        map_and_transpile(qc, cfg, seed=0, strategy=strategy)
    compile_distributed(qc, cfg, seed=0)

    with pytest.raises(ValueError, match="n_qpus"):
        map_and_transpile(qc, MultiQPUConfig(n_qpus=True), seed=0)  # type: ignore[arg-type]


def test_basis_translation_keeps_a_custom_gate_that_shares_a_standard_name() -> None:
    """Qiskit translates by name: a custom ``swap`` that is one CX became three."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import _translate_to_basis

    swap_body = QuantumCircuit(2, name="swap")
    swap_body.cx(0, 1)
    rzz_body = QuantumCircuit(2, name="rzz")  # no parameter, unlike Qiskit's rzz
    rzz_body.cz(0, 1)
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(swap_body.to_gate(), [0, 1])
    qc.append(rzz_body.to_gate(), [1, 2])
    expected = QuantumCircuit(3)
    expected.x(0)
    expected.cx(0, 1)
    expected.cz(1, 2)

    translated = _translate_to_basis(qc, ("rz", "sx", "x", "cx"), 0)
    assert not translated.parameters
    assert Operator(translated).equiv(Operator(expected))

    cfg = MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    compiled = compile_distributed(qc, cfg, seed=0)
    assert not compiled.basis_circuit.parameters
    assert Operator(compiled.basis_circuit).equiv(Operator(expected))


@pytest.mark.parametrize("gate_name", ["x", "phase_gate"])
@pytest.mark.parametrize("exit_name", ["break_loop", "continue_loop"])
def test_custom_gate_phases_follow_loop_exits_in_basis_and_local_routing(
    gate_name: str, exit_name: str
) -> None:
    from numpy.testing import assert_allclose
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed

    angle = Parameter("angle")
    qc = QuantumCircuit(1, 1)
    with qc.for_loop(range(2)) as index:
        with qc.if_test((qc.clbits[0], True)):
            getattr(qc, exit_name)()
        inner = QuantumCircuit(1, name=gate_name, global_phase=(angle + index) / 2)
        inner.h(0)
        outer = QuantumCircuit(1, name="wrapper", global_phase=1e-15)
        outer.append(inner.to_gate(), [0])
        qc.append(outer.to_gate(), [0])

    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
    )
    compiled = compile_distributed(qc, cfg, seed=0)
    expected = QuantumCircuit(1, global_phase=0.7 + 1e-15)
    expected.h(0)
    for circuit in (compiled.basis_circuit, compiled.local_routed[0]):
        (loop,) = circuit.data
        (body,) = loop.operation.blocks
        exit_branch, *tail = body.data
        assert body.global_phase == 0.0
        assert exit_branch.operation.name == "if_else"
        (exit_body,) = exit_branch.operation.blocks
        assert exit_body.data[0].operation.name == exit_name
        assert any(
            type(item.operation) is GlobalPhaseGate
            and item.operation.params[0] == 1e-15
            for item in tail
        )
        reached_call = body.copy_empty_like()
        for item in tail:
            reached_call.append(item)
        bound = reached_call.assign_parameters({angle: 0.4, index: 1})
        assert_allclose(Operator(bound).data, Operator(expected).data, atol=1e-12)


@pytest.mark.parametrize("ctrl_state", [0, 1])
def test_controlled_custom_gate_keeps_its_relative_phase_after_a_loop_exit(
    ctrl_state: int,
) -> None:
    from numpy.testing import assert_allclose
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    definition = QuantumCircuit(1, name="phased", global_phase=0.375)
    definition.h(0)
    gate = definition.to_gate().control(ctrl_state=ctrl_state, annotated=False)
    qc = QuantumCircuit(2, 1)
    with qc.for_loop(range(2)):
        with qc.if_test((qc.clbits[0], True)):
            qc.break_loop()
        qc.append(gate, [0, 1])

    translated = _translate_to_basis(qc, ("u", "cx"), 0)
    (loop,) = translated.data
    (body,) = loop.operation.blocks
    branch, *tail = body.data
    assert body.global_phase == 0.0
    assert branch.operation.name == "if_else"
    reached_gate = body.copy_empty_like()
    for item in tail:
        reached_gate.append(item)
    assert_allclose(Operator(reached_gate).data, Operator(gate).data, atol=1e-12)


@pytest.mark.parametrize("scope", ["top level", "branch", "after exit"])
@pytest.mark.parametrize("modifier", ["control", "open control", "inverse", "power"])
def test_basis_translation_keeps_a_raw_phase_under_gate_modifiers(
    scope: str, modifier: str
) -> None:
    from numpy.testing import assert_allclose
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    definition = QuantumCircuit(1, name="phaseful")
    definition.append(GlobalPhaseGate(1e16), [])
    definition.h(0)
    wrapper = QuantumCircuit(1, name="wrapper")
    wrapper.append(definition.to_gate(), [0])
    modifiers = {
        "control": ControlModifier(1, 1),
        "open control": ControlModifier(1, 0),
        "inverse": InverseModifier(),
        "power": PowerModifier(2),
    }
    gate = AnnotatedOperation(wrapper.to_gate(), modifiers[modifier])
    circuit = QuantumCircuit(gate.num_qubits, 1)
    if scope == "top level":
        circuit.append(gate, circuit.qubits)
    elif scope == "branch":
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.append(gate, circuit.qubits)
    else:
        with circuit.for_loop(range(2)):
            with circuit.if_test((circuit.clbits[0], True)):
                circuit.break_loop()
            circuit.append(gate, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), 0)
    if scope == "branch":
        translated = translated.data[0].operation.blocks[0]
    elif scope == "after exit":
        body = translated.data[0].operation.blocks[0]
        assert body.global_phase == 0.0
        assert body.data[0].operation.name == "if_else"
        translated = body.copy_empty_like()
        for item in body.data[1:]:
            translated.append(item)

    assert_allclose(Operator(translated).data, Operator(gate).data, rtol=0, atol=1e-12)
    assert definition.data[0].operation.params == [1e16]


def test_basis_translation_preserves_an_open_definition_under_an_inverse() -> None:
    from numpy.testing import assert_allclose
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlledGate, InverseModifier
    from qiskit.circuit.library import GlobalPhaseGate, HGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    definition = QuantumCircuit(2)
    definition.append(GlobalPhaseGate(1e16), [])
    definition.ch(0, 1)
    gate = ControlledGate(
        "phaseful",
        2,
        [],
        num_ctrl_qubits=1,
        ctrl_state=0,
        base_gate=HGate(),
        definition=definition,
    )
    circuit = QuantumCircuit(2)
    circuit.append(AnnotatedOperation(gate, InverseModifier()), [0, 1])

    translated = _translate_to_basis(circuit, ("u", "cx"), 0)

    assert_allclose(
        Operator(translated).data, Operator(circuit).data, rtol=0, atol=1e-12
    )
    assert gate.ctrl_state == 0
    assert definition.data[0].operation.params == [1e16]


@pytest.mark.parametrize("ctrl_state", [0, 1])
@pytest.mark.parametrize("angle", [-1e-17, 1e-17])
def test_basis_translation_keeps_a_tiny_controlled_scalar(
    ctrl_state: int, angle: float
) -> None:
    from numpy.testing import assert_allclose
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    circuit = QuantumCircuit(1)
    circuit.append(
        AnnotatedOperation(GlobalPhaseGate(angle), ControlModifier(1, ctrl_state)), [0]
    )

    translated = _translate_to_basis(circuit, ("u", "cx"), 0)

    assert_allclose(
        Operator(translated).data, Operator(circuit).data, rtol=0, atol=1e-30
    )


@pytest.mark.parametrize("ctrl_state", [0, 1])
@pytest.mark.parametrize(
    ("wrapped", "basis"),
    [(False, ("rz", "sx", "x", "cx")), (True, ("u", "cx")), (True, ("p", "cx"))],
)
def test_conditional_scalar_keeps_representable_late_bound_phases(
    ctrl_state: int, wrapped: bool, basis: tuple[str, ...]
) -> None:
    from cmath import exp
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    scalar = GlobalPhaseGate(theta / 4)
    if wrapped:
        definition = QuantumCircuit(1)
        definition.append(scalar, [])
        scalar = definition.to_gate()
    operation = AnnotatedOperation(scalar, ControlModifier(1, ctrl_state))
    source = QuantumCircuit(operation.num_qubits, 1)
    with source.if_test((source.clbits[0], True)):
        source.append(operation, source.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )

    compiled = compile_distributed(source, cfg, seed=0)
    minimum = (8 if "rz" in basis else 4) * ulp(0.0)
    for output in (
        compiled.basis_circuit,
        compiled.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.parameters) == {theta}
        for value in (-minimum, minimum, -8e-17, 8e-17):
            bound = output.assign_parameters({theta: value})
            (conditional,) = bound.data
            (branch,) = conditional.operation.blocks
            executed = bound.copy_empty_like()
            executed.compose(
                branch,
                qubits=conditional.qubits,
                clbits=conditional.clbits,
                inplace=True,
            )
            expected = np.eye(1 << source.num_qubits, dtype=complex)
            indices = range(ctrl_state, len(expected), 2)
            expected[indices, indices] = exp(1j * (value / 4))
            np.testing.assert_array_equal(
                Operator.from_circuit(executed).data, expected
            )


def test_distributed_bundle_keeps_a_raw_phase_beside_a_controlled_symbolic_phase(
    tmp_path: Path,
) -> None:
    from numpy.testing import assert_allclose
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture
    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import (
        DistributedProgram,
        reassemble_distributed_program,
        write_distributed_program,
    )

    pytest.importorskip("qiskit_qasm3_import")
    phase = Parameter("phase")
    definition = QuantumCircuit(1, name="phaseful")
    definition.append(GlobalPhaseGate(1e16), [])
    definition.append(GlobalPhaseGate(phase / 2), [])
    definition.h(0)
    circuit = QuantumCircuit(2)
    circuit.append(
        AnnotatedOperation(definition.to_gate(), ControlModifier(1, 0)), [0, 1]
    )
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
    )
    result = compile_distributed(circuit, cfg, seed=0)
    files = write_distributed_program(
        DistributedProgram(result.local_routed, result.routed_remote_ops), tmp_path
    )
    local = {
        qpu: _load_qasm_circuit(str(files[f"qpu_{qpu}"])) for qpu in result.local_routed
    }
    merged = reassemble_distributed_program(
        result.physical_circuit,
        local,
        result.routed_remote_ops,
        MultiQPUArchitecture(cfg),
    )

    assert list(merged.parameters) == [phase]
    for value in (-0.7, 0.873):
        assert_allclose(
            Operator(result.basis_circuit.assign_parameters({phase: value})).data,
            Operator(circuit.assign_parameters({phase: value})).data,
            rtol=0,
            atol=1e-12,
        )
        assert_allclose(
            Operator(merged.assign_parameters({phase: value})).data,
            Operator(result.physical_circuit.assign_parameters({phase: value})).data,
            rtol=0,
            atol=1e-12,
        )


@pytest.mark.parametrize("gate_name", ["x", "phase_gate"])
@pytest.mark.parametrize("phase_in_definition", [False, True])
def test_inlining_keeps_tiny_numeric_phase_with_a_symbolic_phase(
    gate_name: str,
    phase_in_definition: bool,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    phase = 1e-15
    definition = QuantumCircuit(
        1, name=gate_name, global_phase=phase if phase_in_definition else angle
    )
    definition.x(0)
    qc = QuantumCircuit(1, global_phase=angle if phase_in_definition else phase)
    qc.append(definition.to_gate(), [0])

    translated = _translate_to_basis(qc, ("u", "cx"), 0)
    bound = translated.assign_parameters({angle: 0})
    assert Operator(bound).data[1, 0].imag == pytest.approx(phase, rel=0, abs=1e-18)


@pytest.mark.parametrize(
    "placement", ["scope", "siblings", "nested", "wrap", "partial_rounding", "symbolic"]
)
@pytest.mark.parametrize("as_instruction", [False, True])
def test_compilation_preserves_phase_after_numeric_gate_cancellation(
    placement: str, as_instruction: bool
) -> None:
    from math import nextafter, ulp

    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    convert = (
        QuantumCircuit.to_instruction if as_instruction else QuantumCircuit.to_gate
    )

    def phased_definition(name: str, phase: float) -> QuantumCircuit:
        body = QuantumCircuit(1, name=name, global_phase=phase)
        body.x(0)
        body.x(0)
        return body

    offset = {"partial_rounding": 1e-15, "symbolic": 1.9e-15}.get(placement, 1e-17)
    small = convert(phased_definition("small_phase", offset))
    negated = convert(phased_definition("negative_phase", -1.0))
    angle = Parameter("angle")
    circuit = QuantumCircuit(1)
    if placement in ("scope", "partial_rounding"):
        circuit.global_phase = 1.0
        circuit.append(small, [0])
    elif placement in ("siblings", "symbolic"):
        if placement == "symbolic":
            circuit.global_phase = angle
        circuit.append(convert(phased_definition("positive_phase", 1.0)), [0])
        circuit.append(small, [0])
    elif placement == "nested":
        wrapper = QuantumCircuit(1, name="nested_phase", global_phase=1.0)
        wrapper.append(small, [0])
        circuit.append(convert(wrapper), [0])
    else:
        circuit.global_phase = nextafter(1.0, 2.0)
        offset = ulp(1.0)
    circuit.append(negated, [0])

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    compiled = compile_distributed(circuit, cfg, seed=0)
    baseline = transpile_baseline(circuit, cfg, seed=0)
    for output in (
        compiled.basis_circuit,
        compiled.local_routed[0],
        baseline.mapped_circuit,
    ):
        bound = output.assign_parameters({angle: 0}, strict=False)
        assert Operator(bound).data[0, 0].imag == pytest.approx(
            offset, rel=0, abs=1e-20
        )


@pytest.mark.parametrize("as_instruction", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_compilation_preserves_authored_subclass_definition_phases(
    as_instruction: bool, nested: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate, Instruction
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    def body(phase: float) -> QuantumCircuit:
        definition = QuantumCircuit(1, global_phase=phase)
        definition.x(0)
        definition.x(0)
        return definition

    class AuthoredGate(Gate):
        def __init__(self, name: str, phase: float) -> None:
            super().__init__(name, 1, [])
            self.definition = body(phase)

    class AuthoredInstruction(Instruction):
        def __init__(self, name: str, phase: float) -> None:
            super().__init__(name, 1, 0, [])
            self.definition = body(phase)

    instruction_type = AuthoredInstruction if as_instruction else AuthoredGate
    phaseful = QuantumCircuit(1, global_phase=1.0)
    phaseful.append(instruction_type("tiny_phase", 1e-17), [0])
    phaseful.append(instruction_type("cancel_phase", -1.0), [0])
    if nested:
        source = QuantumCircuit(1)
        source.append(phaseful.to_instruction(), [0])
    else:
        source = phaseful
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    distributed = compile_distributed(source, cfg, seed=0)

    for compiled in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert Operator(compiled).data[0, 0].imag == pytest.approx(
            1e-17, rel=0, abs=1e-20
        )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("cancellation", [False, True])
def test_compilation_keeps_explicit_phases_in_instruction_definitions(
    nested: bool, cancellation: bool
) -> None:
    from cmath import exp
    from fractions import Fraction

    from qiskit import QuantumCircuit
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = 1e-17 if cancellation else 1e16
    definition = QuantumCircuit(1, global_phase=1.0 if cancellation else 0.0)
    definition.append(GlobalPhaseGate(angle), [])
    if cancellation:
        definition.append(GlobalPhaseGate(-1.0), [])
    definition.x(0)
    source = QuantumCircuit(1)
    source.append(definition.to_instruction(), [0])
    if nested:
        outer = QuantumCircuit(1)
        outer.append(source.to_instruction(), [0])
        source = outer

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    result = compile_distributed(source, cfg, seed=0)
    expected = exp(1j * angle)
    for compiled in (
        result.basis_circuit,
        result.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        actual = Operator(compiled).data[1, 0]
        assert actual.real == pytest.approx(expected.real, rel=0, abs=1e-15)
        if cancellation:
            # Test the tiny residual without roundoff from multiplying the
            # cancelling complex phases in Operator.
            phase = sum(
                (
                    Fraction(item.operation.params[0])
                    for item in compiled.data
                    if type(item.operation) is GlobalPhaseGate
                ),
                Fraction(compiled.global_phase),
            )
            assert phase == Fraction(angle)
        else:
            assert actual.imag == pytest.approx(expected.imag, rel=0, abs=1e-15)


@pytest.mark.parametrize("as_instruction", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("negated", [False, True])
def test_compilation_keeps_symbolic_scalar_leaves_in_authored_definitions(
    as_instruction: bool, nested: bool, negated: bool
) -> None:
    from cmath import exp
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = Parameter("angle")
    phase = -angle if negated else angle
    definition = QuantumCircuit(1, name="inner")
    definition.append(GlobalPhaseGate(phase), [])
    definition.x(0)
    convert = (
        QuantumCircuit.to_instruction if as_instruction else QuantumCircuit.to_gate
    )
    if nested:
        outer = QuantumCircuit(1, name="outer")
        outer.append(convert(definition), [0])
        definition = outer
    source = QuantumCircuit(1)
    source.append(convert(definition), [0])
    cfg = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0, optimization_level=3
    )
    distributed = compile_distributed(source, cfg, seed=0)
    quantum = ulp(0.0)

    for compiled in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(compiled.parameters) == {angle}
        assert compiled.global_phase == 0.0
        assert compiled.count_ops()["global_phase"] == 1
        for value in (-3 * quantum, 3 * quantum, -1e-16, 0.125, -1e16, 1e308):
            eigenphase = exp(1j * (-value if negated else value))
            expected = np.array([[0, eigenphase], [eigenphase, 0]])
            bound = compiled.assign_parameters({angle: value})
            np.testing.assert_array_equal(Operator.from_circuit(bound).data, expected)


@pytest.mark.parametrize("state", [0, 1])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("optimization_level", range(4))
def test_public_compilers_keep_authored_symbolic_controlled_z_in_phase_basis(
    state: int, inverse: bool, nested: bool, optimization_level: int
) -> None:
    from cmath import exp
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    definition = QuantumCircuit(1, name="phased_z")
    definition.append(GlobalPhaseGate(theta), [])
    definition.z(0)
    if nested:
        wrapper = QuantumCircuit(1, name="wrapped_z")
        wrapper.append(definition.to_gate(), [0])
        definition = wrapper
    control = ControlModifier(1, state)
    operation = AnnotatedOperation(
        definition.to_gate(), [control, InverseModifier()] if inverse else control
    )
    source = QuantumCircuit(2)
    source.append(operation, source.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("p", "cx"),
        optimization_level=optimization_level,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*cfg.basis_gates, "global_phase"}
        expected_phase = -theta if inverse else theta
        phases = [
            item.operation.params[0]
            for item in output.data
            if item.operation.is_parameterized()
        ]
        assert len(phases) == (1 if state else 2)
        assert expected_phase in phases
        if not state:
            assert -expected_phase in phases
        for value in (-3 * ulp(0.0), 1e-16, 0.125, -1e16, 1e308):
            phase = exp(1j * (-value if inverse else value))
            expected = np.eye(4, dtype=complex)
            expected[state, state] = phase
            expected[state + 2, state + 2] = -phase
            bound = output.assign_parameters({theta: value})
            np.testing.assert_allclose(
                Operator.from_circuit(bound).data, expected, rtol=0, atol=1e-15
            )


@pytest.mark.parametrize("basis", [("x",), ("p", "x", "cx")])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize("as_instruction", [False, True])
def test_public_compilers_keep_symbolic_phases_in_authored_inverse(
    basis: tuple[str, ...], nested: bool, copies: int, as_instruction: bool
) -> None:
    from cmath import exp
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, InverseModifier, Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    definition = QuantumCircuit(1, name="phased_x")
    definition.append(GlobalPhaseGate(theta), [])
    definition.x(0)
    if copies == 2:
        definition.append(GlobalPhaseGate(theta), [])
    convert = (
        QuantumCircuit.to_instruction if as_instruction else QuantumCircuit.to_gate
    )
    if nested:
        wrapper = QuantumCircuit(1, name="wrapped_x")
        wrapper.append(convert(definition), [0])
        definition = wrapper
    source = QuantumCircuit(1)
    source.append(AnnotatedOperation(convert(definition), InverseModifier()), [0])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*basis, "global_phase"}
        assert output.global_phase == 0.0
        assert [
            item.operation.params[0]
            for item in output.data
            if type(item.operation) is GlobalPhaseGate
        ] == [-theta] * copies
        assert set(output.parameters) == {theta}
        for value in (-3 * ulp(0.0), 3 * ulp(0.0), 1e-16, 0.125, -1e16, 1e308):
            phase = exp(-1j * value)
            if copies == 2:
                phase *= phase
            expected = np.array([[0, phase], [phase, 0]])
            bound = output.assign_parameters({theta: value})
            actual = Operator.from_circuit(bound).data
            if copies == 2 and abs(value) > 1e-16:
                # Fused complex multiplication can differ by a final bit.
                np.testing.assert_allclose(actual, expected, rtol=0, atol=2 * ulp(1.0))
            else:
                np.testing.assert_array_equal(actual, expected)


def test_instruction_definition_phase_stays_after_an_early_loop_exit() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.pipeline import _translate_to_basis

    subroutine = QuantumCircuit(2, 2, name="subroutine", global_phase=0.25)
    subroutine.x(0)
    subroutine.measure(1, 0)
    wrapper = QuantumCircuit(2, 2, name="wrapper")
    wrapper.append(subroutine.to_instruction(), [0, 1], [0, 1])
    circuit = QuantumCircuit(2, 3)
    with circuit.for_loop(range(2)):
        with circuit.if_test((circuit.clbits[1], True)):
            circuit.break_loop()
        circuit.append(wrapper.to_instruction(), [1, 0], [2, 0])

    translated = _translate_to_basis(circuit, ("x", "cx"), seed=0)
    (loop,) = translated.data
    (block,) = loop.operation.blocks
    qubits = dict(zip(block.qubits, loop.qubits, strict=True))
    clbits = dict(zip(block.clbits, loop.clbits, strict=True))
    early_exit, phase, flip, measure = block.data
    assert block.global_phase == 0.0
    assert early_exit.operation.name == "if_else"
    assert type(phase.operation) is GlobalPhaseGate
    assert phase.operation.params == [0.25]
    assert flip.operation.name == "x"
    assert qubits[flip.qubits[0]] == translated.qubits[1]
    assert measure.operation.name == "measure"
    assert qubits[measure.qubits[0]] == translated.qubits[0]
    assert clbits[measure.clbits[0]] == translated.clbits[2]


@pytest.mark.parametrize("reverse", [False, True])
def test_inlining_preserves_small_numeric_and_symbolic_sibling_phases(
    reverse: bool,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    offset = 1e-15
    symbolic = QuantumCircuit(1, name="symbolic_phase", global_phase=angle)
    numeric = QuantumCircuit(1, name="numeric_phase", global_phase=offset)
    symbolic.x(0)
    numeric.x(0)
    circuit = QuantumCircuit(1)
    gates = (numeric, symbolic) if reverse else (symbolic, numeric)
    for gate in gates:
        circuit.append(gate.to_gate(), [0])

    translated = _translate_to_basis(circuit, ("x", "cx"), seed=0)
    bound = translated.assign_parameters({angle: 0})
    assert Operator(bound).data[0, 0].imag == pytest.approx(offset, rel=0, abs=1e-18)


def test_inlining_keeps_offset_with_explicit_symbolic_definition_phase() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    offset = 1e-15
    phased = QuantumCircuit(1, name="explicit_symbolic", global_phase=offset)
    phased.append(GlobalPhaseGate(angle), [])
    phased.x(0)
    circuit = QuantumCircuit(1)
    circuit.append(phased.to_gate(), [0])

    translated = _translate_to_basis(circuit, ("x", "cx"), seed=0)
    bound = translated.assign_parameters({angle: 0})
    assert Operator(bound).data[1, 0].imag == pytest.approx(offset, rel=0, abs=1e-18)


@pytest.mark.parametrize(
    "form", ["direct", "open", "closed", "nested", "branch", "scalar", "negative"]
)
def test_basis_translation_preserves_principal_power_branches(form: str) -> None:
    from cmath import exp
    from math import pi

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.circuit.library import GlobalPhaseGate, PhaseGate, ZGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    base = PhaseGate(3 * pi / 4)
    square, root = PowerModifier(2), PowerModifier(0.5)
    phase = -pi / 4
    if form == "nested":
        inner = AnnotatedOperation(base, [square, ControlModifier(1, 0)])
        operation = AnnotatedOperation(
            inner, [root, ControlModifier(1, 1), InverseModifier()]
        )
        affected = 0b101
        phase = -phase
    elif form == "scalar":
        operation = AnnotatedOperation(
            GlobalPhaseGate(3 * pi / 4), [square, ControlModifier(1, 0), root]
        )
        affected = 0
    elif form == "direct":
        operation = AnnotatedOperation(base, [square, root])
        affected = 1
    elif form == "negative":
        operation = AnnotatedOperation(
            ZGate(), [PowerModifier(-0.5), ControlModifier(1)]
        )
        affected = 0b11
        phase = -pi / 2
    else:
        ctrl_state = int(form == "closed")
        operation = AnnotatedOperation(
            base, [square, ControlModifier(1, ctrl_state), root]
        )
        affected = 0b10 | ctrl_state

    circuit = QuantumCircuit(operation.num_qubits, int(form == "branch"))
    if form == "branch":
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.append(operation, circuit.qubits)
    else:
        circuit.append(operation, circuit.qubits)
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    if form == "branch":
        (block,) = translated.data[0].operation.blocks
        translated = block

    # Squaring gives phase 3π/2, whose principal representative is −π/2.
    # The principal inverse square root of the eigenvalue −1 is −i.
    expected = np.eye(1 << operation.num_qubits, dtype=complex)
    expected[affected, affected] = exp(1j * phase)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("outer", ["native", "inherited"])
@pytest.mark.parametrize("base_form", ["gate", "nested", "authored"])
def test_public_pipelines_keep_inherited_principal_power_order(
    outer: str, base_form: str
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PhaseGate, XGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    class Inherited(AnnotatedOperation):
        pass

    class Authored(AnnotatedOperation):
        def to_matrix(self) -> np.ndarray:
            return PhaseGate(3 * np.pi / 4).to_matrix()

    square = PowerModifier(2)
    root = PowerModifier(0.5)
    control = ControlModifier(1, 0)
    base = PhaseGate(3 * np.pi / 4)
    if base_form == "nested":
        base = Inherited(base, square)
        modifiers = [control, root]
    else:
        if base_form == "authored":
            base = Authored(XGate(), square)
        modifiers = [square, control, root]
    wrapper = AnnotatedOperation if outer == "native" else Inherited
    circuit = QuantumCircuit(2)
    circuit.append(wrapper(base, modifiers), [0, 1])

    # The active eigenvalue is squared to -i before its principal root.
    expected = np.eye(4, dtype=complex)
    expected[2, 2] = np.exp(-1j * np.pi / 4)
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    distributed = compile_distributed(circuit, cfg, seed=0)
    for result in (
        distributed.basis_circuit,
        distributed.physical_circuit,
        map_and_transpile(circuit, cfg, seed=0).mapped_circuit,
        transpile_baseline(circuit, cfg, seed=0).mapped_circuit,
    ):
        np.testing.assert_allclose(
            Operator.from_circuit(result).data, expected, rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("form", ["instruction", "controlled", "ordered"])
def test_public_pipelines_use_an_annotation_array_only_as_a_base(form: str) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.circuit.library import PhaseGate, XGate, ZGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    class ArrayAnnotation(AnnotatedOperation):
        def __init__(self, matrix: np.ndarray) -> None:
            super().__init__(XGate(), InverseModifier())
            self.matrix = matrix

        def __array__(
            self, dtype: np.dtype | None = None, copy: bool | None = None
        ) -> np.ndarray:
            array = np.asarray(self.matrix, dtype=dtype)
            return array.copy() if copy else array

    if form == "ordered":
        base = ArrayAnnotation(PhaseGate(3 * np.pi / 4).to_matrix())
        operation = AnnotatedOperation(
            base, [PowerModifier(2), ControlModifier(1), PowerModifier(0.5)]
        )
        expected = np.diag([1, 1, 1, np.exp(-1j * np.pi / 4)])
    elif form == "controlled":
        base = ArrayAnnotation(ZGate().to_matrix())
        operation = AnnotatedOperation(base, ControlModifier(1))
        expected = np.diag([1, 1, 1, -1])
    else:
        operation = ArrayAnnotation(ZGate().to_matrix())
        expected = XGate().to_matrix()

    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=circuit.num_qubits, comm_qubits_per_qpu=0
    )
    distributed = compile_distributed(circuit, cfg, seed=0)
    for result in (
        distributed.basis_circuit,
        distributed.physical_circuit,
        map_and_transpile(circuit, cfg, seed=0).mapped_circuit,
        transpile_baseline(circuit, cfg, seed=0).mapped_circuit,
    ):
        np.testing.assert_allclose(
            Operator.from_circuit(result).data, expected, rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("author", ["matrix", "array"])
@pytest.mark.parametrize("control_state", [0, 1])
def test_public_pipelines_keep_a_custom_scalar_annotation(
    author: str, control_state: int
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    scalar = np.array([[np.exp(1j * 3 * np.pi / 4)]])

    class MatrixScalar(AnnotatedOperation):
        def to_matrix(self) -> np.ndarray:
            return scalar

    class ArrayScalar(AnnotatedOperation):
        def __array__(
            self, dtype: np.dtype | None = None, copy: bool | None = None
        ) -> np.ndarray:
            array = np.asarray(scalar, dtype=dtype)
            return array.copy() if copy else array

    annotation = MatrixScalar if author == "matrix" else ArrayScalar
    base = annotation(GlobalPhaseGate(0), InverseModifier())
    operation = AnnotatedOperation(
        base, [PowerModifier(2), ControlModifier(1, control_state), PowerModifier(0.5)]
    )
    circuit = QuantumCircuit(1)
    circuit.append(operation, [0])

    expected = np.eye(2, dtype=complex)
    expected[control_state, control_state] = np.exp(-1j * np.pi / 4)
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    distributed = compile_distributed(circuit, cfg, seed=0)
    for result in (
        distributed.basis_circuit,
        distributed.physical_circuit,
        distributed.local_routed[0],
        map_and_transpile(circuit, cfg, seed=0).mapped_circuit,
        transpile_baseline(circuit, cfg, seed=0).mapped_circuit,
    ):
        np.testing.assert_allclose(
            Operator.from_circuit(result).data, expected, rtol=0, atol=1e-12
        )


@pytest.mark.parametrize(("width", "inherited"), [(2, False), (3, True)])
@pytest.mark.parametrize("open_control", [False, True])
def test_public_pipelines_keep_symbolic_controlled_phases_inside_blocks(
    width: int, inherited: bool, open_control: bool
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, IfElseOp, Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    class InheritedAnnotation(AnnotatedOperation):
        pass

    phase = Parameter("phase")
    state = 0 if open_control else (1 << width) - 1
    annotation = InheritedAnnotation if inherited else AnnotatedOperation
    circuit = QuantumCircuit(width, 1)
    body = circuit.copy_empty_like()
    body.append(
        annotation(GlobalPhaseGate(phase), ControlModifier(width, state)), body.qubits
    )
    circuit.append(
        IfElseOp((circuit.clbits[0], 0), body), circuit.qubits, circuit.clbits
    )
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=width,
        comm_qubits_per_qpu=0,
        intra_topology="line",
    )
    distributed = compile_distributed(circuit, cfg, seed=0)
    for result in (
        distributed.basis_circuit,
        distributed.physical_circuit,
        distributed.local_routed[0],
        map_and_transpile(circuit, cfg, seed=0).mapped_circuit,
        transpile_baseline(circuit, cfg, seed=0).mapped_circuit,
    ):
        assert tuple(result.parameters) == (phase,)
        for angle in (0.123, -2.05):
            bound = result.assign_parameters({phase: angle})
            branch = bound.data[0].operation.blocks[0]
            expected = np.eye(1 << width, dtype=complex)
            expected[state, state] = np.exp(1j * angle)
            np.testing.assert_allclose(
                Operator(branch).data, expected, rtol=0, atol=1e-12
            )


@pytest.mark.parametrize("form", ["open-x", "phase", "rxx", "native-cp"])
@pytest.mark.parametrize("representation", ["annotated", "direct"])
def test_scoped_controlled_gates_keep_the_configured_basis(
    form: str, representation: str
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, IfElseOp, Parameter
    from qiskit.circuit.library import PhaseGate, RXXGate, XGate
    from qiskit.quantum_info import Operator

    from quport._qiskit_compat import _legacy_mcx_synthesis
    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    parameter = Parameter("angle")
    if form == "open-x":
        base = reference = XGate()
        controls = ControlModifier(1, 0)
        basis = ("x", "cx")
    else:
        gate = RXXGate if form == "rxx" else PhaseGate
        base, reference = gate(parameter), gate(-0.31)
        if form == "native-cp":
            controls = ControlModifier(1)
            basis = ("cp",)
        else:
            controls = ControlModifier(2, 0)
            basis = ("rz", "sx", "x", "cx")
    with _legacy_mcx_synthesis():
        operation = (
            AnnotatedOperation(base, controls)
            if representation == "annotated"
            else base.control(
                controls.num_ctrl_qubits,
                ctrl_state=controls.ctrl_state,
                annotated=False,
            )
        )
    width = operation.num_qubits
    circuit = QuantumCircuit(width, 1)
    body = circuit.copy_empty_like()
    body.append(operation, body.qubits)
    circuit.append(
        IfElseOp((circuit.clbits[0], 0), body), circuit.qubits, circuit.clbits
    )
    cfg = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=width, comm_qubits_per_qpu=0, basis_gates=basis
    )

    def branch_program(result: QuantumCircuit) -> QuantumCircuit:
        if form != "open-x":
            assert tuple(result.parameters) == (parameter,)
            result = result.assign_parameters({parameter: -0.31})
        (conditional,) = result.data
        (branch,) = conditional.operation.blocks
        program = result.copy_empty_like()
        program.compose(branch, conditional.qubits, conditional.clbits, inplace=True)
        program._layout = result.layout
        return program

    expected = Operator(AnnotatedOperation(reference, controls)).data
    distributed = compile_distributed(circuit, cfg, seed=0)
    for result in (
        distributed.basis_circuit,
        distributed.physical_circuit,
        map_and_transpile(circuit, cfg, seed=0).mapped_circuit,
        transpile_baseline(circuit, cfg, seed=0).mapped_circuit,
    ):
        np.testing.assert_allclose(
            Operator.from_circuit(branch_program(result)).data,
            expected,
            rtol=0,
            atol=1e-12,
        )
    routed = branch_program(distributed.local_routed[0])
    physical = branch_program(distributed.physical_circuit)
    np.testing.assert_allclose(
        Operator.from_circuit(routed).data, Operator(physical).data, rtol=0, atol=1e-12
    )
    assert set(routed.count_ops()) <= set(basis) | {"global_phase"}
    if form == "native-cp":
        assert routed.count_ops() == {"cp": 1}


@pytest.mark.parametrize(
    ("scope", "kind"),
    [
        ("if", "initialize"),
        ("box", "permutation"),
        ("loop", "clifford"),
        ("if", "pauli"),
    ],
)
def test_scoped_library_operations_compile_into_the_configured_basis(
    scope: str, kind: str
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, ForLoopOp, IfElseOp
    from qiskit.circuit.library import Initialize, PermutationGate
    from qiskit.quantum_info import Clifford, DensityMatrix, Operator, Pauli

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    width = 1 if kind == "initialize" else 2
    expected = QuantumCircuit(width)
    if kind == "initialize":
        expected.reset(0)
        expected.x(0)
        operation = Initialize([0, 1])
    elif kind == "permutation":
        expected.swap(0, 1)
        operation = PermutationGate([1, 0])
    elif kind == "clifford":
        expected.h(0)
        expected.cx(0, 1)
        operation = Clifford(expected)
    else:
        expected.y(0)
        expected.x(1)
        operation = Pauli("XY")

    circuit = QuantumCircuit(width, 1)
    body = QuantumCircuit(width, 1 if scope == "if" else 0)
    body.append(operation, body.qubits)
    if scope == "if":
        region = IfElseOp((circuit.clbits[0], 0), body)
    elif scope == "box":
        region = BoxOp(body)
    else:
        region = ForLoopOp(range(2), None, body)
    circuit.append(region, circuit.qubits, circuit.clbits[: body.num_clbits])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=width,
        comm_qubits_per_qpu=0,
        optimization_level=0,
    )

    distributed = compile_distributed(circuit, cfg, seed=0)
    for result in (
        distributed.basis_circuit,
        distributed.physical_circuit,
        distributed.local_routed[0],
        map_and_transpile(circuit, cfg, seed=0).mapped_circuit,
        transpile_baseline(circuit, cfg, seed=0).mapped_circuit,
    ):
        (conditional,) = result.data
        (branch,) = conditional.operation.blocks
        assert set(branch.count_ops()) <= set(cfg.basis_gates) | {
            "global_phase",
            "reset",
        }
        program = result.copy_empty_like()
        program.compose(branch, conditional.qubits, conditional.clbits, inplace=True)
        program._layout = result.layout
        if kind == "initialize":
            for state in ("0", "1"):
                initial = DensityMatrix.from_label(state)
                np.testing.assert_allclose(
                    initial.evolve(program).data,
                    initial.evolve(expected).data,
                    rtol=0,
                    atol=1e-12,
                )
        else:
            assert Operator.from_circuit(program).equiv(Operator(expected))


@pytest.mark.parametrize("optimization_level", [0, 3])
@pytest.mark.parametrize("scope", ["flat", "conditional", "loop_exit"])
def test_routing_translates_swaps_in_a_universal_ry_rz_cz_basis(
    optimization_level: int, scope: str
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import BreakLoopOp, ForLoopOp, IfElseOp
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    expected = QuantumCircuit(3)
    expected.ry(0.44, 0)
    expected.rz(-0.125, 2)
    expected.cz(0, 2)
    source = QuantumCircuit(3, 1)
    if scope == "conditional":
        body = QuantumCircuit(3, 1)
        body.compose(expected, inplace=True)
        source.append(
            IfElseOp((source.clbits[0], 0), body, label="conditional CZ"),
            source.qubits,
            source.clbits,
        )
    elif scope == "loop_exit":
        with source.for_loop(range(2)):
            source.compose(expected, inplace=True)
            source.break_loop()
    else:
        source.compose(expected, inplace=True)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        optimization_level=optimization_level,
        basis_gates=("ry", "rz", "cz"),
    )

    distributed = compile_distributed(source, config, seed=0)
    for mapped in (
        distributed.local_routed[0],
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
    ):
        if scope != "flat":
            (scoped,) = mapped.data
            operation = scoped.operation
            if scope == "conditional":
                assert isinstance(operation, IfElseOp)
                assert operation.condition == (mapped.clbits[0], 0)
                assert operation.label == "conditional CZ"
                (branch,) = operation.blocks
            else:
                assert isinstance(operation, ForLoopOp)
                assert operation.params[0] == range(2)
                (body,) = operation.blocks
                assert isinstance(body.data[-1].operation, BreakLoopOp)
                branch = body.copy()
                del branch.data[-1]
            program = mapped.copy_empty_like()
            program.compose(branch, scoped.qubits, scoped.clbits, inplace=True)
            program._layout = mapped.layout
        else:
            program = mapped
        assert set(program.count_ops()) <= {*config.basis_gates, "global_phase"}
        for item in program.data:
            if item.operation.name == "cz":
                first, second = (program.find_bit(qubit).index for qubit in item.qubits)
                assert abs(first - second) == 1
        np.testing.assert_allclose(
            Operator.from_circuit(program).data,
            Operator(expected).data,
            rtol=0,
            atol=1e-12,
        )


@pytest.mark.parametrize(
    "form",
    [
        "phase",
        "nested_rz",
        "scalar",
        "hamiltonian",
        "overflow",
        "integer",
        "uncontrolled",
    ],
)
def test_large_integer_rotation_powers_reduce_exact_products(form: str) -> None:
    from fractions import Fraction
    from math import cos, ldexp, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.circuit.library import (
        GlobalPhaseGate,
        HamiltonianGate,
        PhaseGate,
        RZGate,
    )
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    duration: int | float = 1e16
    state, controls = 0, 1
    if form == "nested_rz":
        rotation = RZGate(0.3)
        phases = (-Fraction(0.3) / 2, Fraction(0.3) / 2)
        inner = AnnotatedOperation(
            rotation, [PowerModifier(1e8), ControlModifier(1, 0)]
        )
        operation = AnnotatedOperation(
            inner, [ControlModifier(1, 1), InverseModifier(), PowerModifier(1e8)]
        )
        duration, state, controls = -duration, 1, 2
    else:
        if form == "scalar":
            rotation = GlobalPhaseGate(0.3)
            phases = (Fraction(0.3),)
            state = 1
        elif form == "hamiltonian":
            rotation = HamiltonianGate(np.diag([-0.3, 0.7]), 0.2)
            assert rotation.definition.data[0].operation.name == "unitary"
            phases = (Fraction(0.3) * Fraction(0.2), -Fraction(0.7) * Fraction(0.2))
        else:
            angle = 2.5 if form == "overflow" else 0.3
            rotation = PhaseGate(angle)
            phases = (Fraction(), Fraction(angle))
            if form == "overflow":
                duration = ldexp(1.0, 1023)
            elif form == "integer":
                duration = 10**16 + 1
        if form == "uncontrolled":
            controls = 0
            operation = AnnotatedOperation(rotation, PowerModifier(duration))
        else:
            operation = AnnotatedOperation(
                rotation, [ControlModifier(1, state), PowerModifier(duration)]
            )

    diagonal = []
    for phase in phases:
        # Quartering keeps even the overflowing product in binary64 range.
        # Libm reduces both the rounded value and the exact residual.
        quarter = phase * Fraction(duration) / 4
        high = float(quarter)
        low = float(quarter - Fraction(high))
        diagonal.append(
            (complex(cos(high), sin(high)) * complex(cos(low), sin(low))) ** 4
        )
    expected = np.eye(1 << operation.num_qubits, dtype=complex)
    active = slice(state, None, 1 << controls)
    expected[active, active] = np.diag(diagonal)
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=1, compute_qubits_per_qpu=operation.num_qubits, comm_qubits_per_qpu=0
        )
    )
    reference = circuit.copy_empty_like()
    reference.unitary(expected, reference.qubits)
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)


@pytest.mark.parametrize(
    "form",
    ["leading", "trailing", "chained", "scalar", "hamiltonian", "cut", "inner_control"],
)
def test_large_mixed_rotation_powers_keep_principal_eigenphases(form: str) -> None:
    from cmath import sqrt
    from fractions import Fraction
    from math import cos, pi, sin, tau

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import (
        CRZGate,
        GlobalPhaseGate,
        HamiltonianGate,
        PhaseGate,
        RZGate,
    )
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    def phase(angle: Fraction) -> complex:
        value = complex(1)
        # Products with a duration and an eigenvalue can contain more than
        # two binary64 significands. Reduce every part independently.
        while angle:
            component = float(angle)
            if not component:
                break
            value *= complex(cos(component), sin(component))
            angle -= Fraction(component)
        return value

    state = 0
    if form == "leading":
        gate = PhaseGate(0.3)
        powers = (1e16, 0.5)
        diagonal = (1, sqrt(phase(Fraction(0.3) * 10**16)))
    elif form == "trailing":
        gate = PhaseGate(2.5)
        powers = (1.5, 1e16)
        diagonal = (1, phase(Fraction(2.5) * Fraction(1.5) * 10**16))
    elif form == "chained":
        gate = RZGate(0.3)
        powers = (0.5, 1e16, 0.5)
        diagonal = tuple(
            sqrt(phase(sign * Fraction(0.3) * 10**16 / 4)) for sign in (-1, 1)
        )
    elif form == "scalar":
        gate = GlobalPhaseGate(0.3)
        powers = (1e16, -0.5, 1e16)
        # Independent 900-digit reference with reduction before the inverse root.
        diagonal = (-0.6558213788173419 - 0.7549161006933952j,)
    elif form == "hamiltonian":
        gate = HamiltonianGate(np.diag([-0.3, 0.7]), 0.2)
        powers = (1e308, 0.5, 3.0)
        state = 1
        scale = Fraction(0.2) * Fraction(1e308)
        diagonal = tuple(
            sqrt(phase(scale * Fraction(value))) ** 3 for value in (0.3, -0.7)
        )
    elif form == "cut":
        angle = pi + 1e-12
        gate = PhaseGate(angle)
        powers = (0.5, 1000000000000001.0)
        # Qiskit's shifted cut keeps this phase on the positive branch.
        diagonal = (1, phase(Fraction(angle) * 1000000000000001 / 2))
    else:
        gate = CRZGate(tau, ctrl_state=0)
        powers = (0.5, 1000000000000001.0)
        # The same high-precision reference, with the intrinsic open control.
        diagonal = (
            -0.0611940830463998 + 0.9981258859483157j,
            1,
            0.0611940830463998 + 0.9981258859483157j,
            1,
        )
    operation = AnnotatedOperation(
        gate, [ControlModifier(1, state), *(PowerModifier(power) for power in powers)]
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)
    expected = np.eye(1 << operation.num_qubits, dtype=complex)
    expected[state::2, state::2] = np.diag(diagonal)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=1, compute_qubits_per_qpu=operation.num_qubits, comm_qubits_per_qpu=0
        )
    )
    reference = circuit.copy_empty_like()
    reference.unitary(expected, reference.qubits)
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)


@pytest.mark.parametrize("form", ["commuting", "cached", "one_site", "overflow"])
def test_integer_powers_scale_the_exact_dense_evolution_time(form: str) -> None:
    from fractions import Fraction
    from math import cos, ldexp, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    def phase(angle: Fraction) -> complex:
        # The full norm × duration product can overflow even after rounding.
        # Work in sixteenths and reduce each binary64 part with libm.
        rest = angle / 16
        value = complex(1)
        while rest:
            component = float(rest)
            if not component:
                break
            value *= complex(cos(component), -sin(component))
            rest -= Fraction(component)
        return value**16

    time, exponent, control_state = 0.2, 1e16, 0
    if form in {"commuting", "cached"}:
        terms = [("ZZ", 0.3)]
    else:
        word = "XI" if form == "one_site" else "XX"
        terms = [(word, 3.0), ("ZI", 4.0), ("II", 0.125)]
        if form == "one_site":
            exponent, control_state = -exponent, 1
        else:
            time, exponent = 2.5, ldexp(1.0, 1023)
    duration = Fraction(time) * Fraction(exponent)
    evolution = PauliEvolutionGate(
        SparsePauliOp.from_list(terms), time=time, synthesis=MatrixExponential()
    )
    if form == "cached":
        assert evolution.definition.data[0].operation.name == "hamiltonian"
    operation = AnnotatedOperation(
        evolution, [ControlModifier(1, control_state), PowerModifier(exponent)]
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    if len(terms) == 1:
        rotation = phase(Fraction(0.3) * duration)
        normalized = Pauli("ZZ").to_matrix()
        active = rotation.real * np.eye(4) + 1j * rotation.imag * normalized
    else:
        # These two Pauli words anticommute, giving the exact norm sqrt(3² + 4²).
        rotation = phase(5 * duration)
        normalized = (
            3 * Pauli(terms[0][0]).to_matrix() + 4 * Pauli("ZI").to_matrix()
        ) / 5
        active = phase(duration / 8) * (
            rotation.real * np.eye(4) + 1j * rotation.imag * normalized
        )
    expected = np.eye(8, dtype=complex)
    expected[control_state::2, control_state::2] = active
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=3, comm_qubits_per_qpu=0)
    )
    reference = circuit.copy_empty_like()
    reference.unitary(expected, reference.qubits)
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)


@pytest.mark.parametrize(
    "form", ["word", "cached", "component", "weighted", "overflow"]
)
def test_large_fractional_pauli_evolution_preserves_both_eigenphases(form: str) -> None:
    from math import hypot, ldexp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    # The independent spectral reference snaps each phase only after every
    # principal reduction, using 1,100 decimal digits throughout the powers.
    if form in {"word", "cached"}:
        terms, time, state = [("XX", -0.3)], 0.125, 0
        powers = (1e16, 0.5)
        plus, minus = (
            0.3241596402010583 - 0.9460023930544365j,
            0.9486094160190668 + 0.31644932586429236j,
        )
    elif form == "component":
        terms, time, state = [("XY", 0.3), ("ZI", 0.4)], 0.2, 1
        powers = (0.5, 1e16, -0.5, 1e16)
        plus, minus = (
            0.821014346663984 - 0.5709075604438179j,
            -0.20958580834491192 + 0.9777902581537667j,
        )
    elif form == "weighted":
        terms, time, state = [("XX", 8e16), ("ZI", 8e16)], 0.125, 0
        powers = (10**7 + 1, 0.5)
        plus, minus = (
            0.9343199049110068 - 0.35643556961544576j,
            0.8247456525041466 + 0.5655038538113684j,
        )
    else:
        terms, time, state = [("YX", 0.3), ("ZI", -0.7)], 2.5, 0
        powers = (ldexp(1.0, 1023), 0.5, 3.0)
        plus, minus = (
            -0.41750517708455503 - 0.9086745441067414j,
            -0.7139539456781944 + 0.7001926616657289j,
        )

    evolution = PauliEvolutionGate(
        SparsePauliOp.from_list([*terms, ("II", 0.125)]),
        time=time,
        synthesis=MatrixExponential(),
    )
    if form == "cached":
        assert evolution.definition.data[0].operation.name == "hamiltonian"
    control = ControlModifier(1, state)
    if form == "component":
        inner = AnnotatedOperation(evolution, [PowerModifier(powers[0]), control])
        operation = AnnotatedOperation(
            inner, [PowerModifier(power) for power in powers[1:]]
        )
    else:
        operation = AnnotatedOperation(
            evolution, [control, *(PowerModifier(power) for power in powers)]
        )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    radius = hypot(*(weight for _, weight in terms))
    normalized = sum(
        weight / radius * Pauli(label).to_matrix() for label, weight in terms
    )
    expected = np.eye(8, dtype=complex)
    expected[state::2, state::2] = (plus + minus) / 2 * np.eye(4) + (
        plus - minus
    ) / 2 * normalized
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=3, comm_qubits_per_qpu=0)
    )
    reference = circuit.copy_empty_like()
    reference.unitary(expected, reference.qubits)
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)


def test_basis_translation_of_a_controlled_dense_power_preserves_data_wires() -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    terms = [("ZYI", -1.0), ("ZYY", 1.0), ("IXI", -1.0), ("YYZ", -1.0)]
    evolution = PauliEvolutionGate(
        SparsePauliOp.from_list(terms), time=0.375, synthesis=MatrixExponential()
    )
    source = QuantumCircuit(5)
    source.append(
        AnnotatedOperation(
            evolution,
            [
                ControlModifier(1, 0),
                PowerModifier(4),
                PowerModifier(0.5),
                PowerModifier(-3),
                ControlModifier(1, 0),
            ],
        ),
        source.qubits,
    )

    matrices = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }
    hamiltonian = sum(
        weight * np.kron(matrices[left], np.kron(matrices[middle], matrices[right]))
        for (left, middle, right), weight in terms
    )
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    angles = np.angle(np.exp(-1.5j * eigenvalues))
    expected = np.eye(32, dtype=complex)
    expected[::4, ::4] = (eigenvectors * np.exp(-1.5j * angles)) @ eigenvectors.conj().T

    translated = _translate_to_basis(source, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-12)


def test_basis_translation_preserves_inputs_to_controlled_annotations() -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    rng = np.random.default_rng(73203)
    matrix = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    unitary, _ = np.linalg.qr(matrix)
    source = QuantumCircuit(5)
    source.append(
        AnnotatedOperation(
            UnitaryGate(unitary), [ControlModifier(1, 0), ControlModifier(1, 0)]
        ),
        source.qubits,
    )
    expected = np.eye(32, dtype=complex)
    expected[::4, ::4] = unitary

    translated = _translate_to_basis(source, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-12)


def test_basis_translation_preserves_the_state_of_an_idle_wire() -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport._qiskit_compat import _legacy_mcx_synthesis
    from quport.pipeline import _translate_to_basis

    source = QuantumCircuit(6)
    with _legacy_mcx_synthesis():
        source.mcx([0, 1, 2, 3], 4)
    inputs = np.arange(64)
    destinations = inputs ^ np.where(inputs & 15 == 15, 1 << 4, 0)
    expected = np.zeros((64, 64))
    expected[destinations, inputs] = 1

    translated = _translate_to_basis(source, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("width", "weight", "powers", "outside", "positive", "negative"),
    [
        pytest.param(
            2,
            8e16,
            (10**8 + 1, 0.5),
            0.8148917170280348 + 0.579613224071968j,
            0.971828286317989 + 0.2356900123302655j,
            None,
            id="projector",
        ),
        pytest.param(
            12,
            8e16,
            (0.5,),
            0.9997253543694995 - 0.02343535429172257j,
            0.41108704205607316 - 0.9115960968836957j,
            None,
            id="wide-projector",
        ),
        pytest.param(
            2,
            8e16,
            (10**8 + 1, 0.5),
            0.8148917170280348 + 0.579613224071968j,
            0.971828286317989 + 0.2356900123302655j,
            0.5414971288830673 + 0.8407025986705374j,
            id="conditioned-pauli",
        ),
        pytest.param(
            12,
            8e16,
            (0.5,),
            0.9997253543694995 - 0.02343535429172257j,
            0.41108704205607316 - 0.9115960968836957j,
            0.4533509112098394 + 0.891332121773477j,
            id="wide-conditioned-pauli",
        ),
        pytest.param(
            12,
            8.0,
            (4, 0.5),
            0.9956086864580017 - 0.09361273123551289j,
            0.4994412209389293 + 0.8663477747573612j,
            0.3291975896777773 - 0.9442610586857544j,
            id="wide-ordinary-ordered-powers",
        ),
    ],
)
def test_fractional_projector_evolution_preserves_each_eigenphase(
    monkeypatch: pytest.MonkeyPatch,
    width: int,
    weight: float,
    powers: tuple[int | float, ...],
    outside: complex,
    positive: complex,
    negative: complex | None,
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparseObservable
    from qiskit.synthesis import MatrixExponential

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    term = "0+" if negative is None else "0X"
    generator = SparseObservable.from_list(
        [("I" * (width - 2) + term, weight), ("I" * width, 0.375)]
    )
    evolution = PauliEvolutionGate(generator, time=0.125, synthesis=MatrixExponential())
    operation = AnnotatedOperation(
        evolution, [*(PowerModifier(power) for power in powers), ControlModifier(1, 0)]
    )
    circuit = QuantumCircuit(width + 1)
    circuit.append(operation, circuit.qubits)

    # Reduce the exact generator phases independently before each principal
    # power. The reference acts only on the two used targets and the control.
    zero = np.diag([1, 0])
    plus = np.kron(zero, np.full((2, 2), 0.5))
    minus = np.kron(zero, np.eye(2)) - plus
    expected = np.eye(8, dtype=complex)
    expected[::2, ::2] = outside * (np.eye(4) - plus - minus) + (
        positive * plus + (outside if negative is None else negative) * minus
    )
    reference = circuit.copy_empty_like()
    reference.unitary(expected, [0, 1, 2])
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=1, compute_qubits_per_qpu=width + 1, comm_qubits_per_qpu=0
        )
    )

    if width > 2:

        def unexpected_matrix(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("a wide projector evolution formed a dense matrix")

        monkeypatch.setattr(PauliEvolutionGate, "to_matrix", unexpected_matrix)
        monkeypatch.setattr(AnnotatedOperation, "to_matrix", unexpected_matrix)
        monkeypatch.setattr(MatrixExponential, "synthesize", unexpected_matrix)

    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    if width == 2:
        np.testing.assert_allclose(
            Operator(translated).data, expected, rtol=0, atol=1e-13
        )
    else:
        assert verify_distributed_program(
            translated, {0: reference}, (), arch, atol=1e-12
        )


@pytest.mark.parametrize(("width", "controls", "state"), [(3, 2, 1), (12, 1, 0)])
@pytest.mark.parametrize(
    "terms",
    [
        pytest.param([("r0X", 4.0), ("rIX", 8.0), ("l1I", 1.25)], id="projectors"),
        pytest.param([("YZX", 4.0), ("YIX", 8.0), ("IZI", 1.25)], id="pure-paulis"),
        pytest.param(
            [("IXX", 4.0), ("IZZ", 8.0), ("IYY", -0.75), ("ZII", 1.25)],
            id="mixed-pauli-axes",
        ),
        pytest.param(
            [("IXX", 4.0), ("IIZ", -8.0), ("IXI", 1.25), ("IZZ", -0.75)],
            id="commuting-anticommuting-components",
        ),
        pytest.param(
            [("IXX", 4.0), ("IZX", 8.0)],
            id="single-anticommuting-component",
        ),
        pytest.param(
            [("0IX", 4.0), ("IXI", 8.0), ("IZI", 1.25)],
            id="projector-with-anticommuting-companion",
        ),
        pytest.param(
            [("0XX", 4.0), ("ZYY", 8.0), ("1II", 1.25)],
            id="projector-with-mixed-pauli-axes",
        ),
        pytest.param(
            [("0XX", 4.0), ("1YY", 8.0), ("1II", 1.25)],
            id="projectors-with-mixed-pauli-axes",
        ),
        pytest.param(
            [
                ("IIX", 1.5),
                ("IIZ", 4.0),
                ("IZX", 1.5),
                ("XII", 1.5),
                ("ZII", 4.0),
                ("XZI", 1.5),
                ("IZI", -0.25),
            ],
            id="middle-wire-symmetry-sectors",
        ),
        pytest.param(
            [("IXX", 1.5), ("IYZ", 1.5), ("IZI", 4.0), ("IZY", -0.25)],
            id="multiwire-symmetry-sectors",
        ),
        pytest.param(
            [("I0X", 3.0), ("I0Z", 4.0), ("I0I", -0.25), ("I1I", 1.25)],
            id="projector-symmetry-sectors",
        ),
        pytest.param(
            [
                ("IIX", 1.5),
                ("IIZ", 4.0),
                ("IZX", 1.5),
                ("IZI", -0.25),
                ("rII", 4.0),
                ("lZI", -0.75),
            ],
            id="projector-companion-with-local-sectors",
        ),
        pytest.param(
            [("IXX", 1.5), ("IYY", -1.5), ("IZI", 4.0), ("IZZ", -0.25), ("0ZZ", 4.0)],
            id="projector-companion-with-multiwire-sectors",
        ),
    ],
)
def test_ordered_powers_use_the_joint_pauli_eigenphases(
    monkeypatch: pytest.MonkeyPatch,
    width: int,
    controls: int,
    state: int,
    terms: list[tuple[str, float]],
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparseObservable
    from qiskit.synthesis import MatrixExponential

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    terms = [*terms, ("III", 0.375)]
    evolution = PauliEvolutionGate(
        SparseObservable.from_list(
            [("I" * (width - 3) + label, weight) for label, weight in terms]
        ),
        time=0.25,
        synthesis=MatrixExponential(),
    )
    circuit = QuantumCircuit(width + controls)
    operation = AnnotatedOperation(
        evolution,
        [
            PowerModifier(4),
            PowerModifier(0.5),
            PowerModifier(-3),
            ControlModifier(controls, state),
        ],
    )
    circuit.append(operation, circuit.qubits)

    identity = np.eye(2)
    y = Pauli("Y").to_matrix()
    factors = {
        "r": (identity + y) / 2,
        "l": (identity - y) / 2,
        "0": np.diag([1, 0]),
        "1": np.diag([0, 1]),
        "I": identity,
        "X": Pauli("X").to_matrix(),
        "Y": y,
        "Z": Pauli("Z").to_matrix(),
    }
    generator = sum(
        weight * np.kron(factors[left], np.kron(factors[middle], factors[right]))
        for (left, middle, right), weight in terms
    )
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    # The initial fourth power multiplies phases by four. Take the square
    # root on the joint spectrum before applying the final negative power.
    phases = np.angle(np.exp(-1j * eigenvalues))
    active = (eigenvectors * np.exp(-1.5j * phases)) @ eigenvectors.conj().T
    expected = np.eye(8 << controls, dtype=complex)
    stride = 1 << controls
    expected[state::stride, state::stride] = active
    reference = circuit.copy_empty_like()
    reference.unitary(expected, list(range(3 + controls)))

    if width > 3:

        def unexpected_matrix(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("a joint Pauli spectrum formed a dense matrix")

        monkeypatch.setattr(PauliEvolutionGate, "to_matrix", unexpected_matrix)
        monkeypatch.setattr(AnnotatedOperation, "to_matrix", unexpected_matrix)
        monkeypatch.setattr(MatrixExponential, "synthesize", unexpected_matrix)

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=1, compute_qubits_per_qpu=width + controls, comm_qubits_per_qpu=0
        )
    )
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    if width == 3:
        np.testing.assert_allclose(
            Operator(translated).data, expected, rtol=0, atol=1e-13
        )
    else:
        assert verify_distributed_program(
            translated, {0: reference}, (), arch, atol=1e-12
        )


@pytest.mark.parametrize("projectors", [False, True], ids=["paulis", "projectors"])
def test_wide_commuting_pauli_powers_use_independent_parities(
    monkeypatch: pytest.MonkeyPatch, projectors: bool
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import DiagonalGate, PauliEvolutionGate
    from qiskit.quantum_info import SparseObservable, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    generator = (
        SparseObservable.from_list(
            [("Z" * 11 + "0", 4.0), ("Z" * 5 + "0" + "I" * 6, 8.0), ("I" * 12, 0.375)]
        )
        if projectors
        else SparsePauliOp.from_list(
            [("Z" * 12, 4.0), ("I" * 6 + "Z" * 6, 8.0), ("I" * 12, 0.375)]
        )
    )
    evolution = PauliEvolutionGate(generator, time=0.25, synthesis=MatrixExponential())
    source = QuantumCircuit(14)
    source.append(
        AnnotatedOperation(
            evolution,
            [
                ControlModifier(1, 0),
                PowerModifier(4),
                PowerModifier(0.5),
                ControlModifier(1, 1),
                PowerModifier(-3),
            ],
        ),
        source.qubits,
    )

    # Retain both potential projector bits while computing the two
    # remaining parities explicitly for the independent joint spectrum.
    parity = source.copy_empty_like()
    for wire in range(4, 8):
        parity.cx(wire, 3)
    for wire in range(10, 14):
        parity.cx(wire, 9)
    diagonal = np.ones(64, dtype=complex)
    for basis in range(1, 64, 4):
        q0, q6, lo, hi = (1 - 2 * ((basis >> bit) & 1) for bit in range(2, 6))
        if projectors:
            eigenvalue = 0.375 + 4 * lo * q6 * hi * (q0 == 1) + 8 * hi * (q6 == 1)
        else:
            eigenvalue = 0.375 + 8 * q0 * lo + 4 * q0 * lo * q6 * hi
        diagonal[basis] = np.exp(-1.5j * np.angle(np.exp(-1j * eigenvalue)))
    reference = parity.copy()
    reference.append(DiagonalGate(diagonal), [0, 1, 2, 8, 3, 9])
    reference.compose(parity.inverse(), inplace=True)

    def unexpected_matrix(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a bounded joint spectrum formed a full-width matrix")

    monkeypatch.setattr(PauliEvolutionGate, "to_matrix", unexpected_matrix)
    monkeypatch.setattr(MatrixExponential, "synthesize", unexpected_matrix)
    monkeypatch.setattr(AnnotatedOperation, "to_matrix", unexpected_matrix)
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=14, comm_qubits_per_qpu=0)
    )
    assert verify_distributed_program(source, {0: reference}, (), arch, atol=1e-12)
    translated = _translate_to_basis(source, ("u", "cx"), seed=0)
    assert verify_distributed_program(translated, {0: reference}, (), arch, atol=1e-12)


@pytest.mark.parametrize(
    ("mixed_axes", "companion", "second_support"),
    [
        pytest.param(False, False, "same", id="shared-axes"),
        pytest.param(True, False, "same", id="mixed-axes"),
        pytest.param(False, True, "same", id="shared-axes-companion"),
        pytest.param(True, True, "same", id="mixed-axes-companion"),
        pytest.param(False, True, "exclusive", id="exclusive-shared-axes"),
        pytest.param(True, True, "overlap", id="overlapping-mixed-axes"),
    ],
)
def test_fractional_power_factors_a_wide_common_projector(
    monkeypatch: pytest.MonkeyPatch,
    mixed_axes: bool,
    companion: bool,
    second_support: str,
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparseObservable, Statevector
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis
    from quport.protocol import _lower_for_statevector

    projectors = "0r+1l0r+"
    pauli = "XXXX" if mixed_axes else "ZZZZ"
    other_projectors = projectors
    other_wires = list(range(8))
    first_state = (1 << 3) | (1 << 4)
    other_state = first_state
    other_mask = 255
    if second_support != "same":
        other_state ^= 1 << 4
    if second_support == "exclusive":
        other_projectors = projectors[:4] + "r" + projectors[5:]
    elif second_support == "overlap":
        other_projectors = projectors[:4] + projectors[5:]
        other_wires.remove(4)
        other_mask ^= 1 << 4
    terms = [
        (projectors + pauli, list(range(12)), 4.0),
        (other_projectors + "ZZ", [*other_wires, 10, 11], 8.0),
        ("", [], 0.375),
    ]
    if companion:
        terms.extend([("ZZZ", [3, 10, 11], 5.0), ("ZZ", [10, 11], 2.0)])
    generator = SparseObservable.from_sparse_list(terms, 12)
    evolution = PauliEvolutionGate(generator, time=0.25, synthesis=MatrixExponential())
    source = QuantumCircuit(14)
    source.append(
        AnnotatedOperation(
            evolution,
            [
                ControlModifier(1, 0),
                PowerModifier(4),
                PowerModifier(0.5),
                ControlModifier(1, 1),
                PowerModifier(-3),
            ],
        ),
        source.qubits,
    )
    preparation = source.copy_empty_like()
    for wire in range(14):
        preparation.ry(0.19 * (wire + 1), wire)
        preparation.rz(0.23 * (wire + 1), wire)

    # Compute the reference on the active external control slice in a known
    # eigenbasis of the eight projectors and the two remaining Pauli words.
    eigenbasis = QuantumCircuit(12)
    for wire, symbol in enumerate(projectors):
        if symbol in "rl+":
            eigenbasis.h(wire)
        if symbol in "rl":
            eigenbasis.s(wire)
    if mixed_axes:
        eigenbasis.h(8)
        for wire in range(9, 12):
            eigenbasis.cx(8, wire)
    expected = Statevector(preparation).data.copy()
    active = Statevector(expected[1::4]).evolve(eigenbasis.inverse()).data
    for basis in range(1 << 12):
        energy = 0.375
        second = (-1) ** (basis >> 10).bit_count()
        if basis & 255 == first_state:
            first = ((basis >> 8) & 1) if mixed_axes else (basis >> 8).bit_count()
            energy += 4 * (-1) ** first
        if basis & other_mask == other_state:
            energy += 8 * second
        if companion:
            energy += (5 * (-1) ** ((basis >> 3) & 1) + 2) * second
        active[basis] *= np.exp(-1.5j * np.angle(np.exp(-1j * energy)))
    expected[1::4] = Statevector(active).evolve(eigenbasis).data

    def unexpected_matrix(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a factored joint spectrum formed a full-width matrix")

    monkeypatch.setattr(PauliEvolutionGate, "to_matrix", unexpected_matrix)
    monkeypatch.setattr(MatrixExponential, "synthesize", unexpected_matrix)
    monkeypatch.setattr(AnnotatedOperation, "to_matrix", unexpected_matrix)
    translated = _translate_to_basis(source, ("u", "cx"), seed=0)
    actual = Statevector(preparation.compose(translated)).data
    # Long multi-controlled phase decompositions accumulate roundoff on
    # older SDKs, so check amplitudes above that rounding floor.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-13)
    simulated = Statevector(preparation.compose(_lower_for_statevector(source))).data
    np.testing.assert_allclose(simulated, expected, rtol=0, atol=5e-13)


@pytest.mark.parametrize("exclusive", [False, True], ids=["overlap", "exclusive"])
def test_fractional_power_uses_projector_predicates_without_common_factors(
    monkeypatch: pytest.MonkeyPatch, exclusive: bool
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparseObservable, Statevector
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis
    from quport.protocol import _lower_for_statevector

    width = 11
    labels = "0r+1l0r+1l0"
    if exclusive:
        complement = labels.translate(str.maketrans("01rl+-", "10lr-+"))
        projectors = [(labels, list(range(width))), (complement, list(range(width)))]
    else:
        projectors = [
            (labels[::2], list(range(0, width, 2))),
            (labels[1::2], list(range(1, width, 2))),
        ]
    terms = [
        (label, wires, weight)
        for (label, wires), weight in zip(projectors, (2.0, 2.25), strict=True)
    ]
    # The individual energies lie below the principal cut, while the
    # overlap crosses it after the first integer power.
    terms.append(("", [], 0.375))
    gate = PauliEvolutionGate(
        SparseObservable.from_sparse_list(terms, width),
        time=0.25,
        synthesis=MatrixExponential(),
    )
    source = QuantumCircuit(width + 1)
    source.append(
        AnnotatedOperation(
            gate,
            [
                PowerModifier(4),
                PowerModifier(0.5),
                ControlModifier(1, 0),
                PowerModifier(-3),
            ],
        ),
        source.qubits,
    )

    preparation = source.copy_empty_like()
    for wire in range(source.num_qubits):
        preparation.ry(0.19 * (wire + 1), wire)
        preparation.rz(0.23 * (wire + 1), wire)
    eigenbasis = QuantumCircuit(width)
    for wire, label in enumerate(labels):
        if label in "rl+-":
            eigenbasis.h(wire)
        if label in "rl":
            eigenbasis.s(wire)
    # Evaluate both projectors directly on each basis state. The even
    # slice is selected by the open outer control.
    nodes = np.arange(1 << width)
    energy = np.zeros_like(nodes, dtype=float)
    for label, wires, weight in terms:
        mask = sum(1 << wire for wire in wires)
        state = sum(
            1 << wire
            for symbol, wire in zip(label, wires, strict=True)
            if symbol in "1l-"
        )
        energy += weight * (nodes & mask == state)
    expected = Statevector(preparation).data.copy()
    active = Statevector(expected[::2]).evolve(eigenbasis.inverse()).data
    active *= np.exp(-1.5j * np.angle(np.exp(-1j * energy)))
    expected[::2] = Statevector(active).evolve(eigenbasis).data

    def unexpected_matrix(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a two-projector spectrum formed a full-width matrix")

    monkeypatch.setattr(PauliEvolutionGate, "to_matrix", unexpected_matrix)
    monkeypatch.setattr(MatrixExponential, "synthesize", unexpected_matrix)
    monkeypatch.setattr(AnnotatedOperation, "to_matrix", unexpected_matrix)
    for circuit in (
        _translate_to_basis(source, ("u", "cx"), seed=0),
        _lower_for_statevector(source),
    ):
        actual = Statevector(preparation.compose(circuit)).data
        np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-13)


@pytest.mark.parametrize("nested", [True, False], ids=["stacked", "combined"])
@pytest.mark.parametrize(
    ("label", "weight", "scalar", "time", "powers", "state", "phases"),
    [
        pytest.param(
            "1IX",
            8e30,
            0.0,
            3e35,
            (),
            3,
            (
                1.0 + 0.0j,
                -0.9627557096956343 + 0.2703727860722222j,
                -0.9627557096956343 - 0.2703727860722222j,
            ),
            id="no-power",
        ),
        pytest.param(
            "Y+1",
            -3e20,
            5e10,
            3e35,
            (10**15 + 1,),
            3,
            (
                -0.9891614631593564 - 0.14683187596854164j,
                0.9433920318059633 - 0.33167977678028004j,
                0.8063670935107317 + 0.5914153451704267j,
            ),
            id="integer-power",
        ),
        pytest.param(
            "rZl",
            8e30,
            5e10,
            0.125,
            (-1,),
            1,
            (
                -0.4503245006479457 + 0.8928649640993751j,
                0.44197315225043426 - 0.8970282786455589j,
                0.458636635594892 - 0.8886239004720716j,
            ),
            id="inverse",
        ),
        pytest.param(
            "-Yr",
            -3e20,
            0.125,
            3e35,
            (-0.25, 10**7, 0.5),
            2,
            (
                0.5262241761501291 + 0.8503458804716573j,
                0.40105286946658125 - 0.9160549087760086j,
                0.9987591294631154 + 0.04980161959294071j,
            ),
            id="mixed-control-state",
        ),
        pytest.param(
            "X+0",
            8e300,
            -0.3,
            0.125,
            (10**14, 0.5, -1.2),
            0,
            (
                0.09093157138438199 + 0.9958571430308502j,
                0.9597957484178574 - 0.28069934328210494j,
                0.8648671956971073 - 0.5020007308829555j,
            ),
            id="all-open",
        ),
    ],
)
def test_projector_evolution_preserves_control_state(
    label: str,
    weight: float,
    scalar: float,
    time: float,
    powers: tuple[int | float, ...],
    state: int,
    phases: tuple[complex, complex, complex],
    nested: bool,
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparseObservable
    from qiskit.synthesis import MatrixExponential

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    evolution = PauliEvolutionGate(
        SparseObservable.from_list([(label, weight), ("III", scalar)]),
        time=time,
        synthesis=MatrixExponential(),
    )
    modifiers = [PowerModifier(power) for power in powers]
    if nested:
        inner = AnnotatedOperation(
            evolution, [ControlModifier(1, state >> 1), *modifiers[:1]]
        )
        operation = AnnotatedOperation(
            inner, [*modifiers[1:], ControlModifier(1, state & 1)]
        )
    else:
        operation = AnnotatedOperation(
            evolution, [*modifiers, ControlModifier(2, state)]
        )
    circuit = QuantumCircuit(5)
    circuit.append(operation, circuit.qubits)

    # The eigenphases come from independent high-precision principal powers.
    outside, positive, negative = phases
    identity = np.eye(2)
    x = Pauli("X").to_matrix()
    projectors = {
        "0": np.diag([1, 0]),
        "1": np.diag([0, 1]),
        "+": (identity + x) / 2,
        "-": (identity - x) / 2,
        "r": (identity + Pauli("Y").to_matrix()) / 2,
        "l": (identity - Pauli("Y").to_matrix()) / 2,
    }
    projector = conditioned = np.ones((1, 1), dtype=complex)
    for symbol in label:
        factor = projectors.get(symbol)
        projector = np.kron(projector, identity if factor is None else factor)
        conditioned = np.kron(
            conditioned, Pauli(symbol).to_matrix() if factor is None else factor
        )
    plus = (projector + conditioned) / 2
    minus = (projector - conditioned) / 2
    expected = np.eye(32, dtype=complex)
    expected[state::4, state::4] = outside * (np.eye(8) - projector) + (
        positive * plus + negative * minus
    )
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)
    reference = circuit.copy_empty_like()
    reference.unitary(expected, reference.qubits)
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=5, comm_qubits_per_qpu=0)
    )
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)


@pytest.mark.parametrize("power", [None, -3, 3])
def test_controlled_integer_powered_pauli_product_matches_its_matrix(
    power: int | None,
) -> None:
    from math import cos, sin, sqrt

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    generator = SparsePauliOp.from_list([("IXX", 4.0), ("IZX", 8.0), ("III", 0.375)])
    evolution = PauliEvolutionGate(generator, time=0.25, synthesis=MatrixExponential())
    modifiers = [] if power is None else [PowerModifier(power)]
    circuit = QuantumCircuit(5)
    circuit.append(
        AnnotatedOperation(evolution, [*modifiers, ControlModifier(2, 1)]),
        circuit.qubits,
    )

    # The two nonidentity terms anticommute, so their squared sum is 80 I.
    duration = 0.25 * (1 if power is None else power)
    angle = sqrt(80) * duration
    direction = (4 * Pauli("IXX").to_matrix() + 8 * Pauli("IZX").to_matrix()) / sqrt(80)
    active = np.exp(-0.375j * duration) * (
        cos(angle) * np.eye(8) - 1j * sin(angle) * direction
    )
    expected = np.eye(32, dtype=complex)
    expected[1::4, 1::4] = active
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)
    reference = circuit.copy_empty_like()
    reference.unitary(expected, reference.qubits)
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=5, comm_qubits_per_qpu=0)
    )
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)


@pytest.mark.parametrize(
    ("terms", "duration", "powers", "controls", "projectors"),
    [
        pytest.param(
            [("XYX", 1.25), ("ZII", -4.0), ("IZX", 0.125)],
            -0.25,
            (),
            (0, 0, 1),
            False,
            id="multiwire",
        ),
        pytest.param(
            [("IIIZ", -2.5), ("IIYX", -4.0), ("IIYZ", 0.125), ("-0YI", 1.25)],
            0.125,
            (2, -3),
            (0, 0),
            True,
            id="projector-companion",
        ),
    ],
)
def test_controlled_integer_pauli_symmetry_sectors_match_their_matrices(
    terms: list[tuple[str, float]],
    duration: float,
    powers: tuple[int, ...],
    controls: tuple[int, ...],
    projectors: bool,
) -> None:
    from math import prod

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparseObservable, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    if projectors:
        generator = SparseObservable.from_list(terms)
        dense = SparsePauliOp.from_sparse_observable(generator).to_matrix()
    else:
        generator = SparsePauliOp.from_list(terms)
        dense = generator.to_matrix()
    evolution = PauliEvolutionGate(
        generator, time=duration, synthesis=MatrixExponential()
    )
    modifiers = [
        *(PowerModifier(power) for power in powers),
        *(ControlModifier(1, bit) for bit in controls),
    ]
    operation = AnnotatedOperation(evolution, modifiers)
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    eigenvalues, basis = np.linalg.eigh(dense)
    active = (
        basis * np.exp(-1j * duration * prod(powers) * eigenvalues)
    ) @ basis.conj().T
    expected = np.eye(1 << circuit.num_qubits, dtype=complex)
    state = sum(bit << index for index, bit in enumerate(reversed(controls)))
    stride = 1 << len(controls)
    expected[state::stride, state::stride] = active
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)
    reference = circuit.copy_empty_like()
    reference.unitary(expected, reference.qubits)
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=1, compute_qubits_per_qpu=circuit.num_qubits, comm_qubits_per_qpu=0
        )
    )
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)


@pytest.mark.parametrize("power", [0, 1, -1, -4])
@pytest.mark.parametrize("anticommuting", [False, True])
def test_controlled_projector_evolution_with_a_pauli_companion(
    power: int, anticommuting: bool
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparseObservable
    from qiskit.synthesis import MatrixExponential

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    terms = [("0XX", 0.625), ("ZYY", 1.0)]
    if anticommuting:
        terms.append(("IYZ", 0.75))
    evolution = PauliEvolutionGate(
        SparseObservable.from_list(terms), time=0.125, synthesis=MatrixExponential()
    )
    modifiers = [] if power == 1 else [PowerModifier(power)]
    circuit = QuantumCircuit(5)
    circuit.append(
        AnnotatedOperation(evolution, [*modifiers, ControlModifier(2, 2)]),
        circuit.qubits,
    )

    generator = 0.625 * np.kron(np.diag([1, 0]), Pauli("XX").to_matrix())
    for label, coefficient in terms[1:]:
        generator += coefficient * Pauli(label).to_matrix()
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    expected = np.eye(32, dtype=complex)
    expected[2::4, 2::4] = (
        eigenvectors * np.exp(-0.125j * power * eigenvalues)
    ) @ eigenvectors.conj().T
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)
    reference = circuit.copy_empty_like()
    reference.unitary(expected, reference.qubits)
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=5, comm_qubits_per_qpu=0)
    )
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)


@pytest.mark.parametrize("name", ["barrier", "snapshot", "if_else", "box"])
def test_basis_translation_expands_directive_and_control_flow_namesakes(
    name: str,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    body = QuantumCircuit(2, name=name)
    body.cx(0, 1)
    qc = QuantumCircuit(2)
    qc.append(body.to_gate(), [1, 0])
    expected = QuantumCircuit(2)
    expected.cx(1, 0)

    translated = _translate_to_basis(qc, ("rz", "sx", "x", "cx"), 0)
    assert translated.count_ops() == {"cx": 1}
    assert Operator(translated).equiv(Operator(expected))


def test_compilation_inlines_a_custom_gate_named_unitary() -> None:
    """Qiskit 2.0's synthesis expects a matrix for every gate named unitary."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    body = QuantumCircuit(2, name="unitary")
    body.x(0)
    circuit = QuantumCircuit(2)
    circuit.append(body.to_gate(), [1, 0])
    expected = QuantumCircuit(2)
    expected.x(1)
    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    compiled = compile_distributed(circuit, cfg, seed=0, strategy="balanced")
    assert compiled.routed_remote_ops == []
    assert Operator(compiled.basis_circuit).equiv(Operator(expected))
    for run in (map_and_transpile, transpile_baseline):
        mapped = run(circuit, cfg, seed=0).mapped_circuit
        assert Operator.from_circuit(mapped).equiv(Operator(expected))


@pytest.mark.parametrize("customize", ["synthesis", "atomic_evolution"])
def test_basis_translation_normalizes_gates_from_a_custom_pauli_synthesis(
    customize: str,
) -> None:
    import math

    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import EvolutionSynthesis, LieTrotter

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    # exp(-i pi XX / 2) = -i XX. The synthesis uses a custom gate named
    # "swap" to apply that operation. A standard SWAP computes something else.
    expected = QuantumCircuit(2, global_phase=-math.pi / 2)
    expected.x([0, 1])
    namesake = expected.copy(name="swap").to_gate()

    def append_evolution(circuit: QuantumCircuit, _pauli: object, time: float) -> None:
        circuit.append(namesake, [0, 1])

    class CustomSynthesis(EvolutionSynthesis):
        def synthesize(self, evolution: PauliEvolutionGate) -> QuantumCircuit:
            circuit = QuantumCircuit(evolution.num_qubits)
            append_evolution(circuit, evolution.operator, time=evolution.time)
            return circuit

    synthesis = (
        CustomSynthesis()
        if customize == "synthesis"
        else LieTrotter(
            atomic_evolution=append_evolution,
            atomic_evolution_sparse_observable=True,
        )
    )
    qc = QuantumCircuit(2)
    qc.append(
        PauliEvolutionGate(SparsePauliOp("XX"), math.pi / 2, synthesis=synthesis),
        [0, 1],
    )
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)

    for circuit in (
        transpile_baseline(qc, cfg, seed=0).mapped_circuit,
        map_and_transpile(qc, cfg, seed=0).mapped_circuit,
        compile_distributed(qc, cfg, seed=0).basis_circuit,
    ):
        assert Operator.from_circuit(circuit).data == pytest.approx(
            Operator(expected).data
        )
        assert circuit.count_ops() == {"x": 2}


@pytest.mark.parametrize(
    ("label", "coefficient", "time"),
    [("I", 1.0, 1e16), ("Z", -0.5, 1e16), ("XY", 1.0, -1e16)],
)
@pytest.mark.parametrize("basis", [("u", "cx"), ("rz", "sx", "x", "cx")])
def test_basis_translation_preserves_a_large_single_pauli_evolution(
    label: str, coefficient: float, time: float, basis: tuple[str, ...]
) -> None:
    import math

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp

    from quport.pipeline import _translate_to_basis

    qc = QuantumCircuit(len(label))
    evolution = PauliEvolutionGate(
        SparsePauliOp.from_list([(label, coefficient)]), time
    )
    qc.append(evolution, qc.qubits)
    mapped = _translate_to_basis(qc, basis, seed=0)

    angle = time * coefficient
    expected = (
        math.cos(angle) * np.eye(2 ** len(label))
        - 1j * math.sin(angle) * Pauli(label).to_matrix()
    )
    np.testing.assert_allclose(Operator(mapped).data, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("formula", ["repeated", "Lie", "Suzuki", "grouped Suzuki"])
@pytest.mark.parametrize("basis", [("u", "cx"), ("rz", "sx", "x", "cx")])
def test_basis_translation_keeps_a_large_pauli_product_formula(
    formula: str, basis: tuple[str, ...]
) -> None:
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import LieTrotter, SuzukiTrotter

    from quport.pipeline import _translate_to_basis

    if formula == "grouped Suzuki":
        first = [("ZIZ", 1.0), ("III", -0.25)]
        second = [("XXX", 0.5)]
        hamiltonian = [SparsePauliOp.from_list(group) for group in (first, second)]
        synthesis = SuzukiTrotter(
            order=4,
            reps=2,
            cx_structure="fountain",
            wrap=True,
            insert_barriers=True,
            preserve_order=False,
        )
    else:
        hamiltonian = (
            SparsePauliOp("Z")
            if formula == "repeated"
            else SparsePauliOp.from_list([("Z", 1.0), ("X", 0.25), ("I", -0.5)])
        )
        synthesis = (
            SuzukiTrotter(order=2, reps=2)
            if formula == "Suzuki"
            else LieTrotter(reps=2)
        )
    evolution = PauliEvolutionGate(hamiltonian, time=1e16, synthesis=synthesis)
    width = evolution.num_qubits
    circuit = QuantumCircuit(width, 1)
    if formula == "Suzuki":
        with circuit.for_loop(range(2)):
            with circuit.if_test((circuit.clbits[0], True)):
                circuit.break_loop()
            circuit.append(evolution, circuit.qubits)
    else:
        circuit.append(evolution, circuit.qubits)

    mapped = _translate_to_basis(circuit, basis, seed=0)
    if formula == "Suzuki":
        body = mapped.data[0].operation.blocks[0]
        assert body.global_phase == 0.0
        assert body.data[0].operation.name == "if_else"
        mapped = body.copy_empty_like()
        for item in body.data[1:]:
            mapped.append(item)
    rotations = synthesis.expand(evolution)
    if synthesis.insert_barriers:
        assert mapped.count_ops()["barrier"] == len(rotations) - 1

    if formula == "grouped Suzuki":
        steps = ((first, 2), (second, 1), (first, 2))
        expected = _reference_pauli_formula(steps, width, 1e16, 4, 2)
    else:
        identity = np.eye(2**width)
        expected = identity
        for pauli, indices, angle in rotations:
            label = ["I"] * width
            for letter, index in zip(pauli, indices, strict=True):
                label[width - 1 - index] = letter
            matrix = Pauli("".join(label)).to_matrix()
            expected = (
                cos(angle / 2) * identity - 1j * sin(angle / 2) * matrix
            ) @ expected
    # The fourth-order formula accumulates roundoff through repeated basis changes.
    np.testing.assert_allclose(Operator(mapped).data, expected, rtol=0, atol=1e-13)


def test_pauli_product_formula_reduces_angles_before_overflow() -> None:
    from cmath import exp
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import LieTrotter

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    circuit = QuantumCircuit(1)
    hamiltonian = SparsePauliOp.from_list([("Z", 2.0), ("X", -0.5)])
    circuit.append(
        PauliEvolutionGate(hamiltonian, time=1e308, synthesis=LieTrotter(reps=2)), [0]
    )

    mapped = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    z_phase = exp(-1e308j)
    x_angle = -2.5e307
    cosine, sine = cos(x_angle), sin(x_angle)
    x_matrix = np.array([[cosine, -1j * sine], [-1j * sine, cosine]])
    step = x_matrix @ np.diag([z_phase, z_phase.conjugate()])
    expected = step @ step
    np.testing.assert_allclose(Operator(mapped).data, expected, rtol=0, atol=1e-14)
    reference = QuantumCircuit(1)
    reference.unitary(expected, [0])
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)


def _reference_pauli_formula(steps, width, duration, order, reps):
    from fractions import Fraction
    from itertools import product
    from math import cos, prod, sin

    import numpy as np
    from qiskit.quantum_info import SparseObservable, SparsePauliOp

    layers = []
    for degree in range(order, 2, -2):
        outer = 1 / (4 - 4 ** (1 / (degree - 1)))
        middle = Fraction(1 - 4 * outer)
        weight = Fraction(outer)
        layers.append((weight, weight, middle, weight, weight))
    weights = [prod(factors) for factors in product(*layers)]
    identity = np.eye(2**width)
    result = identity
    for weight in weights * reps:
        for terms, divisor in steps:
            for label, coefficient in terms:
                # Scale first so even overflowing exponents fit in binary64.
                # Compute the scaled phase using separate high and low parts.
                scaled = (
                    Fraction(duration)
                    * Fraction(coefficient)
                    * weight
                    / (16 * reps * divisor)
                )
                high = float(scaled)
                low = float(scaled - Fraction(high))
                phase = (
                    complex(cos(high), -sin(high)) * complex(cos(low), -sin(low))
                ) ** 16
                pauli = SparsePauliOp.from_sparse_observable(
                    SparseObservable.from_list([(label, 1)])
                ).to_matrix()
                # Projector atoms also have eigenvalue zero.
                atom = (
                    identity
                    + (phase.real - 1) * (pauli @ pauli)
                    + 1j * phase.imag * pauli
                )
                result = atom @ result
    return result


@pytest.mark.parametrize(
    ("formula", "order"),
    [
        ("Lie", 1),
        ("projector Suzuki", 2),
        ("overflow", 1),
        ("projector Suzuki", 4),
        ("projector Suzuki", 6),
        ("overflow", 4),
    ],
)
def test_pauli_product_formula_reduces_exact_atom_angles(
    formula: str, order: int
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparseObservable, SparsePauliOp
    from qiskit.synthesis import LieTrotter, SuzukiTrotter

    from quport.pipeline import _translate_to_basis

    reps = 1 if formula == "overflow" else 3
    if formula == "projector Suzuki":
        first = [("ZI", 0.125), ("0X", 0.3)]
        second = [("YX", -0.1)]
        operators = [SparseObservable.from_list(group) for group in (first, second)]
        steps = ((first, 2), (second, 1), (first, 2))
        synthesis = SuzukiTrotter(
            order=order,
            reps=reps,
            cx_structure="fountain",
            wrap=True,
            insert_barriers=True,
            preserve_order=False,
        )
        duration = -1e16
        circuit = QuantumCircuit(2)
    else:
        terms = (
            [("X", 16.0), ("Z", -8.0)]
            if formula == "overflow"
            else [("X", 0.3), ("Z", -0.1)]
        )
        operators = SparsePauliOp.from_list(terms)
        if order == 1:
            steps = ((terms, 1),)
            synthesis = LieTrotter(reps=reps)
        else:
            first, second = terms[:1], terms[1:]
            steps = ((first, 2), (second, 1), (first, 2))
            synthesis = SuzukiTrotter(order=order, reps=reps)
        duration = 1e308 if formula == "overflow" else 1e16
        circuit = QuantumCircuit(1)
    evolution = PauliEvolutionGate(operators, time=duration, synthesis=synthesis)
    circuit.append(evolution, circuit.qubits)
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    if synthesis.insert_barriers:
        assert translated.count_ops()["barrier"] == 5 ** (order // 2) * reps - 1

    expected = _reference_pauli_formula(
        steps, circuit.num_qubits, duration, order, reps
    )
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("terms", "observable", "time"),
    [
        ((("X", 1.0),), False, 1e16),
        ((("XX", 1.0), ("ZZ", -0.25)), True, 1e16),
        ((("XY", 0.5), ("YZ", -0.125), ("ZX", 0.25)), False, -1e16),
        ((("I", 1.0), ("Z", -0.5)), False, 1e308),
    ],
)
def test_dense_large_pauli_evolution_matches_the_exact_commuting_product(
    terms: tuple[tuple[str, float], ...], observable: bool, time: float
) -> None:
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparseObservable, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    width = len(terms[0][0])
    circuit = QuantumCircuit(width)
    operator: SparseObservable | SparsePauliOp | list[SparsePauliOp]
    if observable:
        operator = SparseObservable.from_list(list(terms))
    elif len(terms) > 1:
        operator = [SparsePauliOp.from_list([term]) for term in terms]
    else:
        operator = SparsePauliOp.from_list(terms)
    evolution = PauliEvolutionGate(operator, time=time, synthesis=MatrixExponential())
    circuit.append(evolution, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    identity = np.eye(2**width)
    expected = identity
    for label, coefficient in terms:
        angle = time * coefficient
        pauli = Pauli(label).to_matrix()
        expected = (cos(angle) * identity - 1j * sin(angle) * pauli) @ expected
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)
    assert type(evolution.synthesis) is MatrixExponential
    assert evolution.time == time


def test_large_angle_reduction_uses_its_own_decimal_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from decimal import ROUND_DOWN, DefaultContext, Inexact
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp

    from quport import pipeline

    angle = float(2**200)
    circuit = QuantumCircuit(1)
    circuit.append(PauliEvolutionGate(SparsePauliOp("X"), time=angle), [0])
    monkeypatch.setattr(
        pipeline, "_decimal_full_turn", pipeline._decimal_full_turn.__wrapped__
    )
    monkeypatch.setattr(DefaultContext, "Emax", 0)
    monkeypatch.setattr(DefaultContext, "Emin", 0)
    monkeypatch.setattr(DefaultContext, "clamp", 1)
    monkeypatch.setattr(DefaultContext, "rounding", ROUND_DOWN)
    monkeypatch.setitem(DefaultContext.traps, Inexact, True)

    translated = pipeline._translate_to_basis(circuit, ("u", "cx"), seed=0)

    expected = [[cos(angle), -1j * sin(angle)], [-1j * sin(angle), cos(angle)]]
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("ctrl_state", [0, 1])
def test_dense_large_pauli_evolution_preserves_a_controlled_inverse(
    ctrl_state: int,
) -> None:
    from cmath import exp
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    time = 1e16
    circuit = QuantumCircuit(2)
    hamiltonian = SparsePauliOp.from_list([("X", 1.0), ("I", 0.25)])
    evolution = PauliEvolutionGate(
        hamiltonian, time=time, synthesis=MatrixExponential()
    )
    circuit.append(
        AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        ),
        [0, 1],
    )

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    diagonal, off_diagonal = cos(time), 1j * sin(time)
    active = [ctrl_state, ctrl_state + 2]
    expected = np.eye(4, dtype=complex)
    expected[np.ix_(active, active)] = exp(time * 0.25j) * np.array(
        [[diagonal, off_diagonal], [off_diagonal, diagonal]]
    )
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("ctrl_state", [None, 0, 1])
def test_dense_commuting_paulis_reduce_unrounded_angles(ctrl_state: int | None) -> None:
    from cmath import exp
    from fractions import Fraction

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    time = 1e16
    terms = [("XX", 0.3), ("ZZ", -0.1), ("II", 0.125)]
    evolution = PauliEvolutionGate(
        SparsePauliOp.from_list(terms), time=time, synthesis=MatrixExponential()
    )
    operation = (
        evolution
        if ctrl_state is None
        else AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        )
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    identity = np.eye(4)
    expected = identity
    for word, coefficient in terms:
        # Here each exact product is the sum of its rounded float and a
        # representable correction. Evaluate those two phases independently.
        rounded = time * coefficient
        correction = float(Fraction(time) * Fraction(coefficient) - Fraction(rounded))
        phase = exp(-1j * rounded) * exp(-1j * correction)
        expected = (
            phase.real * identity + 1j * phase.imag * Pauli(word).to_matrix()
        ) @ expected
    if ctrl_state is not None:
        active = list(range(ctrl_state, 8, 2))
        controlled = np.eye(8, dtype=complex)
        controlled[np.ix_(active, active)] = expected.conj().T
        expected = controlled
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


def test_dense_irrational_single_site_evolution_reduces_the_exact_norm() -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    circuit = QuantumCircuit(1)
    generator = SparsePauliOp.from_list([("X", 1.0), ("Y", 0.25), ("Z", 1.0)])
    circuit.append(
        PauliEvolutionGate(generator, time=1e16, synthesis=MatrixExponential()), [0]
    )

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    # Analytic exponential for the norm sqrt(33)/4, evaluated with MPFR.
    diagonal = 0.9824637389339422 - 0.12982972845336013j
    off_diagonal = -0.03245743211334003 - 0.12982972845336013j
    expected = np.array(
        [[diagonal, off_diagonal], [-off_diagonal.conjugate(), diagonal.conjugate()]]
    )
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)


def test_dense_single_site_evolution_keeps_subnormal_identity_terms() -> None:
    from cmath import exp
    from math import cos, ldexp, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import GlobalPhaseGate, PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    time = ldexp(1.0, 1023)
    phase = ldexp(1.0, -51)
    generator = SparsePauliOp.from_list(
        [("XI", 3.0), ("ZI", 4.0), ("II", ldexp(1.0, -1074))]
    )
    circuit = QuantumCircuit(2)
    circuit.append(
        PauliEvolutionGate(generator, time=time, synthesis=MatrixExponential()), [0, 1]
    )

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    # Its radius times time overflows a float, but e^(i 5t) = (e^(it))^5.
    angle = complex(cos(time), sin(time)) ** 5
    identity = np.eye(2)
    axis = (3 * Pauli("X").to_matrix() + 4 * Pauli("Z").to_matrix()) / 5
    expected = exp(-1j * phase) * np.kron(
        angle.real * identity - 1j * angle.imag * axis, identity
    )
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)
    assert any(
        type(item.operation) is GlobalPhaseGate and item.operation.params == [-phase]
        for item in translated.data
    )


@pytest.mark.parametrize("ctrl_state", [0, 1])
def test_dense_noncommuting_projectors_keep_their_controlled_inverse_phase(
    ctrl_state: int,
) -> None:
    from cmath import exp
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparseObservable
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    time = 1e16
    # 8 |1><1| + 6 |r><r| = 7 I + 3 Y − 4 Z.
    generator = SparseObservable.from_list([("1", 8.0), ("r", 6.0)])
    evolution = PauliEvolutionGate(generator, time=time, synthesis=MatrixExponential())
    circuit = QuantumCircuit(2)
    circuit.append(
        AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        ),
        [0, 1],
    )

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    axis = (3 * Pauli("Y").to_matrix() - 4 * Pauli("Z").to_matrix()) / 5
    expected = np.eye(4, dtype=complex)
    active = [ctrl_state, ctrl_state + 2]
    expected[np.ix_(active, active)] = exp(7j * time) * (
        cos(5 * time) * np.eye(2) + 1j * sin(5 * time) * axis
    )
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)


def test_dense_single_site_evolution_adds_extreme_opposite_terms_exactly() -> None:
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    generator = SparsePauliOp.from_list(
        [("X", 1e308), ("X", 0.375), ("X", -1e308), ("Z", 0.5)]
    )
    circuit = QuantumCircuit(1)
    circuit.append(
        PauliEvolutionGate(generator, time=0.25, synthesis=MatrixExponential()), [0]
    )

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    axis = (3 * Pauli("X").to_matrix() + 4 * Pauli("Z").to_matrix()) / 5
    angle = 0.25 * 0.625
    expected = cos(angle) * np.eye(2) - 1j * sin(angle) * axis
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    ("duration", "ctrl_state"),
    [(0.0, None), (0.25, 0), (1e16, None), (-1e16, 0), (1e308, 1)],
)
def test_dense_local_projectors_factor_across_separate_wires(
    duration: float, ctrl_state: int | None
) -> None:
    from fractions import Fraction
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparseObservable
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    # Projectors on individual wires commute with the other wire's terms.
    # On each wire the two projectors are noncommuting.
    generator = [
        SparseObservable.from_list([("rII", 6.0), ("1II", 8.0)]),
        SparseObservable.from_list([("II+", 10.0), ("II0", 24.0), ("III", -0.125)]),
    ]
    evolution = PauliEvolutionGate(
        generator, time=duration, synthesis=MatrixExponential()
    )
    operation = (
        evolution
        if ctrl_state is None
        else AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        )
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    def turn(multiplier: float) -> complex:
        # Scale the exact angle to fit binary64, then use libm on its high and low parts.
        scaled = Fraction(duration) * Fraction(multiplier) / 32
        high = float(scaled)
        low = float(scaled - Fraction(high))
        return (complex(cos(high), sin(high)) * complex(cos(low), sin(low))) ** 32

    identity = np.eye(2)
    upper_axis = (3 * Pauli("Y").to_matrix() - 4 * Pauli("Z").to_matrix()) / 5
    lower_axis = (5 * Pauli("X").to_matrix() + 12 * Pauli("Z").to_matrix()) / 13
    upper_angle, lower_angle = turn(5.0), turn(13.0)
    upper = upper_angle.real * identity - 1j * upper_angle.imag * upper_axis
    lower = lower_angle.real * identity - 1j * lower_angle.imag * lower_axis
    unitary = turn(-23.875) * np.kron(upper, np.kron(identity, lower))
    if ctrl_state is None:
        expected = unitary
        assert all(len(item.qubits) <= 1 for item in translated.data)
    else:
        expected = np.eye(16, dtype=complex)
        active = list(range(ctrl_state, 16, 2))
        expected[np.ix_(active, active)] = unitary.conj().T
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("rotated", "duration", "ctrl_state"),
    [(False, 0.25, None), (False, 1e16, None), (False, 1e308, 0), (True, -1e16, 1)],
)
def test_dense_coupled_projectors_use_their_shared_pauli_bases(
    rotated: bool, duration: float, ctrl_state: int | None
) -> None:
    from fractions import Fraction
    from math import cos, sin, sqrt

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparseObservable
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    labels = ("r+", "lX", "YI") if rotated else ("00", "1Z", "ZI")
    generator = SparseObservable.from_list(
        [*zip(labels, (0.3, 0.125, -0.1), strict=True), ("II", 0.0625)]
    )
    evolution = PauliEvolutionGate(
        generator, time=duration, synthesis=MatrixExponential()
    )
    operation = (
        evolution
        if ctrl_state is None
        else AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        )
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    diagonal = []
    for index in range(4):
        upper = 1 if index < 2 else -1
        lower = 1 if index % 2 == 0 else -1
        eigenvalue = Fraction(0.0625) - upper * Fraction(0.1)
        if upper == 1 and lower == 1:
            eigenvalue += Fraction(0.3)
        if upper == -1:
            eigenvalue += lower * Fraction(0.125)
        # Each qubit is diagonal in its shared basis. Use independent libm
        # reduction of both parts of the exact scaled eigenvalue product.
        scaled = -Fraction(duration) * eigenvalue / 4
        high = float(scaled)
        low = float(scaled - Fraction(high))
        diagonal.append(
            (complex(cos(high), sin(high)) * complex(cos(low), sin(low))) ** 4
        )
    unitary = np.diag(diagonal)
    if rotated:
        x_basis = np.array([[1, 1], [1, -1]], dtype=complex) / sqrt(2)
        y_basis = np.diag([1, 1j]) @ x_basis
        basis = np.kron(y_basis, x_basis)
        unitary = basis @ unitary @ basis.conj().T
    if ctrl_state is None:
        expected = unitary
    else:
        expected = np.eye(8, dtype=complex)
        active = list(range(ctrl_state, 8, 2))
        expected[np.ix_(active, active)] = unitary.conj().T
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("shape", "duration", "ctrl_state"),
    [("overlap", 1e16, None), ("sectors", 1e308, 1), ("disjoint", -1e16, 0)],
)
def test_dense_projector_product_with_noncommuting_pauli_terms(
    shape: str, duration: float, ctrl_state: int | None
) -> None:
    from fractions import Fraction
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparseObservable, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    width = 4 if shape == "disjoint" else 3
    prefix = "I" * (width - 2)
    xx, zi = prefix + "XX", prefix + "ZI"
    projector = "00II" if shape == "disjoint" else "0ZZ"
    projector_terms = [(projector, 0.3), ("0" + "I" * (width - 1), 0.0625)]
    pauli_terms = (
        [(xx, 2.0), (prefix + "YY", 2.0), (zi, 3.0)]
        if shape == "sectors"
        else [(xx, 3.0), (zi, 4.0)]
    )
    generator = [
        SparseObservable.from_list(projector_terms),
        SparsePauliOp.from_list([*pauli_terms, ("I" * width, -0.125)]),
    ]
    evolution = PauliEvolutionGate(
        generator, time=duration, synthesis=MatrixExponential()
    )
    operation = (
        evolution
        if ctrl_state is None
        else AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        )
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    def turn(weight: Fraction | int) -> complex:
        scaled = Fraction(duration) * weight / 8
        high = float(scaled)
        low = float(scaled - Fraction(high))
        return (complex(cos(high), sin(high)) * complex(cos(low), sin(low))) ** 8

    eigenvalues = []
    for basis_index in range(1 << width):
        value = -Fraction(0.125)
        if basis_index < (1 << (width - 1)):
            value += Fraction(0.0625)
        if basis_index < 4:
            parity = (-1) ** basis_index.bit_count()
            value += (1 if shape == "disjoint" else parity) * Fraction(0.3)
        eigenvalues.append(turn(-value))

    identity = np.eye(1 << width)
    matrix_xx, matrix_zi = Pauli(xx).to_matrix(), Pauli(zi).to_matrix()
    five = turn(5)
    if shape == "sectors":
        # XX+YY cancels in the even sector and adds in the odd sector.
        parity = Pauli(prefix + "ZZ").to_matrix()
        even = (identity + parity) / 2
        odd = (identity - parity) / 2
        three = turn(3)
        bare = (three.real * identity - 1j * three.imag * matrix_zi) @ even + (
            five.real * identity - 1j * five.imag * (4 * matrix_xx + 3 * matrix_zi) / 5
        ) @ odd
    else:
        bare = (
            five.real * identity - 1j * five.imag * (3 * matrix_xx + 4 * matrix_zi) / 5
        )
    unitary = np.diag(eigenvalues) @ bare
    if ctrl_state is None:
        expected = unitary
    else:
        expected = np.eye(2 << width, dtype=complex)
        active = list(range(ctrl_state, 2 << width, 2))
        expected[np.ix_(active, active)] = unitary.conj().T
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("axis", "duration", "ctrl_state"),
    [("Z", 1e16, None), ("Y", 1e308, 0), ("X", -1e16, 1)],
)
def test_dense_projector_conditions_select_exact_pauli_sectors(
    axis: str, duration: float, ctrl_state: int | None
) -> None:
    from fractions import Fraction
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparseObservable
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    plus, minus = {"Z": "01", "Y": "rl", "X": "+-"}[axis]
    generator = SparseObservable.from_list(
        [
            (f"I{plus}X", 3.0),
            (f"I{minus}Y", 5.0),
            ("IIZ", 4.0),
            (f"I{minus}Z", 8.0),
            (f"I{plus}I", 0.3),
            (f"I{minus}I", -0.125),
            (f"I{axis}I", 0.1),
            ("III", 0.0625),
        ]
    )
    evolution = PauliEvolutionGate(
        generator, time=duration, synthesis=MatrixExponential()
    )
    operation = (
        evolution
        if ctrl_state is None
        else AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        )
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    def turn(factor: Fraction | int) -> complex:
        scaled = Fraction(duration) * factor / 32
        high = float(scaled)
        low = float(scaled - Fraction(high))
        return (complex(cos(high), sin(high)) * complex(cos(low), sin(low))) ** 32

    identity = np.eye(2)
    x, y, z = (Pauli(symbol).to_matrix() for symbol in "XYZ")
    spectator = Pauli(axis).to_matrix()
    plus_projector, minus_projector = (identity + spectator) / 2, (
        identity - spectator
    ) / 2
    plus_angle, minus_angle = turn(5), turn(13)
    plus_phase = turn(-Fraction(0.3) - Fraction(0.1) - Fraction(0.0625))
    minus_phase = turn(Fraction(0.125) + Fraction(0.1) - Fraction(0.0625))
    # The two sectors have different axes and exact norms 5 and 13.
    plus_block = plus_phase * (
        plus_angle.real * identity - 1j * plus_angle.imag * (3 * x + 4 * z) / 5
    )
    minus_block = minus_phase * (
        minus_angle.real * identity - 1j * minus_angle.imag * (5 * y + 12 * z) / 13
    )
    unitary = np.kron(
        identity,
        np.kron(plus_projector, plus_block) + np.kron(minus_projector, minus_block),
    )
    if ctrl_state is None:
        expected = unitary
    else:
        expected = np.eye(16, dtype=complex)
        active = list(range(ctrl_state, 16, 2))
        expected[np.ix_(active, active)] = unitary.conj().T
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("projector", "active_axis", "duration", "ctrl_state"),
    [("0", "X", 1e16, None), ("l", "Z", 1e308, 0), ("1", "Y", -1e16, 1)],
)
def test_dense_projector_expansion_reveals_another_conserved_wire(
    projector: str, active_axis: str, duration: float, ctrl_state: int | None
) -> None:
    from fractions import Fraction
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparseObservable
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    terms = [(projector + active_axis, 8.0), ("XI", 3.0)]
    if ctrl_state == 1:
        # An equivalent generator has projector factors on two distinct wires.
        terms += [("Ir", 0.6), ("II", -0.425)]
    else:
        terms += [("I" + active_axis, 0.3), ("II", -0.125)]
    evolution = PauliEvolutionGate(
        SparseObservable.from_list(terms), time=duration, synthesis=MatrixExponential()
    )
    operation = (
        evolution
        if ctrl_state is None
        else AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        )
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    def turn(weight: Fraction | int) -> complex:
        scaled = Fraction(duration) * weight / 8
        high = float(scaled)
        low = float(scaled - Fraction(high))
        return (complex(cos(high), sin(high)) * complex(cos(low), sin(low))) ** 8

    basis, sign = {"0": ("Z", 1), "1": ("Z", -1), "l": ("Y", -1)}[projector]
    identity = np.eye(2)
    x = Pauli("X").to_matrix()
    projector_axis = Pauli(basis).to_matrix()
    conserved = Pauli(active_axis).to_matrix()
    radius = turn(5)
    unitary = np.zeros((4, 4), dtype=complex)
    for sector in (1, -1):
        # Fix the lower Pauli's eigenvalue. The upper generator has axes 3 and ±4.
        scalar = -Fraction(0.125) + sector * (4 + Fraction(0.3))
        direction = (3 * x + sign * sector * 4 * projector_axis) / 5
        block = turn(-scalar) * (radius.real * identity - 1j * radius.imag * direction)
        unitary += np.kron(block, (identity + sector * conserved) / 2)
    if ctrl_state is None:
        expected = unitary
    else:
        expected = np.eye(8, dtype=complex)
        active = list(range(ctrl_state, 8, 2))
        expected[np.ix_(active, active)] = unitary.conj().T
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


def test_dense_anticommuting_evolution_reduces_an_irrational_norm() -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    generator = SparsePauliOp.from_list([("XX", 1.0), ("ZI", 1.0), ("YX", 0.25)])
    circuit = QuantumCircuit(2)
    circuit.append(
        PauliEvolutionGate(generator, time=1e16, synthesis=MatrixExponential()), [0, 1]
    )

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    # MPFR reference for cos(t sqrt(33)/4) and sin(t sqrt(33)/4)/(sqrt(33)/4).
    cosine = 0.9824637389339422
    scaled_sine = 0.12982972845336013
    paulis = (
        Pauli("XX").to_matrix()
        + Pauli("ZI").to_matrix()
        + 0.25 * Pauli("YX").to_matrix()
    )
    expected = cosine * np.eye(4) - 1j * scaled_sine * paulis
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("ctrl_state", [0, 1])
def test_dense_anticommuting_family_preserves_a_controlled_inverse(
    ctrl_state: int,
) -> None:
    from cmath import exp
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    # These five two-qubit Pauli words all anticommute and have norm 5.
    words = [("IX", 2.0), ("IY", -2.0), ("XZ", 2.0), ("YZ", 2.0), ("ZZ", 3.0)]
    time, identity_phase = -1e16, -0.125
    generator = SparsePauliOp.from_list([*words, ("II", identity_phase)])
    evolution = PauliEvolutionGate(generator, time=time, synthesis=MatrixExponential())
    circuit = QuantumCircuit(3)
    circuit.append(
        AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        ),
        circuit.qubits,
    )

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    axis = sum(coeff * Pauli(label).to_matrix() for label, coeff in words) / 5
    active = list(range(ctrl_state, 8, 2))
    expected = np.eye(8, dtype=complex)
    expected[np.ix_(active, active)] = exp(1j * time * identity_phase) * (
        cos(5 * time) * np.eye(4) + 1j * sin(5 * time) * axis
    )
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


def test_dense_anticommuting_evolution_keeps_a_shared_spectator_and_subnormal_phase() -> (
    None
):
    from cmath import exp
    from math import cos, ldexp, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import GlobalPhaseGate, PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    time = ldexp(1.0, 1023)
    phase = ldexp(1.0, -51)
    generator = SparsePauliOp.from_list(
        [("XZ", 3.0), ("ZZ", 4.0), ("II", ldexp(1.0, -1074))]
    )
    circuit = QuantumCircuit(2)
    circuit.append(
        PauliEvolutionGate(generator, time=time, synthesis=MatrixExponential()),
        circuit.qubits,
    )

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    angle = complex(cos(time), sin(time)) ** 5
    axis = (3 * Pauli("XZ").to_matrix() + 4 * Pauli("ZZ").to_matrix()) / 5
    expected = exp(-1j * phase) * (angle.real * np.eye(4) - 1j * angle.imag * axis)
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)
    assert any(
        type(item.operation) is GlobalPhaseGate and item.operation.params == [-phase]
        for item in translated.data
    )


@pytest.mark.parametrize(
    ("time_exponent", "ctrl_state"), [(None, None), (None, 0), (None, 1), (1023, None)]
)
def test_dense_pauli_components_keep_cached_time_and_control_phase(
    time_exponent: int | None, ctrl_state: int | None
) -> None:
    from cmath import exp
    from math import cos, ldexp, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import GlobalPhaseGate, PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    time = 1e16 if time_exponent is None else ldexp(1.0, time_exponent)
    scalar = -0.75 if time_exponent is None else ldexp(1.0, -1074)
    # Two anticommuting pairs and a singleton share wires but commute across groups.
    words = (
        (("XXI", -3.0), ("ZII", 4.0)),
        (("IXX", 5.0), ("IXZ", -12.0)),
        (("IXI", 1.0),),
    )
    generator = SparsePauliOp.from_list(
        [*(term for component in words for term in component), ("III", scalar)]
    )
    evolution = PauliEvolutionGate(generator, time=0.125, synthesis=MatrixExponential())
    cached = evolution.definition
    evolution.time = time
    operation = (
        evolution
        if ctrl_state is None
        else AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        )
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    identity = np.eye(8)
    unitary = exp(-1j * (scalar * time)) * identity
    for component, radius in zip(words, (5, 13, 1), strict=True):
        # Integer-radius phases can be evaluated without forming radius × time.
        phase = complex(cos(time), sin(time)) ** radius
        axis = sum(weight * Pauli(label).to_matrix() for label, weight in component)
        unitary = (phase.real * identity - 1j * phase.imag * axis / radius) @ unitary
    if ctrl_state is None:
        expected = unitary
    else:
        active = list(range(ctrl_state, 16, 2))
        expected = np.eye(16, dtype=complex)
        expected[np.ix_(active, active)] = unitary.conj().T
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)
    assert evolution.definition is cached
    if time_exponent is not None:
        assert any(
            type(item.operation) is GlobalPhaseGate
            and item.operation.params == [-scalar * time]
            for item in translated.data
        )


@pytest.mark.parametrize(("axis", "ctrl_state"), [("X", None), ("Y", 0), ("Z", 1)])
def test_dense_pauli_symmetry_sectors_keep_the_controlled_phase(
    axis: str, ctrl_state: int | None
) -> None:
    from cmath import exp
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    time = 1e16
    # In the positive sector the target has 3 X + 4 Z. The negative sector
    # cancels its X coefficient, leaving 4 Z and a different identity term.
    generator = SparsePauliOp.from_list(
        [
            ("IX", 1.5),
            ("IZ", 4.0),
            (axis + "X", 1.5),
            (axis + "I", -0.25),
            ("II", 0.125),
        ]
    )
    evolution = PauliEvolutionGate(generator, time=time, synthesis=MatrixExponential())
    operation = (
        evolution
        if ctrl_state is None
        else AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        )
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    identity = np.eye(2)
    symmetry = Pauli(axis).to_matrix()
    positive = exp(0.125j * time) * (
        cos(5 * time) * identity
        - 1j
        * sin(5 * time)
        * (3 * Pauli("X").to_matrix() + 4 * Pauli("Z").to_matrix())
        / 5
    )
    negative = exp(-0.375j * time) * (
        cos(4 * time) * identity - 1j * sin(4 * time) * Pauli("Z").to_matrix()
    )
    unitary = np.kron((identity + symmetry) / 2, positive) + np.kron(
        (identity - symmetry) / 2, negative
    )
    if ctrl_state is None:
        expected = unitary
    else:
        active = list(range(ctrl_state, 8, 2))
        expected = np.eye(8, dtype=complex)
        expected[np.ix_(active, active)] = unitary.conj().T
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


def test_dense_pauli_symmetry_keeps_a_tiny_sector_phase_on_the_middle_wire() -> None:
    from cmath import exp
    from math import cos, ldexp, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate, PhaseGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _range_reduced_evolution, _translate_to_basis

    time = ldexp(1.0, 1023)
    tiny_phase = ldexp(1.0, -51)
    generator = SparsePauliOp.from_list(
        [
            ("IIX", 1.5),
            ("IIZ", 4.0),
            ("IZX", 1.5),
            ("XII", 1.5),
            ("ZII", 4.0),
            ("XZI", 1.5),
            ("IZI", ldexp(1.0, -1074)),
            ("III", 0.125),
        ]
    )
    evolution = PauliEvolutionGate(generator, time=time, synthesis=MatrixExponential())
    circuit = QuantumCircuit(3)
    circuit.append(evolution, circuit.qubits)

    reduced = _range_reduced_evolution(evolution)
    assert reduced is not None
    assert any(
        type(item.operation) is PhaseGate
        and item.operation.params == [2 * tiny_phase]
        and item.qubits == (reduced.qubits[1],)
        for item in reduced.data
    )
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    identity = np.eye(2)
    z = Pauli("Z").to_matrix()
    turn = complex(cos(time), sin(time))
    plus_angle, minus_angle = turn**5, turn**4
    positive = (
        plus_angle.real * identity
        - 1j * plus_angle.imag * (3 * Pauli("X").to_matrix() + 4 * z) / 5
    )
    negative = minus_angle.real * identity - 1j * minus_angle.imag * z
    expected = exp(-0.125j * time) * (
        exp(-1j * tiny_phase) * np.kron(positive, np.kron((identity + z) / 2, positive))
        + exp(1j * tiny_phase)
        * np.kron(negative, np.kron((identity - z) / 2, negative))
    )
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("symmetry", "ctrl_state"), [("ZZ", None), ("ZZ", 0), ("ZY", 1)]
)
def test_dense_pauli_multiwire_symmetry_preserves_the_controlled_phase(
    symmetry: str, ctrl_state: int | None
) -> None:
    from cmath import exp
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    time = 1e16
    second = ("YY", -1.5) if symmetry == "ZZ" else ("YZ", 1.5)
    generator = SparsePauliOp.from_list(
        [("XX", 1.5), second, ("ZI", 4.0), (symmetry, -0.25), ("II", 0.125)]
    )
    evolution = PauliEvolutionGate(generator, time=time, synthesis=MatrixExponential())
    operation = (
        evolution
        if ctrl_state is None
        else AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        )
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    # In the Clifford basis the positive sector has a 3/4/5 axis and the
    # negative sector cancels its transverse term, leaving a Z rotation.
    basis = QuantumCircuit(2)
    if symmetry == "ZY":
        basis.sdg(0)
        basis.h(0)
    basis.cx(1, 0)
    change = Operator(basis).data
    identity = np.eye(2)
    z = Pauli("Z").to_matrix()
    transverse = Pauli("X" if symmetry == "ZZ" else "Y").to_matrix()
    positive = exp(0.125j * time) * (
        cos(5 * time) * identity - 1j * sin(5 * time) * (3 * transverse + 4 * z) / 5
    )
    negative = exp(-0.375j * time) * (cos(4 * time) * identity - 1j * sin(4 * time) * z)
    internal = np.kron(positive, (identity + z) / 2) + np.kron(
        negative, (identity - z) / 2
    )
    unitary = change.conj().T @ internal @ change
    if ctrl_state is None:
        expected = unitary
    else:
        active = list(range(ctrl_state, 8, 2))
        expected = np.eye(8, dtype=complex)
        expected[np.ix_(active, active)] = unitary.conj().T
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


def test_three_wire_pauli_symmetry_preserves_a_subnormal_sector_phase() -> None:
    from cmath import exp
    from math import cos, ldexp, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate, PhaseGate
    from qiskit.quantum_info import Operator, Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _range_reduced_evolution, _translate_to_basis

    time = ldexp(1.0, 1023)
    tiny_phase = ldexp(1.0, -51)
    generator = SparsePauliOp.from_list(
        [
            ("XXI", 1.5),
            ("YYZ", -1.5),
            ("ZII", 4.0),
            ("IXX", 1.0),
            ("ZZZ", ldexp(1.0, -1074)),
            ("III", 0.125),
        ]
    )
    evolution = PauliEvolutionGate(generator, time=time, synthesis=MatrixExponential())
    circuit = QuantumCircuit(3)
    circuit.append(evolution, circuit.qubits)

    reduced = _range_reduced_evolution(evolution)
    assert reduced is not None
    assert any(
        type(item.operation) is PhaseGate
        and item.operation.params == [2 * tiny_phase]
        and item.qubits == (reduced.qubits[0],)
        for item in reduced.data
    )
    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    basis = QuantumCircuit(3)
    basis.cx(1, 0)
    basis.cx(2, 0)
    change = Operator(basis).data
    identity = np.eye(4)
    turn = complex(cos(time), sin(time))
    z = Pauli("ZI").to_matrix()
    commuting = turn.real * identity - 1j * turn.imag * Pauli("IX").to_matrix()
    plus_angle, minus_angle = turn**5, turn**4
    positive = (
        exp(-1j * tiny_phase)
        * commuting
        @ (
            plus_angle.real * identity
            - 1j * plus_angle.imag * (3 * Pauli("XX").to_matrix() + 4 * z) / 5
        )
    )
    negative = (
        exp(1j * tiny_phase)
        * commuting
        @ (minus_angle.real * identity - 1j * minus_angle.imag * z)
    )
    internal = np.kron(positive, np.diag([1, 0])) + np.kron(negative, np.diag([0, 1]))
    expected = exp(-0.125j * time) * change.conj().T @ internal @ change
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


def test_dense_pauli_fallback_keeps_ordinary_and_unsupported_sectors_native() -> None:
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparseObservable, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _range_reduced_evolution

    ordinary = PauliEvolutionGate(
        SparsePauliOp.from_list([("XX", 1.0), ("ZI", 1.0)]),
        time=0.5,
        synthesis=MatrixExponential(),
    )
    nonclique = PauliEvolutionGate(
        SparsePauliOp.from_list([("IX", 1.0), ("IY", 1.0), ("XI", 1.0), ("YX", 1.0)]),
        time=1e16,
        synthesis=MatrixExponential(),
    )
    one_bad_sector = PauliEvolutionGate(
        SparsePauliOp.from_list(
            [
                ("IIX", 0.5),
                ("IIY", 0.5),
                ("IXI", 1.0),
                ("IYX", 0.5),
                ("ZIX", 0.5),
                ("ZIY", 0.5),
                ("ZYX", 0.5),
            ]
        ),
        time=1e16,
        synthesis=MatrixExponential(),
    )
    incompatible_projectors = PauliEvolutionGate(
        SparseObservable.from_list([("00", 1.0), ("XI", 0.5)]),
        time=1e16,
        synthesis=MatrixExponential(),
    )
    off_axis_projector = PauliEvolutionGate(
        SparseObservable.from_list([("0X", 1.0), ("XI", 0.5), ("IY", 0.25)]),
        time=1e16,
        synthesis=MatrixExponential(),
    )
    odd_pauli_parity = PauliEvolutionGate(
        SparseObservable.from_list([("00Z", 1.0), ("IIX", 0.5)]),
        time=1e16,
        synthesis=MatrixExponential(),
    )
    assert _range_reduced_evolution(ordinary) is None
    assert _range_reduced_evolution(nonclique) is None
    assert _range_reduced_evolution(one_bad_sector) is None
    assert _range_reduced_evolution(incompatible_projectors) is None
    assert _range_reduced_evolution(off_axis_projector) is None
    assert _range_reduced_evolution(odd_pauli_parity) is None


@pytest.mark.parametrize(
    ("scalar", "axes", "norm", "duration", "ctrl_state"),
    [
        (0.3, (3.0, 4.0, 0.0), 5.0, 1e16, None),
        (0.125, (3.0, -4.0, 12.0), 13.0, 1e308, 0),
        (-0.0625, (0.375, 0.5, 1.5), 1.625, -1e16, 1),
    ],
)
def test_large_off_diagonal_hamiltonian_matches_the_exact_one_qubit_exponential(
    scalar: float,
    axes: tuple[float, float, float],
    norm: float,
    duration: float,
    ctrl_state: int | None,
) -> None:
    from fractions import Fraction
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import HamiltonianGate
    from qiskit.quantum_info import Operator, Pauli

    from quport.pipeline import _translate_to_basis

    identity = np.eye(2)
    vector = sum(
        coefficient * Pauli(letter).to_matrix()
        for coefficient, letter in zip(axes, "XYZ", strict=True)
    )
    evolution = HamiltonianGate(scalar * identity + vector, duration)
    operation = (
        evolution
        if ctrl_state is None
        else AnnotatedOperation(
            evolution, [InverseModifier(), ControlModifier(1, ctrl_state)]
        )
    )
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    def turn(weight: float) -> complex:
        scaled = Fraction(duration) * Fraction(weight) / 16
        high = float(scaled)
        low = float(scaled - Fraction(high))
        return (complex(cos(high), sin(high)) * complex(cos(low), sin(low))) ** 16

    angle = turn(norm)
    unitary = turn(-scalar) * (angle.real * identity - 1j * angle.imag * vector / norm)
    if ctrl_state is None:
        expected = unitary
    else:
        expected = np.eye(4, dtype=complex)
        active = [ctrl_state, ctrl_state + 2]
        expected[np.ix_(active, active)] = unitary.conj().T
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("width", "pairs", "duration", "ctrl_state", "power"),
    [
        (2, ((0, 2), (1, 3)), 1e16, None, None),
        (3, ((0, 7), (2, 4)), 1e308, 0, None),
        (2, ((0, 3),), -0.125, 1, 10**17 + 1),
        (2, ((0, 1),), 1e308, None, 0),
    ],
)
def test_large_hamiltonian_with_independent_pairs_preserves_every_phase(
    width: int,
    pairs: tuple[tuple[int, int], ...],
    duration: float,
    ctrl_state: int | None,
    power: int | None,
) -> None:
    from fractions import Fraction
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.circuit.library import HamiltonianGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import (
        _range_reduced_hamiltonian_evolution,
        _translate_to_basis,
    )

    evolution_time = Fraction(duration) * (1 if power is None else power)

    def turn(weight: float) -> complex:
        scaled = evolution_time * Fraction(weight) / 16
        high = float(scaled)
        low = float(scaled - Fraction(high))
        return (complex(cos(high), sin(high)) * complex(cos(low), sin(low))) ** 16

    size = 1 << width
    weights = [(-1) ** basis * (basis + 1) / 8 for basis in range(size)]
    generator = np.diag(np.array(weights, dtype=complex))
    expected = np.diag([turn(-weight) for weight in weights])
    identity = np.eye(2)
    blocks = (
        (0.125, np.array([[12, 3 + 4j], [3 - 4j, -12]]), 13.0),
        (0.3, np.array([[0, 3 - 4j], [3 + 4j, 0]]), 5.0),
    )
    for pair, (scalar, axis, radius) in zip(pairs, blocks):
        indices = np.ix_(pair, pair)
        generator[indices] = scalar * identity + axis
        angle = turn(radius)
        expected[indices] = turn(-scalar) * (
            angle.real * identity - 1j * angle.imag * axis / radius
        )

    evolution = HamiltonianGate(generator, duration)
    modifiers = []
    if power is not None:
        # Check that synthesis has an analytic plan before asking it to power
        # the circuit. The native fallback can repeat the circuit per exponent.
        assert _range_reduced_hamiltonian_evolution(evolution, power=power) is not None
        modifiers.append(PowerModifier(power))
    if ctrl_state is not None:
        modifiers.extend((InverseModifier(), ControlModifier(1, ctrl_state)))
        active = range(ctrl_state, 2 * size, 2)
        controlled = np.eye(2 * size, dtype=complex)
        controlled[np.ix_(active, active)] = expected.conj().T
        expected = controlled
    operation = AnnotatedOperation(evolution, modifiers) if modifiers else evolution
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    "form", ["one qubit", "noncontiguous pair", "branch cut", "weighted"]
)
def test_large_fractional_hamiltonian_preserves_each_eigenphase(form: str) -> None:
    from math import hypot

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import HamiltonianGate
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    # Independent 150-digit spectral reference for the exact binary64
    # duration, applying the integer power before the shifted principal root.
    upper = 3 - 4j
    if form == "noncontiguous pair":
        duration, exponent, control_state = 1e16, 10**12 + 1, 1
        diagonal, pair = (0.125, -0.25, 0.375, -0.5), (0, 3)
        plus, minus = 0.5022113197065012 - 0.8647449279172758j, (
            0.03586261134292384 + 0.9993567296554651j
        )
    elif form == "weighted":
        duration, exponent, control_state = 0.125, 10**7 + 1, 0
        diagonal, pair = (8e16, 0.0, 0.0, -8e16), (0, 3)
        upper = 8e16 + 0j
        plus, minus = 0.8857230355394556 - 0.46421407164666195j, (
            0.8857230355394556 + 0.46421407164666195j
        )
    elif form == "branch cut":
        duration, exponent, control_state = 6.283185307182728e-15, 10**14, 0
        diagonal, pair = (0.0, 0.0), (0, 1)
        # The two phases straddle +π on the same side of the shifted cut.
        plus, minus = 7.853647966128834e-13 + 1j, -7.853647966128834e-13 + 1j
    else:
        duration, exponent, control_state = 0.125, 10**14 + 1, 0
        diagonal, pair = (0.3, 0.3), (0, 1)
        plus, minus = 0.8584742840623812 - 0.5128566111532364j, (
            0.984839156104394 - 0.17346998761625923j
        )

    size = len(diagonal)
    generator = np.diag(np.array(diagonal, dtype=complex))
    left, right = pair
    generator[left, right], generator[right, left] = upper, upper.conjugate()
    indices = np.ix_(pair, pair)
    identity = np.eye(2)
    scalar = (diagonal[left] + diagonal[right]) / 2
    radius = hypot(upper.real, upper.imag, (diagonal[left] - diagonal[right]) / 2)
    axis = (generator[indices] - scalar * identity) / radius
    unitary = np.eye(size, dtype=complex)
    unitary[indices] = (plus + minus) / 2 * identity + (plus - minus) / 2 * axis
    if form == "noncontiguous pair":
        unitary[1, 1] = 0.7515803715131112 - 0.6596415277680854j
        unitary[2, 2] = 0.8821992725202107 - 0.47087625079718237j
    expected = np.eye(2 * size, dtype=complex)
    expected[control_state::2, control_state::2] = unitary

    evolution = HamiltonianGate(generator, duration)
    power = PowerModifier(exponent)
    root = PowerModifier(0.5)
    control = ControlModifier(1, control_state)
    if size == 4:
        operation = AnnotatedOperation(
            AnnotatedOperation(evolution, [power, control]), root
        )
    else:
        operation = AnnotatedOperation(evolution, [power, root, control])
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=1, compute_qubits_per_qpu=circuit.num_qubits, comm_qubits_per_qpu=0
        )
    )
    reference = circuit.copy_empty_like()
    reference.unitary(expected, reference.qubits)
    assert verify_distributed_program(circuit, {0: reference}, (), arch, atol=1e-12)


@pytest.mark.parametrize("width", [1, 2])
def test_large_off_diagonal_hamiltonian_preserves_a_replaced_definition(
    width: int,
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import HamiltonianGate
    from qiskit.quantum_info import Operator, Pauli

    from quport.pipeline import _translate_to_basis

    evolution = HamiltonianGate(Pauli("I" * (width - 1) + "X").to_matrix(), 1e16)
    replacement = QuantumCircuit(width, global_phase=0.125)
    replacement.y(0)
    evolution.definition = replacement
    circuit = QuantumCircuit(width)
    circuit.append(evolution, circuit.qubits)

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    np.testing.assert_allclose(
        Operator(translated).data, Operator(replacement).data, rtol=0, atol=1e-14
    )


@pytest.mark.parametrize("name", ["hamiltonian", "linear_function"])
def test_cached_library_definition_executes_custom_gates(name: str) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import HamiltonianGate, LinearFunction
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    expected = QuantumCircuit(2)
    expected.cx(0, 1)
    namesake = expected.to_gate()
    namesake.name = "swap"
    replacement = QuantumCircuit(2)
    replacement.append(namesake, replacement.qubits)
    gate = (
        HamiltonianGate(np.eye(4), 0.3)
        if name == "hamiltonian"
        else LinearFunction(np.eye(2, dtype=bool))
    )
    gate.definition = replacement
    source = QuantumCircuit(2)
    source.append(gate, source.qubits)

    translated = _translate_to_basis(source, ("u", "cx"), seed=0)

    np.testing.assert_allclose(
        Operator(translated).data, Operator(expected).data, rtol=0, atol=1e-13
    )


@pytest.mark.parametrize(
    "name", ["rz", "rxx", "ryy", "rzz", "rzx", "p", "u1", "cp", "cry"]
)
def test_basis_translation_keeps_the_full_unitary_of_a_large_rotation(
    name: str,
) -> None:
    from numpy.testing import assert_allclose
    from qiskit import QuantumCircuit
    from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    operation_type = type(get_standard_gate_name_mapping()[name])
    options = {"ctrl_state": 0} if name in {"cp", "cry"} else {}
    operation = operation_type(1e16, **options)
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)
    basis = ("rz", "sx", "x", "cx") if name in {"p", "u1", "cp", "cry"} else ("u", "cx")

    translated = _translate_to_basis(circuit, basis, seed=0)

    assert_allclose(
        Operator(translated).data, Operator(circuit).data, rtol=0, atol=1e-14
    )
    assert circuit.data[0].operation.params == [1e16]


@pytest.mark.parametrize(
    ("name", "angles"),
    [
        ("u", (0.3, 1e16, 0.5)),
        ("u2", (1e16, 0.0)),
        ("u3", (1e16, 0.3, 0.5)),
        ("cu", (0.3, 0.5, 0.7, 1e16)),
        ("cu3", (1e16, 0.3, 0.5)),
        ("r", (0.3, 1e16)),
        ("xx_minus_yy", (1e16, 0.3)),
        ("xx_plus_yy", (1e16, 0.3)),
    ],
)
def test_basis_translation_keeps_large_multi_angle_gates(
    name: str, angles: tuple[float, ...]
) -> None:
    from cmath import exp
    from math import cos, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UGate
    from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    operation_type = type(get_standard_gate_name_mapping()[name])
    options = {"ctrl_state": 0} if name in {"cu", "cu3"} else {}
    operation = operation_type(*angles, **options)
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    if name == "u":
        theta, phi, lam = angles
        c, s = cos(theta / 2), sin(theta / 2)
        p, l = exp(1j * phi), exp(1j * lam)
        expected = np.array([[c, -l * s], [p * s, p * l * c]])
    elif name == "cu":
        theta, phi, lam, gamma = angles
        expected = np.eye(4, dtype=complex)
        expected[::2, ::2] = exp(1j * gamma) * UGate(theta, phi, lam).to_matrix()
    else:
        expected = Operator(circuit).data

    translated = _translate_to_basis(circuit, ("rz", "sx", "x", "cx"), seed=0)

    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)
    assert circuit.data[0].operation.params == list(angles)


@pytest.mark.parametrize(
    "basis",
    [("rz", "sx", "x", "cx"), ("u", "cx"), ("u3", "cx"), ("rz", "ry", "cx")],
)
@pytest.mark.parametrize(
    ("name", "angles", "parameter_position"),
    [
        ("rx", (1e16,), 0),
        ("ry", (1e16,), 0),
        ("rz", (1e16,), 0),
        ("p", (1e16,), 0),
        ("u1", (1e16,), 0),
        ("r", (1e16, 0.3), 0),
        ("r", (0.3, 1e16), 1),
        ("u", (1e16, 0.3, 0.5), 0),
        ("u2", (1e16, 0.0), 0),
        ("u3", (1e16, 0.3, 0.5), 0),
        ("cp", (1e16,), 0),
        ("cry", (1e16,), 0),
        ("cu1", (1e16,), 0),
        ("cu", (0.3, 0.5, 0.7, 1e16), 3),
        ("cu3", (0.3, 1e16, 0.0), 1),
    ],
)
def test_basis_translation_preserves_late_bound_large_angles(
    basis: tuple[str, ...],
    name: str,
    angles: tuple[float, ...],
    parameter_position: int,
) -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import UGate
    from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    constructor = type(get_standard_gate_name_mapping()[name])
    parameter = Parameter("angle")
    symbolic_angles = list(angles)
    symbolic_angles[parameter_position] = parameter
    options = {"ctrl_state": 0} if name in {"cp", "cry", "cu1", "cu", "cu3"} else {}
    operation = constructor(*symbolic_angles, **options)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, source.qubits)
    if name == "cu":
        theta, phi, lam, gamma = angles
        expected = np.eye(4, dtype=complex)
        expected[::2, ::2] = exp(1j * gamma) * UGate(theta, phi, lam).to_matrix()
    else:
        expected = Operator(constructor(*angles, **options)).data

    translated = _translate_to_basis(source, basis, seed=0)
    bound = translated.assign_parameters({parameter: angles[parameter_position]})

    np.testing.assert_allclose(Operator(bound).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("gate", "basis"),
    [
        ("p", ("rz", "sx", "x", "cx")),
        ("cp", ("u", "cx")),
        ("crz", ("rz", "sx", "x", "cx")),
        ("cry", ("ry", "rz", "cx")),
    ],
)
@pytest.mark.parametrize("divisor", [1, 2, -4])
def test_public_compilers_keep_late_bound_tiny_rotations(
    gate: str, basis: tuple[str, ...], divisor: int
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = Parameter("angle")
    source = QuantumCircuit(1 if gate == "p" else 2)
    argument = (-angle if divisor < 0 else angle) / abs(divisor)
    getattr(source, gate)(argument, *range(source.num_qubits))
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        for value in (1e-16, -1e-16):
            expected = Operator(source.assign_parameters({angle: value})).data
            bound = output.assign_parameters({angle: value})
            np.testing.assert_allclose(
                Operator.from_circuit(bound).data, expected, rtol=0, atol=1e-30
            )


@pytest.mark.parametrize("ctrl_state", [0, 1])
@pytest.mark.parametrize("annotated", [False, True])
def test_phase_and_cx_basis_keeps_representable_late_bound_controlled_phase(
    ctrl_state: int, annotated: bool
) -> None:
    from cmath import exp
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import CPhaseGate, PhaseGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    source = QuantumCircuit(2)
    if annotated:
        operation = AnnotatedOperation(
            PhaseGate(theta / 4), [ControlModifier(1, ctrl_state), InverseModifier()]
        )
    else:
        operation = CPhaseGate(theta / 4, ctrl_state=ctrl_state)
    source.append(operation, [0, 1])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("p", "cx"),
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {"p", "cx"}
        assert set(output.parameters) == {theta}
        for value in (-8 * ulp(0.0), 8 * ulp(0.0), -1e-16, 1e-16):
            selected = 2 | ctrl_state
            expected = np.eye(4, dtype=complex)
            angle = -value if annotated else value
            expected[selected, selected] = exp(1j * (angle / 4))
            bound = output.assign_parameters({theta: value})
            np.testing.assert_array_equal(Operator.from_circuit(bound).data, expected)


@pytest.mark.parametrize("name", ["cp", "crz"])
@pytest.mark.parametrize("basis", [("p", "cx"), ("u", "cx"), ("rz", "cx")])
@pytest.mark.parametrize("late_bind", [False, True])
def test_public_compilers_keep_open_diagonal_rotations(
    name: str, basis: tuple[str, ...], late_bind: bool
) -> None:
    from cmath import exp
    from math import ulp
    from sys import float_info

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import CPhaseGate, CRZGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    value = -16 * ulp(0.0) if late_bind else 1.5 * float_info.min
    theta = Parameter("theta")
    source = QuantumCircuit(2)
    gate = CPhaseGate if name == "cp" else CRZGate
    source.append(gate(theta if late_bind else value, ctrl_state=0), [0, 1])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*basis, "global_phase"}
        expected = np.eye(4, dtype=complex)
        if name == "cp":
            expected[2, 2] = exp(1j * value)
        else:
            expected[0, 0] = exp(-1j * (value / 2))
            expected[2, 2] = exp(1j * (value / 2))
        circuit = output.assign_parameters({theta: value}) if late_bind else output
        np.testing.assert_array_equal(Operator.from_circuit(circuit).data, expected)


@pytest.mark.parametrize(
    ("kind", "state", "basis"),
    [
        ("u", None, ("p", "cx")),
        ("u", None, ("rz", "sx", "x", "cx")),
        ("u3", None, ("p", "cx")),
        ("cu", 0, ("u", "cx")),
        ("cu", 1, ("p", "cx")),
        ("cu", 0, ("rz", "sx", "x", "cx")),
        ("cu3", 0, ("p", "cx")),
        ("cu3", 1, ("rz", "sx", "x", "cx")),
    ],
)
@pytest.mark.parametrize("late_bind", [False, True])
def test_public_compilers_keep_zero_theta_euler_phases(
    kind: str, state: int | None, basis: tuple[str, ...], late_bind: bool
) -> None:
    from cmath import exp
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import CU3Gate, CUGate, U3Gate, UGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    unit = ulp(0.0)
    phase_values = [-16 * unit, 32 * unit]
    if kind == "cu":
        phase_values.append(-8 * unit)
    parameters = [Parameter(name) for name in ("phi", "lam", "gamma")]
    params = parameters[: len(phase_values)]
    bound = dict(zip(params, phase_values, strict=True))
    constructor = {"u": UGate, "u3": U3Gate, "cu": CUGate, "cu3": CU3Gate}[kind]
    options = {} if state is None else {"ctrl_state": state}
    operation = constructor(0, *(params if late_bind else phase_values), **options)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, source.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    diagonal = np.ones(1 << source.num_qubits, dtype=complex)
    phi, lam = phase_values[:2]
    if state is None:
        diagonal[1] = exp(1j * (phi + lam))
    else:
        gamma = phase_values[2] if kind == "cu" else 0
        diagonal[state] = exp(1j * gamma)
        diagonal[2 | state] = exp(1j * (phi + lam + gamma))
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*basis, "global_phase"}
        circuit = output.assign_parameters(bound) if late_bind else output
        np.testing.assert_array_equal(
            Operator.from_circuit(circuit).data, np.diag(diagonal)
        )


@pytest.mark.parametrize(
    ("kind", "state", "phases", "diagonal_angles"),
    [
        ("u", None, (1e16, 1.0), (0.0, 1e16)),
        ("u3", None, (-1e16, 1.0), (0.0, -1e16)),
        ("cu", 0, (1e16, 1.0, 0.25), (0.25, 0.0, 1e16, 0.0)),
        ("cu", 1, (-1e16, 0.25, 1e16), (0.0, 1e16, 0.0, 0.25)),
        ("cu3", 1, (1e16, 1.0), (0.0, 0.0, 0.0, 1e16)),
    ],
)
def test_bound_zero_theta_euler_keeps_native_addition_order(
    kind: str,
    state: int | None,
    phases: tuple[float, ...],
    diagonal_angles: tuple[float, ...],
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import CU3Gate, CUGate, U3Gate, UGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed

    constructor = {"u": UGate, "u3": U3Gate, "cu": CUGate, "cu3": CU3Gate}[kind]
    options = {} if state is None else {"ctrl_state": state}
    operation = constructor(0, *phases, **options)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, source.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=("p", "cx"),
    )
    distributed = compile_distributed(source, cfg, seed=0)
    expected = np.diag(np.exp(1j * np.asarray(diagonal_angles)))
    for circuit in (distributed.basis_circuit, distributed.physical_circuit):
        np.testing.assert_allclose(
            Operator.from_circuit(circuit).data, expected, rtol=0, atol=2e-15
        )


@pytest.mark.parametrize(
    ("kind", "state", "basis", "axis"),
    [
        ("r", None, ("rx", "cx"), "rx"),
        ("r", None, ("rx", "rz", "cx"), "rx"),
        ("u", None, ("ry", "cx"), "ry"),
        ("u3", None, ("ry", "cx"), "ry"),
        ("cu", 1, ("cry", "cx"), "cry"),
        ("cu3", 1, ("cry", "cx"), "cry"),
        ("cu", 0, ("cry", "x", "cx"), "cry"),
        ("cu3", 0, ("cry", "x", "cx"), "cry"),
    ],
)
@pytest.mark.parametrize("late_bind", [False, True])
def test_public_compilers_keep_native_axis_euler_rotations(
    kind: str, state: int | None, basis: tuple[str, ...], axis: str, late_bind: bool
) -> None:
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    constructor = type(get_standard_gate_name_mapping()[kind])
    options = {} if state is None else {"ctrl_state": state}
    phases = {"r": (0,), "u": (0, 0), "u3": (0, 0), "cu": (0, 0, 0), "cu3": (0, 0)}[
        kind
    ]
    theta = Parameter("theta")
    small = 6 * ulp(0.0)
    operation = constructor(theta / 4 if late_bind else small, *phases, **options)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, source.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    result = compile_distributed(source, cfg, seed=0)
    for circuit in (
        result.basis_circuit,
        result.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(circuit.count_ops()) <= set(basis)
        assert circuit.count_ops()[axis] == 1
        for value in (
            (5 * ulp(0.0), 11 * ulp(0.0), -1e-16, 0.125) if late_bind else (small,)
        ):
            applied = value / 4 if late_bind else value
            expected = Operator(constructor(applied, *phases, **options)).data
            bound = circuit.assign_parameters({theta: value}) if late_bind else circuit
            np.testing.assert_array_equal(Operator.from_circuit(bound).data, expected)


def _assert_tiny_rz_conjugated_matrix(
    actual: "np.ndarray", expected: "np.ndarray", *, amplitude_atol: float = 0.0
) -> None:
    from math import ulp

    import numpy as np

    # Matrix kernels multiply rounded quarter-turn coefficients differently.
    # Allow roundoff on the unit diagonal at the scale of its entries.
    diagonal = np.eye(expected.shape[0], dtype=bool)
    np.testing.assert_allclose(
        actual[diagonal], expected[diagonal], rtol=0, atol=2 * ulp(1.0)
    )
    np.testing.assert_allclose(
        actual[~diagonal], expected[~diagonal], rtol=0, atol=amplitude_atol
    )


@pytest.mark.parametrize(
    ("kind", "basis"),
    [
        ("rxx", ("rx", "cx")),
        ("rxx", ("u", "cx")),
        ("ryy", ("p", "rx", "cx")),
        ("ryy", ("p", "ry", "cx")),
        ("ryy", ("ry", "rz", "cx")),
        ("ryy", ("u", "cx")),
        ("rzx", ("rx", "cz")),
        ("rzx", ("u", "cz")),
        ("rzx", ("p", "ry", "cx")),
        ("rzx", ("s", "sdg", "ry", "cx")),
        ("rzx", ("u", "cx")),
        ("rzx", ("u3", "cx")),
        ("rzz", ("p", "cx")),
        ("rzz", ("u", "cx")),
        ("rzz", ("u3", "cx")),
    ],
)
@pytest.mark.parametrize("late_bind", [False, True])
def test_public_compilers_keep_pauli_pair_rotation_angles(
    kind: str, basis: tuple[str, ...], late_bind: bool
) -> None:
    from math import cos, sin, ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    small = -3 * ulp(0.0)
    theta = Parameter("theta")
    source = QuantumCircuit(2)
    getattr(source, kind)(theta if late_bind else small, 0, 1)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    paulis = {
        "rxx": np.kron(x, x),
        "ryy": np.kron(y, y),
        "rzx": np.kron(x, z),
        "rzz": np.kron(z, z),
    }
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*basis, "global_phase"}
        for value in (small, -small, 0.125) if late_bind else (small,):
            half = value / 2
            expected = cos(half) * np.eye(4) - 1j * sin(half) * paulis[kind]
            circuit = output.assign_parameters({theta: value}) if late_bind else output
            actual = Operator.from_circuit(circuit).data
            if abs(value) <= abs(small):
                if kind == "ryy" and basis == ("ry", "rz", "cx"):
                    _assert_tiny_rz_conjugated_matrix(actual, expected)
                else:
                    np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("even_parity", [False, True])
@pytest.mark.parametrize("late_bind", [False, True])
def test_pauli_pair_preserves_tiny_angles_in_native_crx_basis(
    even_parity: bool, late_bind: bool
) -> None:
    from math import cos, sin, ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import XXMinusYYGate, XXPlusYYGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    constructor = XXMinusYYGate if even_parity else XXPlusYYGate
    theta = Parameter("theta")
    quantum = ulp(0.0)
    small = 6 * quantum
    source = QuantumCircuit(3)
    source.append(constructor(theta / 4 if late_bind else small, 0), [0, 2])
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        basis_gates=("x", "u", "cx", "crx"),
        optimization_level=3,
    )

    distributed = compile_distributed(source, config, seed=0)
    for circuit in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
    ):
        assert set(circuit.count_ops()) <= set(config.basis_gates)
        assert circuit.count_ops()["crx"] == 1
        for value in (11 * quantum, -11 * quantum, 0.125) if late_bind else (small,):
            half = (value / 4 if late_bind else value) / 2
            expected = np.eye(8, dtype=complex)
            for middle in (0, 2):
                first, second = (
                    (middle, middle + 5)
                    if even_parity
                    else (
                        middle + 1,
                        middle + 4,
                    )
                )
                expected[first, first] = expected[second, second] = cos(half)
                expected[first, second] = expected[second, first] = -1j * sin(half)
            bound = circuit.assign_parameters({theta: value}) if late_bind else circuit
            np.testing.assert_array_equal(Operator.from_circuit(bound).data, expected)


@pytest.mark.parametrize("even_parity", [False, True])
@pytest.mark.parametrize("phase_gate", ["p", "u", "u3"])
@pytest.mark.parametrize("parameter_position", [None, 0, 1])
def test_public_compilers_preserve_pauli_pair_azimuth_in_native_crx_basis(
    even_parity: bool, phase_gate: str, parameter_position: int | None
) -> None:
    from cmath import exp
    from math import cos, sin, ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import XXMinusYYGate, XXPlusYYGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    constructor = XXMinusYYGate if even_parity else XXPlusYYGate
    angle = Parameter("angle")
    authored = [0.3, 0.4]
    arguments: list[float | Parameter] = list(authored)
    if parameter_position is not None:
        arguments[parameter_position] = angle
    source = QuantumCircuit(3)
    source.append(constructor(*arguments), [0, 2])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        basis_gates=(phase_gate, "x", "cx", "crx"),
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    assert distributed.basis_circuit.count_ops()["crx"] == 1
    off_diagonal = ~np.eye(8, dtype=bool)
    small = 7 * ulp(0.0)
    values = (
        (small, -1e-16, 0.125, -1e16, 1e308)
        if parameter_position is not None
        else (0.0,)
    )
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= set(cfg.basis_gates)
        assert set(output.parameters) == (
            {angle} if parameter_position is not None else set()
        )
        for value in values:
            angles = list(authored)
            bound = output
            if parameter_position is not None:
                angles[parameter_position] = value
                bound = output.assign_parameters({angle: value})
            theta, beta = angles
            c, s = cos(theta / 2), -1j * sin(theta / 2)
            expected = np.eye(8, dtype=complex)
            for offset in (0, 2):
                row, col = (
                    (offset, offset + 5) if even_parity else (offset + 1, offset + 4)
                )
                expected[row, row] = expected[col, col] = c
                expected[row, col] = s * exp(-1j * beta)
                expected[col, row] = s * exp(1j * beta)
            actual = Operator.from_circuit(bound).data
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
            if parameter_position == 0 and abs(value) <= 1e-16:
                np.testing.assert_allclose(
                    actual[off_diagonal],
                    expected[off_diagonal],
                    rtol=0,
                    atol=0 if value == small else 1e-30,
                )


def test_symbolic_phase_with_many_controls_keeps_its_parameter() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    from quport._qiskit_compat import _legacy_mcx_synthesis
    from quport.pipeline import _normalize_basis_input

    controls = 64
    source = QuantumCircuit(controls + 1)
    source.mcp(Parameter("angle"), list(range(controls)), controls)

    with _legacy_mcx_synthesis():
        normalized = _normalize_basis_input(source, basis_gates=("u", "cx"))

    assert normalized.parameters == source.parameters
    assert normalized.num_qubits == source.num_qubits
    assert source.data[0].operation.name not in normalized.count_ops()


@pytest.mark.parametrize(
    ("width", "state", "basis"),
    [
        (3, 3, ("p", "cx")),
        (3, 3, ("u", "cx")),
        (4, 15, ("rz", "sx", "x", "cx")),
        (5, 0, ("rz", "sx", "x", "cx")),
        (6, 63, ("u", "cx")),
    ],
)
def test_wide_bound_deferred_phase_keeps_representable_parity_angles(
    width: int, state: int, basis: tuple[str, ...]
) -> None:
    from cmath import exp
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport._phase import _DeferredControlledPhaseGate
    from quport.compiler import compile_distributed

    angle = 4 * ulp(0.0) if width == 3 else (-1e-16 if width == 4 else 1e-16)
    source = QuantumCircuit(width)
    source.append(
        _DeferredControlledPhaseGate(angle, (1,), width, state), source.qubits
    )
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=width,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    compiled = compile_distributed(source, cfg, seed=0)
    expected = np.eye(1 << width, dtype=complex)
    expected[state, state] = exp(1j * angle)
    for output in (compiled.basis_circuit, compiled.physical_circuit):
        assert set(output.count_ops()) <= {*basis, "global_phase"}
        actual = Operator.from_circuit(output).data
        if width == 3:
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, atol=64 * ulp(angle), rtol=0)


@pytest.mark.parametrize(
    ("name", "basis", "units"),
    [
        ("p", ("rz", "sx", "x", "cx"), 16),
        ("p", ("u", "rz", "cx"), 1),
        ("rz", ("p", "cx"), 16),
        ("rz", ("u", "cx"), 3),
        ("cp", ("u", "cx"), 16),
        ("cp", ("rz", "sx", "x", "cx"), 16),
        ("crz", ("p", "cx"), 16),
        ("crz", ("u", "rz", "cx"), 2),
        ("crz", ("rz", "sx", "x", "cx"), 16),
        ("crx", ("u", "cx"), 7),
        ("crx", ("u3", "cx"), 16),
        ("crx", ("ry", "rz", "cx"), 16),
        ("crx", ("p", "ry", "cx"), 16),
        ("crx", ("rx", "cz"), 16),
        ("crx", ("u", "cz", "cx"), 16),
        ("cry", ("u", "cx"), 16),
        ("cry", ("ry", "rz", "cx"), 16),
        ("cry", ("ry", "cz"), 16),
    ],
)
@pytest.mark.parametrize("state", [0, 1])
def test_bound_native_rotations_keep_representable_subnormal_angles(
    name: str, basis: tuple[str, ...], units: int, state: int
) -> None:
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = (-units if state == 0 else units) * ulp(0.0)
    constructor = type(get_standard_gate_name_mapping()[name])
    options = {"ctrl_state": state} if name not in {"p", "rz"} else {}
    operation = constructor(angle, **options)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, source.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=0,
    )
    reference = Operator(source).data
    distributed = compile_distributed(source, cfg, seed=0)
    for circuit in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        actual = Operator.from_circuit(circuit).data
        if name == "crx" and basis == ("ry", "rz", "cx"):
            _assert_tiny_rz_conjugated_matrix(actual, reference)
        else:
            np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("basis", [("p", "cx"), ("u", "cx"), ("u3", "cx")])
@pytest.mark.parametrize(
    ("kind", "mode"),
    [
        ("rz", "plain"),
        ("rz", "inverse"),
        ("rzz", "inverse"),
        ("rz", "annotation"),
        ("rzz", "annotation"),
    ],
)
def test_public_compilers_keep_late_bound_rz_in_phase_basis(
    basis: tuple[str, ...], kind: str, mode: str
) -> None:
    from math import cos, sin, ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, InverseModifier, Parameter
    from qiskit.circuit.library import RZGate, RZZGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    gate = RZGate(theta) if kind == "rz" else RZZGate(theta)
    source = QuantumCircuit(gate.num_qubits)
    if mode == "annotation":
        source.append(AnnotatedOperation(gate, InverseModifier()), source.qubits)
    else:
        source.append(gate, source.qubits)
        if mode == "inverse":
            source = source.inverse()
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*basis, "global_phase"}
        assert set(output.parameters) == {theta}
        tiny = ulp(0.0)
        for value in (-7 * tiny, -6 * tiny, 3 * tiny, -1e-16, 0.125, 1e16):
            half = (value if mode == "plain" else -value) / 2
            plus = complex(cos(half), sin(half))
            minus = plus.conjugate()
            expected = np.diag(
                [minus, plus] if kind == "rz" else [minus, plus, plus, minus]
            )
            bound = output.assign_parameters({theta: value})
            actual = Operator.from_circuit(bound).data
            if abs(value) < 1e-15:
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("basis", [("p", "cx"), ("u", "cx"), ("u3", "cx")])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("label", "structure"),
    [("Z", "chain"), ("ZIZ", "chain"), ("ZIZZ", "chain"), ("ZIZZ", "fountain")],
)
def test_public_compilers_preserve_late_bound_z_evolution(
    basis: tuple[str, ...], sign: int, nested: bool, label: str, structure: str
) -> None:
    from cmath import exp
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import LieTrotter

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    time = Parameter("time")
    evolution = PauliEvolutionGate(
        SparsePauliOp.from_list([(label, sign)]),
        time=time,
        synthesis=LieTrotter(cx_structure=structure),
    )
    width = len(label)
    source = QuantumCircuit(width)
    if nested:
        # Exercise a built-in definition materialized before compilation.
        assert evolution.definition is not None
        authored = QuantumCircuit(width, name="authored")
        authored.append(evolution, authored.qubits)
        source.append(authored.to_gate(), source.qubits)
    else:
        source.append(evolution, source.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=width,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        basis_gates=basis,
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    mask = sum(1 << wire for wire, axis in enumerate(reversed(label)) if axis == "Z")
    assert distributed.basis_circuit.count_ops().get("cx", 0) == 2 * (
        mask.bit_count() - 1
    )
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*basis, "global_phase"}
        assert set(output.parameters) == {time}
        tiny = ulp(0.0)
        for value in (-3 * tiny, 7 * tiny, -1e-16, 0.125, -1e16, 1e308):
            phase = exp(1j * sign * value)
            expected = np.diag(
                [
                    phase if (index & mask).bit_count() % 2 else phase.conjugate()
                    for index in range(1 << width)
                ]
            )
            bound = output.assign_parameters({time: value})
            actual = Operator.from_circuit(bound).data
            if abs(value) <= 1e-16:
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("kind", ["rz", "rzz"])
@pytest.mark.parametrize("divisor", [2, -2])
@pytest.mark.parametrize("basis", [("p", "cx"), ("u", "cx"), ("u3", "cx")])
def test_public_compilers_keep_both_halvings_of_late_bound_rz(
    kind: str, divisor: int, basis: tuple[str, ...]
) -> None:
    from math import cos, nextafter, sin, ulp
    from sys import float_info

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    source = QuantumCircuit(1 if kind == "rz" else 2)
    getattr(source, kind)(theta / divisor, *source.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)

    tiny = ulp(0.0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*basis, "global_phase"}
        assert set(output.parameters) == {theta}
        for value in (
            -11 * tiny,
            -6 * tiny,
            3 * tiny,
            5 * tiny,
            6 * tiny,
            nextafter(float_info.min, 0.0),
            nextafter(2 * float_info.min, 0.0),
            0.125,
            1e16,
        ):
            half = (value / divisor) / 2
            plus = complex(cos(half), sin(half))
            minus = plus.conjugate()
            expected = np.diag(
                [minus, plus] if kind == "rz" else [minus, plus, plus, minus]
            )
            actual = Operator.from_circuit(
                output.assign_parameters({theta: value})
            ).data
            if abs(value) <= 2 * float_info.min:
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    ("kind", "phase_gate"),
    [
        ("u", "rz"),
        ("u2", "rz"),
        ("u3", "rz"),
        ("h", "rz"),
        ("sx", "rz"),
        ("sxdg", "rz"),
        ("h", "p"),
        ("sx", "p"),
        ("sxdg", "p"),
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_public_compilers_lower_native_gates_to_zyz_basis(
    kind: str, phase_gate: str, nested: bool
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import HGate, SXdgGate, SXGate, U2Gate, U3Gate, UGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    gate = {
        "u": UGate(0.3, 0.2, -0.7),
        "u2": U2Gate(0.2, -0.7),
        "u3": U3Gate(0.3, 0.2, -0.7),
        "h": HGate(),
        "sx": SXGate(),
        "sxdg": SXdgGate(),
    }[kind]
    source = QuantumCircuit(1)
    if nested:
        authored = QuantumCircuit(1, name="authored")
        authored.append(gate, [0])
        source.append(authored.to_gate(), [0])
    else:
        source.append(gate, [0])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        basis_gates=("ry", phase_gate, "cx"),
        optimization_level=3,
    )

    expected = Operator(gate).data
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*cfg.basis_gates, "global_phase"}
        np.testing.assert_allclose(
            Operator.from_circuit(output).data, expected, rtol=0, atol=1e-15
        )


@pytest.mark.parametrize("axis", ["rx", "ry"])
@pytest.mark.parametrize("parameter_position", [0, 1])
@pytest.mark.parametrize("nested", [False, True])
def test_public_compilers_keep_late_bound_r_in_phase_basis(
    axis: str, parameter_position: int, nested: bool
) -> None:
    from cmath import exp
    from math import cos, sin, ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import RGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = Parameter("angle")
    authored_angles = [0.3, 0.125]
    arguments: list[float | Parameter] = list(authored_angles)
    arguments[parameter_position] = angle
    gate = RGate(*arguments)
    source = QuantumCircuit(1)
    if nested:
        authored = QuantumCircuit(1, name="authored")
        authored.append(gate, [0])
        source.append(authored.to_gate(), [0])
    else:
        source.append(gate, [0])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        basis_gates=("p", axis, "cx"),
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*cfg.basis_gates, "global_phase"}
        assert set(output.parameters) == {angle}
        if parameter_position == 1:
            assert [
                item.operation.params[0]
                for item in output.data
                if item.operation.is_parameterized()
            ] == [-angle, angle]
        subnormal = -3 * ulp(0.0)
        for value in (-1e16, 1e16, 0.2, 1e-16, subnormal):
            bound_angles = list(authored_angles)
            bound_angles[parameter_position] = value
            theta, phi = bound_angles
            c, s = cos(theta / 2), -1j * sin(theta / 2)
            expected = np.array([[c, s * exp(-1j * phi)], [s * exp(1j * phi), c]])
            bound = output.assign_parameters({angle: value})
            actual = Operator.from_circuit(bound).data
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
            if parameter_position == 0 and abs(value) <= 1e-16:
                np.testing.assert_allclose(
                    actual[[0, 1], [1, 0]],
                    expected[[0, 1], [1, 0]],
                    rtol=0,
                    atol=0 if value == subnormal else 1e-30,
                )


@pytest.mark.parametrize(
    ("kind", "parameter_position"),
    [
        ("u", None),
        ("u", 0),
        ("u", 2),
        ("u2", None),
        ("u2", 1),
        ("u3", None),
        ("u3", 0),
        ("u3", 1),
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_public_compilers_lower_euler_to_phase_and_ry(
    kind: str, parameter_position: int | None, nested: bool
) -> None:
    from cmath import exp
    from math import cos, pi, sin, ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import U2Gate, U3Gate, UGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = Parameter("angle")
    constructor = {"u": UGate, "u2": U2Gate, "u3": U3Gate}[kind]
    authored_angles = [pi / 2 if kind == "u2" else 0.3, 0.125, -0.25]
    arguments: list[float | Parameter] = list(authored_angles)
    if parameter_position is not None:
        arguments[parameter_position] = angle
    gate = constructor(*(arguments[1:] if kind == "u2" else arguments))
    source = QuantumCircuit(1)
    if nested:
        authored = QuantumCircuit(1, name="authored")
        authored.append(gate, [0])
        source.append(authored.to_gate(), [0])
    else:
        source.append(gate, [0])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        basis_gates=("p", "ry", "cx"),
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)

    subnormal = -3 * ulp(0.0)
    values = (
        (-1e16, 1e16, 0.25, 1e-16, subnormal)
        if parameter_position is not None
        else (0.0,)
    )
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {*cfg.basis_gates, "global_phase"}
        assert set(output.parameters) == (
            {angle} if parameter_position is not None else set()
        )
        for value in values:
            numeric_angles = list(authored_angles)
            bound = output
            if parameter_position is not None:
                numeric_angles[parameter_position] = value
                bound = output.assign_parameters({angle: value})
            theta, phi, lam = numeric_angles
            c, s = cos(theta / 2), sin(theta / 2)
            left, right = exp(1j * phi), exp(1j * lam)
            expected = np.array([[c, -s * right], [s * left, c * left * right]])
            actual = Operator.from_circuit(bound).data
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
            if parameter_position == 0 and abs(value) <= 1e-16:
                np.testing.assert_allclose(
                    actual[[0, 1], [1, 0]],
                    expected[[0, 1], [1, 0]],
                    rtol=0,
                    atol=0 if value == subnormal else 1e-30,
                )


@pytest.mark.parametrize(
    ("name", "single_qubit_gate"),
    [("cp", "p"), ("cu1", "p"), ("crx", "u"), ("cry", "ry"), ("crz", "rz")],
)
@pytest.mark.parametrize("late_bind", [False, True])
def test_public_compilers_keep_open_rotation_in_native_controlled_basis(
    name: str, single_qubit_gate: str, late_bind: bool
) -> None:
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    constructor = type(get_standard_gate_name_mapping()[name])
    theta = Parameter("theta")
    quantum = ulp(0.0)
    small = -6 * quantum
    source = QuantumCircuit(2)
    source.append(constructor(theta / 4 if late_bind else small, ctrl_state=0), [0, 1])
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=(name, "x", single_qubit_gate),
        optimization_level=3,
    )

    distributed = compile_distributed(source, config, seed=0)
    for circuit in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
    ):
        assert set(circuit.count_ops()) <= set(config.basis_gates)
        assert circuit.count_ops()[name] == 1
        for value in (-11 * quantum, 11 * quantum, 0.125) if late_bind else (small,):
            applied = value / 4 if late_bind else value
            expected = Operator(constructor(applied, ctrl_state=0)).data
            bound = circuit.assign_parameters({theta: value}) if late_bind else circuit
            np.testing.assert_array_equal(Operator.from_circuit(bound).data, expected)


@pytest.mark.parametrize("axis", ["rx", "ry", "rz", "p", "u1"])
@pytest.mark.parametrize("state", [0, 1])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("square", [False, True])
def test_public_compilers_keep_native_annotated_controlled_rotations(
    axis: str, state: int, inverse: bool, square: bool
) -> None:
    from cmath import exp
    from math import cos, sin, ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
        PowerModifier,
    )
    from qiskit.circuit.library import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    rotation = type(get_standard_gate_name_mapping()[axis])(
        theta / 4 if inverse else theta
    )
    modifiers: list[ControlModifier | InverseModifier | PowerModifier] = [
        ControlModifier(1, state)
    ]
    if square:
        modifiers.append(PowerModifier(-2 if inverse else 2))
    elif inverse:
        modifiers.append(InverseModifier())
    operation = AnnotatedOperation(rotation, modifiers)
    source = QuantumCircuit(2)
    source.append(operation, source.qubits)
    native_name = f"c{axis}"
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "x", native_name),
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    active = np.ix_([state, 2 | state], [state, 2 | state])
    tiny = ulp(0.0)

    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= set(cfg.basis_gates)
        assert output.count_ops()[native_name] == (2 if square else 1)
        assert set(output.parameters) == {theta}
        for value in (3 * tiny, -6 * tiny, 11 * tiny, 1e-16, -1e16, 0.125, 1e308):
            angle = -(value / 4) if inverse else value
            c, s = cos(angle / 2), sin(angle / 2)
            expected = np.eye(4, dtype=complex)
            expected[active] = {
                "rx": [[c, -1j * s], [-1j * s, c]],
                "ry": [[c, -s], [s, c]],
                "rz": [[complex(c, -s), 0], [0, complex(c, s)]],
                "p": [[1, 0], [0, exp(1j * angle)]],
                "u1": [[1, 0], [0, exp(1j * angle)]],
            }[axis]
            if square:
                expected = expected @ expected
            bound = output.assign_parameters({theta: value})
            actual = Operator.from_circuit(bound).data
            if abs(value) <= 1e-16:
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("axis", ["rx", "ry"])
@pytest.mark.parametrize("state", [0, 1])
def test_public_compilers_lower_bound_controlled_rotations_to_cz(
    axis: str, state: int
) -> None:
    from math import cos, sin, ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import CRXGate, CRYGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    constructor = CRXGate if axis == "rx" else CRYGate
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=(axis, "cz"),
        optimization_level=3,
    )
    active = np.ix_([state, 2 | state], [state, 2 | state])
    quantum = ulp(0.0)
    tiny = 16 * quantum

    for angle in (-tiny, -7 * quantum, 3 * quantum, tiny, 0.3, -1e16, 1e308):
        source = QuantumCircuit(2)
        source.append(constructor(angle, ctrl_state=state), source.qubits)
        c, s = cos(angle / 2), sin(angle / 2)
        expected = np.eye(4, dtype=complex)
        expected[active] = (
            [[c, -1j * s], [-1j * s, c]] if axis == "rx" else [[c, -s], [s, c]]
        )
        distributed = compile_distributed(source, cfg, seed=0)
        for output in (
            distributed.basis_circuit,
            distributed.local_routed[0],
            map_and_transpile(source, cfg, seed=0).mapped_circuit,
            transpile_baseline(source, cfg, seed=0).mapped_circuit,
        ):
            assert set(output.count_ops()) <= set(cfg.basis_gates)
            actual = Operator.from_circuit(output).data
            if abs(angle) <= tiny:
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("axis", ["rx", "ry", "rz", "p", "u1"])
def test_public_compilers_keep_native_symbolic_inverse_square(axis: str) -> None:
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, Parameter, PowerModifier
    from qiskit.circuit.library import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    constructor = type(get_standard_gate_name_mapping()[axis])
    source = QuantumCircuit(1)
    source.append(AnnotatedOperation(constructor(theta), PowerModifier(-2)), [0])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        basis_gates=(axis, "cx"),
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    tiny = ulp(0.0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert output.count_ops() == {axis: 2}
        assert set(output.parameters) == {theta}
        for value in (-3 * tiny, 7 * tiny, 1e-16, 0.125, -1e16, 1e308):
            inverse = Operator(constructor(value)).data.conj().T
            expected = inverse @ inverse
            actual = Operator.from_circuit(
                output.assign_parameters({theta: value})
            ).data
            if abs(value) <= 1e-16:
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    ("name", "basis"),
    [
        ("p", ("rz",)),
        ("u1", ("rz", "sx", "x", "cx")),
        ("rz", ("p",)),
        ("rz", ("u", "cx")),
        ("cp", ("u", "cx")),
        ("cp", ("rz", "sx", "x", "cx")),
        ("cu1", ("rz", "cx")),
        ("crz", ("p", "cx")),
        ("crz", ("rz", "cx")),
        ("rzz", ("u", "cx")),
        ("crx", ("ry", "rz", "cx")),
        ("cry", ("u", "cx")),
    ],
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_bound_native_tiny_normal_angles_keep_their_matrices(
    name: str, basis: tuple[str, ...], sign: int
) -> None:
    from math import ulp
    from sys import float_info

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    constructor = type(get_standard_gate_name_mapping()[name])
    for magnitude in (float_info.min, 1e-16):
        operation = constructor(sign * magnitude)
        source = QuantumCircuit(operation.num_qubits)
        source.append(operation, source.qubits)
        cfg = MultiQPUConfig(
            n_qpus=1,
            compute_qubits_per_qpu=source.num_qubits,
            comm_qubits_per_qpu=0,
            basis_gates=basis,
            optimization_level=3,
        )
        reference = Operator(source).data
        distributed = compile_distributed(source, cfg, seed=0)
        for output in (
            distributed.basis_circuit,
            distributed.local_routed[0],
            map_and_transpile(source, cfg, seed=0).mapped_circuit,
            transpile_baseline(source, cfg, seed=0).mapped_circuit,
        ):
            assert set(output.count_ops()) <= {*basis, "global_phase"}
            actual = Operator.from_circuit(output).data
            amplitude_atol = 8 * ulp(magnitude)
            if name == "crx" and basis == ("ry", "rz", "cx"):
                _assert_tiny_rz_conjugated_matrix(
                    actual, reference, amplitude_atol=amplitude_atol
                )
            else:
                np.testing.assert_allclose(
                    actual, reference, rtol=0, atol=amplitude_atol
                )


@pytest.mark.parametrize("subnormal", [False, True])
def test_optimized_routing_preserves_tiny_angles_between_nonadjacent_wires(
    subnormal: bool,
) -> None:
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(3)
    source.x(1)
    source.x(1)
    source.cp(-16 * ulp(0.0) if subnormal else -1e-16, 0, 2)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        optimization_level=3,
    )

    routed = transpile_baseline(source, cfg, seed=0).mapped_circuit

    assert not routed.parameters
    assert not any(item.operation.name == "x" for item in routed.data)
    assert routed.count_ops()["cx"] > 2
    np.testing.assert_array_equal(
        Operator.from_circuit(routed).data, Operator(source).data
    )


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("subnormal", [False, True])
def test_optimized_routing_preserves_a_tiny_angle_in_control_flow(
    loop: bool, subnormal: bool
) -> None:
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.pipeline import transpile_baseline

    angle = -16 * ulp(0.0) if subnormal else -1e-16
    source = QuantumCircuit(1, 1)
    if loop:
        with source.for_loop(range(2), Parameter("_quport_subnormal_0")):
            source.p(angle, 0)
    else:
        with source.if_test((source.clbits[0], True)):
            source.p(angle, 0)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        optimization_level=3,
    )

    routed = transpile_baseline(source, cfg, seed=0).mapped_circuit

    assert set(routed.parameters) <= set(source.parameters)
    (body,) = routed.data[0].operation.blocks
    np.testing.assert_array_equal(Operator(body).data.imag.diagonal(), [0.0, angle])


@pytest.mark.parametrize(
    ("name", "angles", "parameter_position", "basis"),
    [
        ("rxx", (1e16,), 0, ("u", "cx")),
        ("ryy", (1e16,), 0, ("u", "cx")),
        ("rzz", (1e16,), 0, ("u3", "cx")),
        ("rzx", (1e16,), 0, ("u3", "cx")),
        ("xx_plus_yy", (1e16, 0.3), 0, ("rz", "sx", "x", "cx")),
        ("xx_minus_yy", (1e16, 0.3), 0, ("rz", "sx", "x", "cx")),
        ("xx_plus_yy", (0.3, 1e16), 1, ("u", "cx")),
        ("xx_minus_yy", (0.3, 1e16), 1, ("u", "cx")),
    ],
)
@pytest.mark.parametrize("inverse", [False, True])
def test_basis_translation_preserves_late_bound_pair_rotation_angles(
    name: str,
    angles: tuple[float, ...],
    parameter_position: int,
    basis: tuple[str, ...],
    inverse: bool,
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, InverseModifier, Parameter
    from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    constructor = type(get_standard_gate_name_mapping()[name])
    angle = Parameter("angle")
    symbolic_angles = list(angles)
    symbolic_angles[parameter_position] = angle
    operation = constructor(*symbolic_angles)
    reference = constructor(*angles)
    if inverse:
        operation = AnnotatedOperation(operation, InverseModifier())
        reference = AnnotatedOperation(reference, InverseModifier())
    source = QuantumCircuit(2)
    source.append(operation, source.qubits)

    translated = _translate_to_basis(source, basis, seed=0)
    bound = translated.assign_parameters({angle: angles[parameter_position]})

    np.testing.assert_allclose(
        Operator(bound).data, Operator(reference).data, rtol=0, atol=1e-13
    )


def test_late_bound_pair_rotation_annotation_uses_its_native_matrix() -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, InverseModifier, Parameter
    from qiskit.circuit.library import RZZGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    base = RZZGate(angle)
    replacement = QuantumCircuit(2)
    replacement.rx(angle, 0)
    base.definition = replacement
    source = QuantumCircuit(2)
    source.append(AnnotatedOperation(base, InverseModifier()), source.qubits)

    translated = _translate_to_basis(source, ("u", "cx"), seed=0)
    bound = translated.assign_parameters({angle: 1e16})

    expected = Operator(RZZGate(-1e16)).data
    np.testing.assert_allclose(Operator(bound).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("coupling", ["plus", "minus"])
@pytest.mark.parametrize("controls", [1, 2])
def test_late_bound_controlled_pair_preserves_its_active_state(
    coupling: str, controls: int
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import XXMinusYYGate, XXPlusYYGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    constructor = XXPlusYYGate if coupling == "plus" else XXMinusYYGate
    modifiers = [ControlModifier(controls, controls - 1), InverseModifier()]
    operation = AnnotatedOperation(constructor(angle, 0.3), modifiers)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, source.qubits)

    translated = _translate_to_basis(source, ("rz", "sx", "x", "cx"), seed=0)
    bound = translated.assign_parameters({angle: 1e16})

    expected = Operator(AnnotatedOperation(constructor(1e16, 0.3), modifiers)).data
    np.testing.assert_allclose(Operator(bound).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("name", "basis"),
    [
        ("u", ("u", "cx")),
        ("u2", ("u", "u2", "cx")),
        ("u3", ("u3", "cx")),
        ("cu", ("u", "cu", "cx")),
        ("cu3", ("u", "cu3", "cx")),
    ],
)
def test_public_compilers_preserve_late_bound_native_euler_phases(
    name: str, basis: tuple[str, ...]
) -> None:
    from cmath import exp
    from math import cos, pi, sin

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = Parameter("angle")
    large_angle = 1e16
    theta, phi, lam = pi / 2 if name == "u2" else 0.3, large_angle, 0.5
    if name == "u2":
        arguments = [angle, lam]
    elif name == "cu":
        phi = 0.25
        arguments = [theta, phi, lam, angle]
    else:
        arguments = [theta, angle, lam]
    constructor = type(get_standard_gate_name_mapping()[name])
    operation = constructor(*arguments)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, source.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
    )

    c, s = cos(theta / 2), sin(theta / 2)
    first, second = exp(1j * phi), exp(1j * lam)
    euler = np.array([[c, -second * s], [first * s, first * second * c]])
    if name in {"cu", "cu3"}:
        expected = np.eye(4, dtype=complex)
        expected[1::2, 1::2] = exp(1j * large_angle) * euler if name == "cu" else euler
    else:
        expected = euler
    compiled = compile_distributed(source, cfg, seed=0)
    for output in (
        compiled.basis_circuit,
        compiled.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        bound = output.assign_parameters({angle: large_angle})
        np.testing.assert_allclose(
            Operator.from_circuit(bound).data, expected, rtol=0, atol=1e-13
        )


@pytest.mark.parametrize("basis", [("rz", "sx", "x", "cx"), ("u", "cx")])
@pytest.mark.parametrize("name", ["r", "u", "p"])
def test_late_bound_annotated_rotation_keeps_its_phase_after_measurement(
    basis: tuple[str, ...], name: str
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import PhaseGate, RGate, UGate
    from qiskit.quantum_info import Operator

    angle = Parameter("angle")
    if name == "r":
        base, bound = RGate(0.3, angle), RGate(0.3, 1e16)
        modifiers = [ControlModifier(1, 0)]
    elif name == "u":
        base, bound = UGate(0.3, angle, 0.0), UGate(0.3, 1e16, 0.0)
        modifiers = [ControlModifier(1, 0), InverseModifier()]
    else:
        base, bound = PhaseGate(angle), PhaseGate(1e16)
        modifiers = [InverseModifier()]
    operation = AnnotatedOperation(base, modifiers)
    source = QuantumCircuit(operation.num_qubits, 1)
    source.measure(0, 0)
    with source.if_test((source.clbits[0], 1)):
        source.append(operation, source.qubits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=operation.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
    )

    mapped = map_and_transpile(source, cfg, seed=0).mapped_circuit
    measured, conditional = mapped.assign_parameters({angle: 1e16}).data

    assert measured.operation.name == "measure"
    assert conditional.operation.name == "if_else"
    assert conditional.operation.condition == (measured.clbits[0], 1)
    (branch,) = conditional.operation.blocks
    expected = Operator(AnnotatedOperation(bound, modifiers)).data
    np.testing.assert_allclose(Operator(branch).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("basis", [("rz", "sx", "x", "cx"), ("u3", "cx")])
@pytest.mark.parametrize("modifier", ["open", "inverse", "controlled_inverse"])
@pytest.mark.parametrize("rotation", ["r", "rz"])
@pytest.mark.parametrize("width", [1, 3])
def test_late_bound_annotated_definition_preserves_its_gates_and_phase(
    basis: tuple[str, ...], modifier: str, rotation: str, width: int
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    definition = QuantumCircuit(width, global_phase=0.25)
    definition.h(0)
    if rotation == "r":
        definition.r(0.3, angle, width - 1)
    else:
        definition.rz(angle, width - 1)
    if width > 1:
        definition.cx(width - 1, 0)
    definition.append(GlobalPhaseGate(angle / 8), [])
    definition.s(width - 1)
    modifiers = {
        "open": [ControlModifier(1, 0)],
        "inverse": [InverseModifier()],
        "controlled_inverse": [ControlModifier(1, 1), InverseModifier()],
    }[modifier]
    operation = AnnotatedOperation(definition.to_gate(), modifiers)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, list(reversed(source.qubits)))

    translated = _translate_to_basis(source, basis, seed=0)
    bound = translated.assign_parameters({angle: 1e16})

    original_gate = definition.assign_parameters({angle: 1e16}).to_gate()
    expected = source.copy_empty_like()
    expected.append(
        AnnotatedOperation(original_gate, modifiers), list(reversed(expected.qubits))
    )
    np.testing.assert_allclose(
        Operator(bound).data, Operator(expected).data, rtol=0, atol=1e-13
    )


@pytest.mark.parametrize("basis", [("rz", "sx", "x", "cx"), ("u3", "cx")])
@pytest.mark.parametrize("controls", [0, 1, 2])
def test_late_bound_nested_definition_preserves_operand_order_and_phases(
    basis: tuple[str, ...], controls: int
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    rotation = QuantumCircuit(1, global_phase=0.25)
    rotation.r(0.3, angle, 0)
    rotation.append(GlobalPhaseGate(angle / 8), [])
    definition = QuantumCircuit(2, global_phase=0.125)
    definition.h(0)
    definition.append(rotation.to_gate(), [1])
    definition.cx(1, 0)
    definition.s(1)
    modifiers = [ControlModifier(controls, controls - 1)] if controls else []
    modifiers.append(InverseModifier())
    operation = AnnotatedOperation(definition.to_gate(), modifiers)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, list(reversed(source.qubits)))

    translated = _translate_to_basis(source, basis, seed=0)
    bound = translated.assign_parameters({angle: 1e16})

    expected = source.copy_empty_like()
    expected.append(
        AnnotatedOperation(
            definition.assign_parameters({angle: 1e16}).to_gate(), modifiers
        ),
        list(reversed(expected.qubits)),
    )
    np.testing.assert_allclose(
        Operator(bound).data, Operator(expected).data, rtol=0, atol=1e-13
    )


@pytest.mark.parametrize("ctrl_state", [0, 1])
def test_late_binding_shared_conditional_gate_keeps_explicit_scalar_phases(
    ctrl_state: int,
) -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, IfElseOp, Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    first, second = Parameter("first"), Parameter("second")
    offset = 0.125
    phased = QuantumCircuit(1, name="phased")
    for angle in (first, offset, second):
        phased.append(GlobalPhaseGate(angle), [])
    phased.x(0)
    nested = QuantumCircuit(1, name="nested")
    nested.append(phased.to_gate(), [0])
    controlled = AnnotatedOperation(nested.to_gate(), ControlModifier(1, ctrl_state))
    shared_branch = QuantumCircuit(2, 1)
    shared_branch.append(controlled, [0, 1], copy=False)
    source = QuantumCircuit(2, 1)
    source.append(
        IfElseOp((source.clbits[0], True), shared_branch, shared_branch),
        source.qubits,
        source.clbits,
        copy=False,
    )
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "x", "cx"),
        optimization_level=3,
    )

    expected = np.eye(4, dtype=complex)
    active = [ctrl_state, ctrl_state + 2]
    expected[np.ix_(active, active)] = exp(1j * offset) * np.array([[0, 1], [1, 0]])
    distributed = compile_distributed(source, cfg, seed=0)
    for compiled in (
        distributed.basis_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        first_binding = compiled.assign_parameters({first: 1e16})
        second_binding = compiled.assign_parameters({first: -1e16})
        for partial, value in ((first_binding, -1e16), (second_binding, 1e16)):
            bound = partial.assign_parameters({second: value})
            for branch in bound.data[0].operation.blocks:
                np.testing.assert_allclose(
                    Operator(branch).data, expected, rtol=0, atol=1e-14
                )
        assert set(compiled.parameters) == {first, second}
    assert source.data[0].operation.blocks == (shared_branch, shared_branch)
    original = shared_branch.data[0].operation.base_op.definition.data[0].operation
    assert [item.operation.params[0] for item in original.definition.data[:3]] == [
        first,
        offset,
        second,
    ]


@pytest.mark.parametrize("deferred", [False, True])
def test_public_compilers_use_the_packed_angle_of_a_shared_branch(
    deferred: bool,
) -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import CPhaseGate
    from qiskit.quantum_info import Operator

    from quport._phase import _DeferredControlledPhaseGate
    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    operation = (
        _DeferredControlledPhaseGate(theta, (1,), 2, 2)
        if deferred
        else CPhaseGate(theta, ctrl_state=0)
    )
    source = QuantumCircuit(2, 1)
    with source.if_test((source.clbits[0], True)):
        source.append(operation, [0, 1])
    first = source.assign_parameters({theta: 0.25})
    second = source.assign_parameters({theta: 0.75})
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
    )

    for input_circuit, angle in ((source, 0.5), (first, 0.25), (second, 0.75)):
        distributed = compile_distributed(input_circuit, cfg, seed=0)
        expected = np.eye(4, dtype=complex)
        expected[2, 2] = exp(1j * angle)
        for output in (
            distributed.basis_circuit,
            distributed.local_routed[0],
            map_and_transpile(input_circuit, cfg, seed=0).mapped_circuit,
            transpile_baseline(input_circuit, cfg, seed=0).mapped_circuit,
        ):
            assert set(output.parameters) == set(input_circuit.parameters)
            bound = (
                output.assign_parameters({theta: angle})
                if output.parameters
                else output
            )
            (branch,) = bound.data[0].operation.blocks
            np.testing.assert_allclose(
                Operator(branch).data, expected, rtol=0, atol=1e-14
            )


def test_compiler_reports_inconsistent_packed_angles_for_an_opaque_gate() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    definition = QuantumCircuit(2, name="authored")
    definition.cp(3 * theta, 0, 1)
    source = QuantumCircuit(2, 1)
    with source.if_test((source.clbits[0], True)):
        source.append(definition.to_gate(), [0, 1])
    source.assign_parameters({theta: 0.125})
    leaf = source.data[0].operation.blocks[0].data[0]
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)

    if leaf.params != leaf.operation.params:
        with pytest.raises(ValueError, match="inconsistent stored and exposed"):
            transpile_baseline(source, cfg, seed=0)
    else:
        compiled = transpile_baseline(source, cfg, seed=0).mapped_circuit
        assert set(compiled.parameters) == {theta}


@pytest.mark.parametrize(
    "basis", [("rz", "sx", "x", "cx"), ("u3", "cx"), ("rz", "ry", "cx")]
)
@pytest.mark.parametrize("name", ["r", "phase", "ry"])
def test_late_bound_multi_controlled_rotation_preserves_its_active_state(
    basis: tuple[str, ...], name: str
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import MCPhaseGate, PhaseGate, RGate, RYGate
    from qiskit.quantum_info import Operator

    from quport._qiskit_compat import _legacy_mcx_synthesis
    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    large_angle = 1e16
    if name == "r":
        modifiers = [ControlModifier(1, 0), ControlModifier(2, 1), InverseModifier()]
        operation = AnnotatedOperation(RGate(0.3, angle), modifiers)
        reference = RGate(0.3, large_angle)
    elif name == "phase":
        modifiers = [ControlModifier(2, 1)]
        operation = MCPhaseGate(angle, 2, ctrl_state=1)
        with _legacy_mcx_synthesis():
            assert operation.definition is not None
        reference = PhaseGate(large_angle)
    else:
        modifiers = [ControlModifier(3, 6)]
        operation = AnnotatedOperation(RYGate(angle), modifiers)
        reference = RYGate(large_angle)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, source.qubits)

    translated = _translate_to_basis(source, basis, seed=0)
    bound = translated.assign_parameters({angle: large_angle})

    expected = Operator(AnnotatedOperation(reference, modifiers)).data
    np.testing.assert_allclose(Operator(bound).data, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("name", ["cp", "crx", "cry", "cu", "mcphase"])
@pytest.mark.parametrize("outer_controls", [False, True])
def test_late_bound_rotation_preserves_intrinsic_and_outer_controls(
    name: str, outer_controls: bool
) -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import (
        CPhaseGate,
        CRXGate,
        CRYGate,
        CUGate,
        MCPhaseGate,
        UGate,
        UnitaryGate,
    )
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    large_angle = 1e16
    if name == "cu":
        base = CUGate(0.3, 0.25, 0.5, angle, ctrl_state=0)
        target = exp(1j * large_angle) * UGate(0.3, 0.25, 0.5).to_matrix()
        matrix = np.eye(4, dtype=complex)
        matrix[::2, ::2] = target
    elif name == "mcphase":
        base = MCPhaseGate(angle, 2, ctrl_state=1)
        matrix = np.eye(8, dtype=complex)
        matrix[5, 5] = exp(1j * large_angle)
    else:
        constructor = {"cp": CPhaseGate, "crx": CRXGate, "cry": CRYGate}[name]
        base = constructor(angle, ctrl_state=0)
        matrix = Operator(constructor(large_angle, ctrl_state=0)).data
    modifiers = [ControlModifier(2, 1)] if outer_controls else []
    modifiers.append(InverseModifier())
    operation = AnnotatedOperation(base, modifiers)
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, source.qubits)

    translated = _translate_to_basis(source, ("rz", "sx", "x", "cx"), seed=0)
    bound = translated.assign_parameters({angle: large_angle})

    expected = Operator(AnnotatedOperation(UnitaryGate(matrix), modifiers)).data
    np.testing.assert_allclose(Operator(bound).data, expected, rtol=0, atol=1e-13)


def test_late_bound_composite_with_an_open_native_gate_keeps_its_phase() -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import CUGate, UGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    definition = QuantumCircuit(2, global_phase=0.125)
    definition.h(0)
    definition.append(CUGate(0.3, 0.25, 0.5, angle, ctrl_state=0), [1, 0])
    modifiers = [ControlModifier(1, 0), InverseModifier()]
    source = QuantumCircuit(3)
    source.append(AnnotatedOperation(definition.to_gate(), modifiers), [2, 0, 1])

    translated = _translate_to_basis(source, ("rz", "sx", "x", "cx"), seed=0)
    bound = translated.assign_parameters({angle: 1e16})

    matrix = np.eye(4, dtype=complex)
    matrix[::2, ::2] = exp(1e16j) * UGate(0.3, 0.25, 0.5).to_matrix()
    reference = QuantumCircuit(2, global_phase=0.125)
    reference.h(0)
    reference.unitary(matrix, [1, 0])
    expected = QuantumCircuit(3)
    expected.append(AnnotatedOperation(reference.to_gate(), modifiers), [2, 0, 1])
    np.testing.assert_allclose(
        Operator(bound).data, Operator(expected).data, rtol=0, atol=1e-13
    )


@pytest.mark.parametrize("optimization_level", [2, 3])
def test_late_bound_controlled_rotation_keeps_its_exact_phase_after_routing(
    optimization_level: int,
) -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import CUGate, UGate, UnitaryGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis, transpile_baseline

    gamma = Parameter("gamma")
    modifiers = [ControlModifier(2, 1), InverseModifier()]
    source = QuantumCircuit(4)
    source.h(1)
    source.append(
        AnnotatedOperation(CUGate(0.3, 0.25, 0.5, gamma, ctrl_state=0), modifiers),
        [2, 0, 1, 3],
    )
    source.s(2)
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="ring",
        optimization_level=optimization_level,
    )
    matrix = np.eye(4, dtype=complex)
    matrix[::2, ::2] = exp(1e16j) * UGate(0.3, 0.25, 0.5).to_matrix()
    reference = QuantumCircuit(4)
    reference.h(1)
    reference.append(AnnotatedOperation(UnitaryGate(matrix), modifiers), [2, 0, 1, 3])
    reference.s(2)
    expected = Operator(reference).data

    basis_circuit = _translate_to_basis(source, cfg.basis_gates, seed=0)
    for circuit in (
        source,
        source.assign_parameters({gamma: 1e16}),
        basis_circuit.assign_parameters({gamma: 1e16}),
    ):
        for compile_circuit in (map_and_transpile, transpile_baseline):
            result = compile_circuit(circuit, cfg, seed=0).mapped_circuit
            bound = (
                result.assign_parameters({gamma: 1e16})
                if gamma in result.parameters
                else result
            )
            actual = Operator.from_circuit(bound).data
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_late_bound_ry_basis_synthesizes_many_controls_without_ancillas() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, ControlModifier, Parameter
    from qiskit.circuit.library import RYGate

    from quport.pipeline import _translate_to_basis

    controls = 18
    angle = Parameter("angle")
    operation = AnnotatedOperation(RYGate(angle), ControlModifier(controls, 1))
    source = QuantumCircuit(operation.num_qubits)
    source.append(operation, source.qubits)

    translated = _translate_to_basis(source, ("rz", "ry", "cx"), seed=0)

    counts = translated.count_ops()
    assert translated.num_qubits == source.num_qubits
    assert tuple(translated.parameters) == (angle,)
    assert set(counts) <= {"cx", "global_phase", "ry", "rz"}
    # A parity expansion of this controlled rotation uses 2**controls CX gates.
    assert 0 < counts["cx"] < 50 * controls**2


@pytest.mark.parametrize("ctrl_state", [0, 1, 3])
@pytest.mark.parametrize("cached", [False, True])
def test_basis_translation_keeps_large_multi_controlled_phases(
    ctrl_state: int, cached: bool
) -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import MCPhaseGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    angle = 1e16
    gate = MCPhaseGate(angle, 2, ctrl_state=ctrl_state)
    if cached:
        assert gate.definition is not None
    source = QuantumCircuit(3)
    source.append(gate, source.qubits)
    target = (1 << 2) | ctrl_state
    expected = np.eye(8, dtype=complex)
    expected[target, target] = exp(1j * angle)

    translated = _translate_to_basis(source, ("rz", "sx", "x", "cx"), seed=0)

    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-13)
    assert source.data[0].operation.params == [angle]


def test_large_multi_controlled_phase_keeps_a_replaced_definition() -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import MCPhaseGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    gate = MCPhaseGate(1e16, 2)
    replacement = QuantumCircuit(3)
    replacement.x(2)
    gate.definition = replacement
    source = QuantumCircuit(3)
    source.append(gate, source.qubits)

    translated = _translate_to_basis(source, ("u", "cx"), seed=0)

    np.testing.assert_allclose(
        Operator(translated).data, Operator(replacement).data, rtol=0, atol=1e-13
    )


def test_large_custom_rotation_keeps_its_inverse_phase_after_a_loop_exit() -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, InverseModifier
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    custom = QuantumCircuit(1, name="large_rotation")
    custom.rz(1e16, 0)
    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(range(2)):
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.break_loop()
        circuit.append(AnnotatedOperation(custom.to_gate(), InverseModifier()), [0])

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    body = translated.data[0].operation.blocks[0]
    assert body.global_phase == 0.0
    assert body.data[0].operation.name == "if_else"
    executed = body.copy_empty_like()
    for item in body.data[1:]:
        executed.append(item)
    expected = np.diag([exp(5e15j), exp(-5e15j)])
    np.testing.assert_allclose(Operator(executed).data, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("basis", [("u", "cx"), ("rz", "sx", "x", "cx")])
@pytest.mark.parametrize(("width", "state"), [(1, 0), (3, 2)])
def test_bound_deferred_controlled_phase_compiles_for_its_active_state(
    basis: tuple[str, ...], width: int, state: int
) -> None:
    from cmath import exp
    from math import ldexp, ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport._phase import _DeferredControlledPhaseGate
    from quport.compiler import compile_distributed
    from quport.pipeline import _translate_to_basis, transpile_baseline

    angle = Parameter("angle")
    source = QuantumCircuit(width)
    source.append(
        _DeferredControlledPhaseGate(angle, (1 << 700, 1 << 700), width, state),
        source.qubits,
    )
    with pytest.raises(ValueError, match="bind the deferred controlled phase angle"):
        _translate_to_basis(source, basis, seed=0)
    bound = source.assign_parameters({angle: ulp(0.0)})
    expected = np.eye(1 << width, dtype=complex)
    expected[state, state] = exp(1j * ldexp(1.0, 326))
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=width,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
    )

    distributed = compile_distributed(bound, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(bound, cfg, seed=0).mapped_circuit,
        transpile_baseline(bound, cfg, seed=0).mapped_circuit,
    ):
        np.testing.assert_allclose(
            Operator.from_circuit(output).data, expected, rtol=0, atol=1e-12
        )


def test_unbound_deferred_scalar_phase_reports_that_binding_is_required() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    from quport._phase import _DeferredScalarPhaseGate
    from quport.pipeline import _translate_to_basis

    source = QuantumCircuit(1)
    source.append(_DeferredScalarPhaseGate(Parameter("angle"), (1 << 60,)), [])

    with pytest.raises(ValueError, match="bind the deferred scalar phase angle"):
        _translate_to_basis(source, ("u", "cx"), seed=0)


@pytest.mark.parametrize(("width", "state"), [(0, 0), (1, 0), (2, 3)])
@pytest.mark.parametrize("division", [False, True])
def test_public_compilers_keep_late_bound_deferred_attenuations(
    width: int, state: int, division: bool
) -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport._phase import (
        _DeferredControlledPhaseGate,
        _DeferredPhaseDivision,
        _DeferredPhaseProduct,
        _DeferredScalarPhaseGate,
    )
    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = Parameter("angle")
    source = QuantumCircuit(max(width, 1))
    attenuation = _DeferredPhaseDivision(4.0) if division else None
    multiplier = None if division else _DeferredPhaseProduct(0.25)
    if width:
        source.append(
            _DeferredControlledPhaseGate(
                angle,
                (-1,),
                width,
                state,
                division=attenuation,
                multiplication=multiplier,
            ),
            source.qubits,
        )
    else:
        source.append(
            _DeferredScalarPhaseGate(
                angle, (-1,), division=attenuation, multiplication=multiplier
            ),
            [],
        )
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=3,
    )
    value = 1e-16
    reference = np.eye(1 << source.num_qubits, dtype=complex)
    if width:
        reference[state, state] = exp(-1j * value / 4)
    else:
        reference *= exp(-1j * value / 4)
    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        bound = output.assign_parameters({angle: value})
        np.testing.assert_allclose(
            Operator.from_circuit(bound).data, reference, rtol=0, atol=1e-30
        )


@pytest.mark.parametrize(
    ("width", "state"), [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (2, 3)]
)
@pytest.mark.parametrize("basis", [("p", "cx"), ("u", "rz", "cx"), ("u3", "cx")])
def test_public_compilers_keep_late_bound_doubled_attenuation(
    width: int, state: int, basis: tuple[str, ...]
) -> None:
    from cmath import exp
    from math import ulp
    from sys import float_info

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport._phase import (
        _DeferredControlledPhaseGate,
        _DeferredPhaseDivision,
        _DeferredPhaseProduct,
        _DeferredScalarPhaseGate,
    )
    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = Parameter("angle")
    operations = (_DeferredPhaseDivision(4.0), _DeferredPhaseProduct(-2.0))
    source = QuantumCircuit(max(width, 1))
    if width:
        gate = _DeferredControlledPhaseGate(
            angle, (1,), width, state, operations=operations
        )
    else:
        gate = _DeferredScalarPhaseGate(angle, (1,), operations=operations)
    source.append(gate, source.qubits[:width])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    tiny = ulp(0.0)
    mask = (1 << width) - 1
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.parameters) == {angle}
        assert set(output.count_ops()) <= {*basis, "global_phase"}
        for value in (
            2 * tiny,
            -2 * tiny,
            6 * tiny,
            -6 * tiny,
            1e-16,
            0.125,
            float_info.max,
        ):
            phase = (value / 4) * -2
            expected = np.diag(
                [
                    exp(1j * phase) if index & mask == state else 1
                    for index in range(1 << source.num_qubits)
                ]
            )
            bound = output.assign_parameters({angle: value})
            actual = Operator.from_circuit(bound).data
            if abs(value) <= 1e-16:
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("outer_scale", [False, True])
def test_late_bound_deferred_doubling_accepts_signed_binary_stages(
    outer_scale: bool,
) -> None:
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport._phase import (
        _DeferredPhaseDivision,
        _DeferredPhaseProduct,
        _DeferredScalarPhaseGate,
    )
    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    if outer_scale:
        scale = (-2,)
        operations = (_DeferredPhaseDivision(-4),)
    else:
        scale = (1,)
        operations = (_DeferredPhaseProduct(-0.25), _DeferredPhaseDivision(-0.5))
    source = QuantumCircuit(1)
    source.append(_DeferredScalarPhaseGate(angle, scale, operations=operations), [])

    compiled = _translate_to_basis(source, ("rz", "cx"), seed=0)
    bound = compiled.assign_parameters({angle: 6 * ulp(0.0)})
    expected = np.eye(2, dtype=complex) * complex(1, 4 * ulp(0.0))
    np.testing.assert_array_equal(Operator(bound).data, expected)


@pytest.mark.parametrize(
    ("width", "basis", "doubles"),
    [
        (0, ("u", "cx"), False),
        (2, ("u", "cx"), False),
        (2, ("rz", "cx"), True),
        (3, ("u", "cx"), True),
    ],
)
def test_unbound_deferred_chains_that_need_more_rounding_require_binding(
    width: int, basis: tuple[str, ...], doubles: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    from quport._phase import (
        _DeferredControlledPhaseGate,
        _DeferredPhaseDivision,
        _DeferredPhaseProduct,
        _DeferredScalarPhaseGate,
    )
    from quport.pipeline import _translate_to_basis

    angle = Parameter("angle")
    step = _DeferredPhaseProduct(2.0) if doubles else _DeferredPhaseDivision(2)
    operations = (_DeferredPhaseDivision(4), step)
    source = QuantumCircuit(max(width, 1))
    if width:
        gate = _DeferredControlledPhaseGate(
            angle, (1,), width, 0, operations=operations
        )
    else:
        gate = _DeferredScalarPhaseGate(angle, (1,), operations=operations)
    source.append(gate, source.qubits[:width])

    with pytest.raises(ValueError, match="bind the deferred .* phase angle"):
        _translate_to_basis(source, basis, seed=0)


@pytest.mark.parametrize(
    ("width", "state", "basis"),
    [
        (0, 0, ("rz", "cx")),
        (1, 0, ("p", "cx")),
        (1, 1, ("u", "rz", "cx")),
        (1, 0, ("u3", "cx")),
        (2, 3, ("cp", "cx")),
    ],
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_public_compilers_keep_two_late_bound_halvings(
    width: int, state: int, basis: tuple[str, ...], sign: int
) -> None:
    from cmath import exp
    from math import nextafter, ulp
    from sys import float_info

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport._phase import (
        _DeferredControlledPhaseGate,
        _DeferredPhaseDivision,
        _DeferredPhaseProduct,
        _DeferredScalarPhaseGate,
    )
    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = Parameter("angle")
    operations = (
        (_DeferredPhaseProduct(0.5), _DeferredPhaseDivision(-2.0))
        if sign < 0
        else (_DeferredPhaseDivision(-2), _DeferredPhaseProduct(-0.5))
    )
    if width == 2:
        # Routing visits nonadjacent operands while keeping their native CP.
        source = QuantumCircuit(3)
        wires = [0, 2]
    else:
        source = QuantumCircuit(1)
        wires = list(range(width))
    if width:
        gate = _DeferredControlledPhaseGate(
            angle, (1,), width, state, operations=operations
        )
    else:
        gate = _DeferredScalarPhaseGate(angle, (1,), operations=operations)
    source.append(gate, wires)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        basis_gates=basis,
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    delta = ulp(0.0)
    selected = sum((state >> bit & 1) << wire for bit, wire in enumerate(wires))
    mask = sum(1 << wire for wire in wires)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.parameters) == {angle}
        assert set(output.count_ops()) <= {*basis, "global_phase"}
        if width == 2:
            assert output.count_ops()["cp"] == 1
        for value in (
            2 * delta,
            -5 * delta,
            5 * delta,
            6 * delta,
            nextafter(float_info.min, 0.0),
            -float_info.min,
            nextafter(float_info.min, 1.0),
            nextafter(2 * float_info.min, 0.0),
            0.125,
            float_info.max,
        ):
            phase = sign * ((value / 2) / 2)
            expected = np.diag(
                [
                    exp(1j * phase) if index & mask == selected else 1
                    for index in range(1 << source.num_qubits)
                ]
            )
            bound = output.assign_parameters({angle: value})
            actual = Operator.from_circuit(bound).data
            if abs(value) <= 2 * float_info.min:
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    ("divisors", "width", "state", "basis"),
    [
        ((2, 4), 0, 0, ("u", "cx")),
        ((4, 2), 1, 0, ("p", "cx")),
        ((2, 2), 1, 1, ("rz", "cx")),
        ((2, 2), 2, 3, ("p", "cx")),
        ((2, 2), 2, 1, ("cp", "cx")),
    ],
)
def test_halving_chains_require_binding_if_lowering_needs_another_rounding(
    divisors: tuple[int, int], width: int, state: int, basis: tuple[str, ...]
) -> None:
    from math import ulp

    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    from quport._phase import (
        _DeferredControlledPhaseGate,
        _DeferredPhaseDivision,
        _DeferredScalarPhaseGate,
    )
    from quport.pipeline import _translate_to_basis

    if divisors != (2, 2):
        witness = 5 * ulp(0.0)
        assert (witness / divisors[0]) / divisors[1] != witness / (
            divisors[0] * divisors[1]
        )
    operations = tuple(_DeferredPhaseDivision(divisor) for divisor in divisors)
    angle = Parameter("angle")
    source = QuantumCircuit(max(width, 1))
    if width:
        gate = _DeferredControlledPhaseGate(
            angle, (1,), width, state, operations=operations
        )
    else:
        gate = _DeferredScalarPhaseGate(angle, (1,), operations=operations)
    source.append(gate, source.qubits[:width])

    with pytest.raises(ValueError, match="bind the deferred .* phase angle"):
        _translate_to_basis(source, basis, seed=0)


@pytest.mark.parametrize(
    ("width", "state", "scale", "basis"),
    [
        (1, 0, 2, ("u", "cx")),
        (2, 3, -2, ("u", "cx")),
        (3, 6, 1, ("p", "cx")),
        (3, 4, -1, ("u", "cx")),
    ],
)
def test_public_compilers_keep_late_bound_repeated_deferred_phases(
    width: int, state: int, scale: int, basis: tuple[str, ...]
) -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport._phase import _DeferredControlledPhaseGate
    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    angle = Parameter("angle")
    source = QuantumCircuit(width)
    source.append(
        _DeferredControlledPhaseGate(angle, (scale,), width, state), source.qubits
    )
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=width,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    value = 1e-16 if width < 3 else 0.125
    tolerance = 1e-30 if width < 3 else 1e-13
    expected = np.eye(1 << width, dtype=complex)
    expected[state, state] = exp(1j * scale * value)
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        bound = output.assign_parameters({angle: value})
        np.testing.assert_allclose(
            Operator.from_circuit(bound).data, expected, rtol=0, atol=tolerance
        )


@pytest.mark.parametrize(
    ("scale", "multiplier", "state", "units"),
    [
        (1, None, 0, 2),
        (-1, None, 2, 2),
        (2, None, 0, 1),
        (-2, None, 1, 1),
        (2, None, 3, 1),
        (1, 0.25, 1, 8),
        (-1, 0.25, 2, 8),
    ],
)
def test_phase_and_cx_basis_keeps_representable_deferred_pair_phases(
    scale: int, multiplier: float | None, state: int, units: int
) -> None:
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport._phase import _DeferredControlledPhaseGate, _DeferredPhaseProduct
    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    theta = Parameter("theta")
    source = QuantumCircuit(2)
    multiplication = None if multiplier is None else _DeferredPhaseProduct(multiplier)
    source.append(
        _DeferredControlledPhaseGate(
            theta, (scale,), 2, state, multiplication=multiplication
        ),
        [0, 1],
    )
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("p", "cx"),
        optimization_level=3,
    )
    distributed = compile_distributed(source, cfg, seed=0)
    value = units * ulp(0.0)
    expected = np.zeros((4, 4))
    expected[state, state] = (
        value if multiplier is None else value * multiplier
    ) * scale
    for output in (
        distributed.basis_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        assert set(output.count_ops()) <= {"p", "cx", "global_phase"}
        bound = output.assign_parameters({theta: value})
        np.testing.assert_array_equal(Operator.from_circuit(bound).data.imag, expected)


@pytest.mark.parametrize("basis", [("u", "cx"), ("rz", "sx", "x", "cx"), ("p", "cx")])
@pytest.mark.parametrize("state", [1, 3])
def test_bound_deferred_pair_preserves_a_tiny_selected_phase(
    basis: tuple[str, ...], state: int
) -> None:
    from math import ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport._phase import _DeferredControlledPhaseGate
    from quport.pipeline import _translate_to_basis

    scale = 2 if "p" in basis else 1 << 53
    phase = scale * ulp(0.0)
    source = QuantumCircuit(2)
    source.append(_DeferredControlledPhaseGate(ulp(0.0), (scale,), 2, state), [0, 1])
    expected = np.zeros((4, 4))
    expected[state, state] = phase

    translated = _translate_to_basis(source, basis, seed=0)

    np.testing.assert_array_equal(Operator(translated).data.imag, expected)


@pytest.mark.parametrize("kind", ["hamiltonian", "pauli", "observable"])
@pytest.mark.parametrize("subnormal", [False, True])
@pytest.mark.parametrize("inverse", [False, True])
def test_scalar_evolution_preserves_tiny_phases_through_routing(
    kind: str, subnormal: bool, inverse: bool
) -> None:
    from math import cos, sin, ulp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import AnnotatedOperation, InverseModifier
    from qiskit.circuit.library import HamiltonianGate, PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparseObservable, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    duration = ulp(0.0) if subnormal else 1e-17
    identity = np.eye(4)
    if kind == "hamiltonian":
        evolution = HamiltonianGate(identity, duration)
    else:
        representation = SparsePauliOp if kind == "pauli" else SparseObservable
        generator = representation.from_list([("II", 1.0)])
        evolution = PauliEvolutionGate(
            generator, duration, synthesis=MatrixExponential()
        )
    operation = (
        AnnotatedOperation(evolution, InverseModifier()) if inverse else evolution
    )
    source = QuantumCircuit(2)
    source.append(operation, source.qubits)
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    phase = duration if inverse else -duration
    expected = identity * complex(cos(phase), sin(phase))

    distributed = compile_distributed(source, cfg, seed=0)

    for output in (
        distributed.basis_circuit,
        distributed.physical_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        np.testing.assert_array_equal(Operator.from_circuit(output).data, expected)


@pytest.mark.parametrize("synthesis_name", ["matrix", "suzuki"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("controlled", [False, True])
def test_empty_native_evolution_is_identity_in_public_compilers(
    synthesis_name: str, grouped: bool, controlled: bool
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparseObservable
    from qiskit.synthesis import MatrixExponential, SuzukiTrotter

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    zero = SparseObservable.zero(2)
    generator = [zero, zero] if grouped else zero
    synthesis = MatrixExponential() if synthesis_name == "matrix" else SuzukiTrotter()
    time = Parameter("duration") if controlled else 0.25
    evolution = PauliEvolutionGate(generator, time, synthesis=synthesis)
    operation = (
        AnnotatedOperation(evolution, [ControlModifier(1, 0), InverseModifier()])
        if controlled
        else evolution
    )
    source = QuantumCircuit(operation.num_qubits)
    source.x(source.num_qubits - 1)
    source.append(operation, source.qubits)
    source.h(0)
    expected = QuantumCircuit(source.num_qubits)
    expected.x(source.num_qubits - 1)
    expected.h(0)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=source.num_qubits,
        comm_qubits_per_qpu=0,
    )

    distributed = compile_distributed(source, cfg, seed=0)

    for output in (
        distributed.basis_circuit,
        distributed.physical_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        np.testing.assert_allclose(
            Operator.from_circuit(output).data,
            Operator(expected).data,
            rtol=0,
            atol=1e-13,
        )


@pytest.mark.parametrize("grouped", [False, True])
def test_zero_duration_matrix_evolution_does_not_materialize_its_generator(
    grouped: bool,
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.pipeline import _translate_to_basis

    terms = [("X", 1e308), ("X", 1e308)]
    generator = (
        [SparsePauliOp.from_list([term]) for term in terms]
        if grouped
        else SparsePauliOp.from_list(terms)
    )
    source = QuantumCircuit(1)
    source.append(
        PauliEvolutionGate(generator, 0.0, synthesis=MatrixExponential()), [0]
    )

    compiled = _translate_to_basis(source, ("u", "cx"), seed=0)

    np.testing.assert_array_equal(Operator(compiled).data, np.eye(2))


@pytest.mark.parametrize("time", [1e200, 1e-200])
def test_qdrift_rescales_an_extreme_time_and_weight(time: float) -> None:
    from cmath import exp

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import QDrift

    from quport.pipeline import _translate_to_basis

    circuit = QuantumCircuit(1)
    weight = 0.5 / time
    hamiltonian = SparsePauliOp.from_list([("Z", weight)])
    evolution = PauliEvolutionGate(hamiltonian, time=time, synthesis=QDrift(seed=1))
    circuit.append(evolution, [0])

    translated = _translate_to_basis(circuit, ("u", "cx"), seed=0)

    phase = exp(-0.5j)
    expected = np.diag([phase, phase.conjugate()])
    np.testing.assert_allclose(Operator(translated).data, expected, rtol=0, atol=1e-14)
    assert evolution.time == time
    assert evolution.operator.coeffs[0] == weight


@pytest.mark.parametrize("exponent", [700, -700])
def test_qdrift_reciprocal_scaling_preserves_the_seeded_samples(exponent: int) -> None:
    from math import ldexp

    from qiskit import QuantumCircuit, qasm3
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparseObservable, SparsePauliOp
    from qiskit.synthesis import QDrift

    from quport.pipeline import _translate_to_basis

    def translated(power: int) -> QuantumCircuit:
        hamiltonian = [
            SparseObservable.from_list([("ZZ", ldexp(0.5, -power))]),
            SparsePauliOp.from_list(
                [("XX", ldexp(-0.75, -power)), ("IX", ldexp(0.25, -power))]
            ),
        ]
        synthesis = QDrift(
            seed=27,
            reps=2,
            cx_structure="fountain",
            wrap=True,
            preserve_order=False,
            insert_barriers=True,
        )
        circuit = QuantumCircuit(2)
        evolution = PauliEvolutionGate(
            hamiltonian, time=ldexp(1.0, power), synthesis=synthesis
        )
        for _ in range(3):
            circuit.append(evolution, [0, 1])
        return _translate_to_basis(circuit, ("u", "cx"), seed=0)

    assert qasm3.dumps(translated(exponent)) == qasm3.dumps(translated(0))


@pytest.mark.parametrize(
    ("duration", "weight"), [(1e-200, 1.0), (1.0, 1e-200), (-1e-100, 1e-100)]
)
def test_qdrift_samples_when_the_squared_count_underflows(
    duration: float, weight: float
) -> None:
    from fractions import Fraction

    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import QDrift

    from quport.pipeline import _translate_to_basis

    circuit = QuantumCircuit(1)
    evolution = PauliEvolutionGate(
        SparsePauliOp.from_list([("X", weight)]), duration, synthesis=QDrift(seed=1)
    )
    circuit.append(evolution, [0])

    compiled = _translate_to_basis(circuit, ("rx", "rz", "cx"), seed=0)

    # A nonzero time and generator give a positive exact sample count.
    angle = float(Fraction(duration) * Fraction(weight))
    assert Operator(compiled).data[1, 0] == -1j * angle


def test_qdrift_underflow_and_identity_preserve_later_seeded_samples() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import QDrift

    from quport.pipeline import _translate_to_basis

    circuit = QuantumCircuit(1)
    seed = 2
    synthesis = QDrift(seed=seed)
    operator = SparsePauliOp.from_list([("X", 0.5), ("Z", -0.5)])
    zero = SparsePauliOp.from_list([("X", 0.0)])
    for hamiltonian, duration in (
        (zero, 1.0),
        (operator, 1e-200),
        (operator, 0.25),
        (operator, 0.0),
        (operator, -1e-200),
        (operator, 0.25),
    ):
        circuit.append(
            PauliEvolutionGate(hamiltonian, duration, synthesis=synthesis), [0]
        )

    compiled = _translate_to_basis(circuit, ("rx", "rz", "cx"), seed=0)

    reference = QuantumCircuit(1)
    reference_synthesis = QDrift(seed=seed)
    for duration in (0.125, 0.25, -0.125, 0.25):
        # A safe duration uses the same one sample. Compare to the SDK's
        # normal synthesis path, which may evaluate more than one candidate.
        reference.append(
            PauliEvolutionGate(operator, duration, synthesis=reference_synthesis), [0]
        )
    reference = _translate_to_basis(reference, ("rx", "rz", "cx"), seed=0)
    expected = [
        (item.operation.name, item.operation.params[0] * scale)
        for item, scale in zip(reference.data, (8e-200, 1.0, 8e-200, 1.0), strict=True)
    ]
    assert [
        (item.operation.name, item.operation.params[0]) for item in compiled.data
    ] == expected


def test_basis_translation_preserves_a_changed_pauli_evolution_time() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import EvolutionSynthesis

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    class ExactXSynthesis(EvolutionSynthesis):
        def synthesize(self, evolution: PauliEvolutionGate) -> QuantumCircuit:
            circuit = QuantumCircuit(1)
            circuit.rx(2 * evolution.time, 0)
            return circuit

    evolution = PauliEvolutionGate(SparsePauliOp("X"), 0.2, synthesis=ExactXSynthesis())
    assert evolution.definition.data[0].operation.params == [0.4]
    duration = Parameter("duration")
    evolution.time = duration
    qc = QuantumCircuit(1)
    qc.append(evolution, [0])
    expected = QuantumCircuit(1)
    expected.rx(1.8, 0)
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    for circuit in (
        transpile_baseline(qc, cfg, seed=0).mapped_circuit,
        map_and_transpile(qc, cfg, seed=0).mapped_circuit,
        compile_distributed(qc, cfg, seed=0).basis_circuit,
    ):
        assert list(circuit.parameters) == [duration]
        bound = circuit.assign_parameters({duration: 0.9})
        assert Operator.from_circuit(bound).data == pytest.approx(
            Operator(expected).data
        )


def test_a_defined_snapshot_instruction_is_expanded_before_partitioning() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Instruction

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    definition = QuantumCircuit(3, 1)
    definition.x(0)
    definition.measure(0, 0)
    instruction = Instruction("snapshot", 3, 1, [])
    instruction.definition = definition
    wrapped = QuantumCircuit(3, 1)
    wrapped.append(instruction, [2, 0, 1], [0])
    explicit = QuantumCircuit(3, 1)
    explicit.x(2)
    explicit.measure(2, 0)

    # The wrapper has more operands than fit on one QPU, but its definition
    # acts on only one. Normalize before interpreting it as a remote gate.
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        optimization_level=0,
    )
    distributed = compile_distributed(wrapped, cfg, seed=0, strategy="balanced")
    assert distributed.basis_circuit == explicit
    assert distributed.routed_remote_ops == []
    assert distributed.aggregation.remote_gates == 0
    for run in (map_and_transpile, transpile_baseline):
        assert (
            run(wrapped, cfg, seed=0).mapped_circuit
            == run(explicit, cfg, seed=0).mapped_circuit
        )


def test_an_opaque_snapshot_instruction_is_rejected_before_splitting() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Instruction

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(2)
    qc.append(Instruction("snapshot", 2, 0, []), [0, 1])
    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    for run in (transpile_baseline, map_and_transpile, compile_distributed):
        with pytest.raises(ValueError, match="snapshot.*has no definition"):
            run(qc, cfg, seed=0)


@pytest.mark.parametrize("instruction_name", ["measure", "custom_wrapper"])
@pytest.mark.parametrize("condition_kind", ["bit", "register", "expression"])
def test_inlining_custom_instructions_remaps_classical_conditions(
    instruction_name: str, condition_kind: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ClassicalRegister, Instruction
    from qiskit.circuit.classical import expr

    from quport.pipeline import transpile_baseline

    definition = QuantumCircuit(1, 1)
    if condition_kind == "register":
        condition = (definition.cregs[0], 1)
    elif condition_kind == "expression":
        condition = expr.lift(definition.clbits[0])
    else:
        condition = (definition.clbits[0], 1)
    with definition.if_test(condition):
        definition.x(0)

    instruction = Instruction(instruction_name, 1, 1, [])
    instruction.definition = definition
    qc = QuantumCircuit(2, 3)
    qc.append(instruction, [1], [2])
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        optimization_level=0,
    )

    mapped = transpile_baseline(qc, cfg, seed=0).mapped_circuit
    conditional = mapped.data[0]
    target = mapped.clbits[2]
    assert conditional.clbits == (target,)
    mapped_condition = conditional.operation.condition
    if condition_kind == "expression":
        assert mapped_condition == expr.lift(target)
    elif condition_kind == "register":
        register, value = mapped_condition
        assert isinstance(register, ClassicalRegister)
        assert list(register) == [target]
        assert value == 1
    else:
        assert mapped_condition == (target, 1)


@pytest.mark.parametrize("conditioned", [False, True])
def test_custom_instruction_inlining_avoids_register_alias_name_collisions(
    conditioned: bool,
) -> None:
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import IfElseOp, Instruction, Store

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    prefix = ClassicalRegister.prefix
    last = int(ClassicalRegister(1).name.removeprefix(prefix))
    occupied = [
        ClassicalRegister(3, f"{prefix}{number}")
        for number in range(last + 1, last + 5)
    ]
    source = QuantumCircuit(QuantumRegister(2, "program"), *occupied)
    definition = QuantumCircuit(1, 2)
    if conditioned:
        with definition.if_test((definition.cregs[0], 1)):
            definition.x(0)
    else:
        definition.store(definition.cregs[0], 1)
    wrapper = Instruction("aliased_register_call", 1, 2, [])
    wrapper.definition = definition
    source.append(wrapper, [1], [2, 0])
    cfg = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0, optimization_level=0
    )

    for circuit in (
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        compile_distributed(source, cfg, seed=0).basis_circuit,
    ):
        assert circuit.num_clbits == source.num_clbits
        assert all(register in circuit.cregs for register in occupied)
        (instruction,) = circuit.data
        operation = instruction.operation
        if conditioned:
            assert isinstance(operation, IfElseOp)
            alias, value = operation.condition
        else:
            assert isinstance(operation, Store)
            alias, value = operation.lvalue.var, operation.rvalue.value
        assert alias in circuit.cregs and alias not in occupied
        assert tuple(alias) == (circuit.clbits[2], circuit.clbits[0])
        assert value == 1


def test_reused_custom_instruction_keeps_its_local_variables_independent() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import IfElseOp, Instruction, Store
    from qiskit.circuit.classical import expr

    from quport.pipeline import transpile_baseline

    definition = QuantumCircuit(1, 2)
    local = definition.add_var("flag", expr.lift(definition.clbits[0]))
    with definition.if_test(local):
        definition.x(0)
        definition.store(definition.clbits[1], local)
    wrapper = Instruction("conditional_copy", 1, 2, [])
    wrapper.definition = definition

    source = QuantumCircuit(2, 3)
    outer = source.add_var("flag", False)
    source.store(source.clbits[1], outer)
    source.x(0)
    source.measure(0, 2)
    source.append(wrapper, [1], [2, 0])
    source.append(wrapper, [0], [1, 2])
    cfg = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0, optimization_level=0
    )

    for compile_circuit in (transpile_baseline, map_and_transpile):
        mapped = compile_circuit(source, cfg, seed=0).mapped_circuit
        declarations = tuple(mapped.iter_declared_vars())
        assert len(declarations) == len(set(declarations)) == 3
        assert len({var.name for var in declarations}) == 3
        assert outer in declarations and local not in declarations
        initializers = {
            operation.lvalue: operation.rvalue
            for item in mapped.data
            if isinstance(operation := item.operation, Store)
        }
        assert initializers[outer] == expr.lift(False)

        outputs = {}
        for item in mapped.data:
            operation = item.operation
            if not isinstance(operation, IfElseOp):
                continue
            variable = operation.condition
            assert variable in declarations and variable != outer
            (block,) = operation.blocks
            assert tuple(block.iter_captured_vars()) == (variable,)
            (store,) = [
                child.operation
                for child in block.data
                if isinstance(child.operation, Store)
            ]
            assert store.rvalue == variable
            destination = item.clbits[block.find_bit(store.lvalue.var).index]
            outputs[destination] = initializers[variable]
        assert outputs == {
            mapped.clbits[0]: expr.lift(mapped.clbits[2]),
            mapped.clbits[2]: expr.lift(mapped.clbits[1]),
        }

    assert tuple(definition.iter_declared_vars()) == (local,)
    assert definition.data[1].operation.condition == local
    assert tuple(source.iter_declared_vars()) == (outer,)


@pytest.mark.parametrize("nested", [False, True])
def test_custom_instruction_inlining_reuses_caller_captures(nested: bool) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, IfElseOp, Instruction, Store
    from qiskit.circuit.classical import expr

    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2, 3)
    flag = source.add_var("flag", False)
    wait = source.add_stretch("wait")
    definition = QuantumCircuit(1, 2, captures=(flag, wait))

    def payload() -> None:
        definition.store(flag, definition.clbits[1])
        definition.delay(wait, 0)

    if nested:
        with definition.if_test((definition.clbits[0], True)):
            payload()
    else:
        payload()
    wrapper = Instruction("update_captured_flag", 1, 2, [])
    wrapper.definition = definition
    source.append(wrapper, [1], [2, 0])
    with source.if_test(flag):
        source.x(0)
    cfg = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0, optimization_level=0
    )

    for compile_circuit in (transpile_baseline, map_and_transpile):
        mapped = compile_circuit(source, cfg, seed=0).mapped_circuit
        assert tuple(mapped.iter_declared_vars()) == (flag,)
        assert tuple(mapped.iter_declared_stretches()) == (wait,)
        assert not tuple(mapped.iter_captures())
        branches = [
            item for item in mapped.data if isinstance(item.operation, IfElseOp)
        ]
        assert branches[-1].operation.condition == flag
        if nested:
            writer, _ = branches
            assert writer.operation.condition == (mapped.clbits[2], True)
            (scope,) = writer.operation.blocks
            outer_bits = writer.clbits
            assert tuple(scope.iter_captured_vars()) == (flag,)
            assert tuple(scope.iter_captured_stretches()) == (wait,)
        else:
            assert len(branches) == 1
            scope = mapped
            outer_bits = scope.clbits

        (store,) = [
            item.operation
            for item in scope.data
            if isinstance(item.operation, Store)
            and isinstance(item.operation.rvalue, expr.Var)
        ]
        assert store.lvalue == flag
        assert outer_bits[scope.find_bit(store.rvalue.var).index] == mapped.clbits[0]
        (delay,) = [
            item.operation for item in scope.data if isinstance(item.operation, Delay)
        ]
        assert delay.duration == wait

    assert tuple(definition.iter_captures()) == (flag, wait)


@pytest.mark.parametrize("nested", [False, True])
def test_custom_instruction_keeps_distinct_local_delay_stretches(nested: bool) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration, Instruction
    from qiskit.circuit.classical import expr

    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2)
    outer = source.add_stretch("wait")
    source.delay(outer, 0)
    definition = QuantumCircuit(1)
    local = definition.add_stretch("wait")
    delay = expr.add(local, Duration.dt(2))
    definition.delay(delay, 0)
    instruction = Instruction("local_wait", 1, 0, [])
    instruction.definition = definition
    if nested:
        wrapper = QuantumCircuit(1)
        wrapper.append(instruction, [0])
        instruction = wrapper.to_instruction()
    source.append(instruction, [1])
    source.append(instruction, [0])
    config = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0, optimization_level=0
    )

    for compile_circuit in (transpile_baseline, map_and_transpile):
        mapped = compile_circuit(source, config, seed=0).mapped_circuit
        stretches = set(mapped.iter_declared_stretches())
        assert len(stretches) == len({stretch.name for stretch in stretches}) == 3
        assert outer in stretches and local not in stretches
        assert not tuple(mapped.iter_captures())
        assert mapped.layout is not None
        wire0, wire1 = mapped.layout.final_index_layout()
        delays = [item for item in mapped.data if isinstance(item.operation, Delay)]
        (outer_call,) = [item for item in delays if item.operation.duration == outer]
        local_calls = [item for item in delays if item.operation.duration != outer]
        assert outer_call.qubits == (mapped.qubits[wire0],)
        assert {item.qubits for item in local_calls} == {
            (mapped.qubits[wire0],),
            (mapped.qubits[wire1],),
        }
        assert len(local_calls) == 2
        for stretch in stretches - {outer}:
            expected = expr.add(stretch, Duration.dt(2))
            assert sum(item.operation.duration == expected for item in local_calls) == 1
        assert qasm3_text(mapped).count("stretch ") == 3

    assert tuple(definition.iter_declared_stretches()) == (local,)
    assert definition.data[0].operation.duration == delay


def test_composite_nested_conditions_keep_their_classical_bit_positions() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import IfElseOp, Instruction
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    definition = QuantumCircuit(2, 2, global_phase=0.125)
    with definition.if_test(expr.lift(definition.clbits[0])):
        with definition.if_test((definition.clbits[1], 0)):
            definition.x(0)
    wrapper = Instruction("custom_wrapper", 2, 2, [])
    wrapper.definition = definition
    qc = QuantumCircuit(4, 4)
    qc.x(0)
    qc.measure(0, 3)
    qc.append(wrapper, [2, 1], [3, 1])
    qc.measure(2, 0)
    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)

    distributed = compile_distributed(qc, cfg, seed=0)
    assert distributed.global_metrics.n_1q == 4
    for circuit in (
        transpile_baseline(qc, cfg, seed=0).mapped_circuit,
        map_and_transpile(qc, cfg, seed=0).mapped_circuit,
        distributed.basis_circuit,
    ):
        (outer,) = [
            item for item in circuit.data if isinstance(item.operation, IfElseOp)
        ]
        assert outer.operation.condition == expr.lift(circuit.clbits[3])
        body = outer.operation.blocks[0]
        (inner,) = body.data
        target, expected = inner.operation.condition
        assert outer.clbits[body.find_bit(target).index] == circuit.clbits[1]
        assert expected == 0
        assert circuit.global_phase == 0.125


@pytest.mark.parametrize(
    ("routing_method", "nested"),
    [("sabre", False), ("lookahead", False), ("sabre", True)],
)
def test_routing_preserves_measurement_before_an_overlapping_store(
    routing_method: str, nested: bool
) -> None:
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit import Clbit, IfElseOp, Store
    from qiskit.circuit.classical import expr, types

    bits = [Clbit() for _ in range(3)]
    keep = ClassicalRegister(bits=bits[:2], name="keep")
    reverse = ClassicalRegister(bits=bits[:2][::-1], name="reverse")
    source = QuantumCircuit(4)
    source.add_bits(bits)
    source.add_register(keep, reverse)

    def measure_and_overwrite() -> None:
        source.x(0)
        source.measure(0, bits[0])
        store = Store(expr.lift(reverse), expr.lift(0, types.Uint(2)))
        source.append(store, [])
        source.cx(1, 3)

    if nested:
        with source.if_test((bits[2], False)):
            measure_and_overwrite()
    else:
        measure_and_overwrite()

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        optimization_level=0,
        routing_method=routing_method,
    )
    routed = map_and_transpile(source, cfg, seed=0).mapped_circuit
    assert routed.layout is not None
    scope = routed
    if nested:
        (condition,) = [
            item.operation
            for item in routed.data
            if isinstance(item.operation, IfElseOp)
        ]
        scope = condition.blocks[0]
    classical = [
        item for item in scope.data if item.operation.name in ("measure", "store")
    ]
    assert [item.operation.name for item in classical] == ["measure", "store"]
    measurement, overwrite = classical
    assert tuple(overwrite.operation.lvalue.var) == (bits[1], measurement.clbits[0])
    assert overwrite.operation.rvalue.value == 0
    assert overwrite.clbits == () and overwrite.operation.num_clbits == 0
    assert overwrite.operation.label is None


@pytest.mark.parametrize(
    "entry", ["compile_distributed", "map_and_transpile", "baseline"]
)
def test_classical_register_named_q_survives_layout(entry: str) -> None:
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        optimization_level=1,
    )
    source = ClassicalRegister(2, "q")
    # Occupy the preferred aliases to check that neither name is overwritten.
    spare = ClassicalRegister(1, "quport_physical")
    qc = QuantumCircuit(QuantumRegister(4, "quport_classical"), source, spare)
    qc.x(0)
    qc.cx(0, 3)
    qc.cx(1, 3)
    qc.cx(0, 2)
    qc.measure(0, 0)
    with qc.if_test((source, 1)):
        with qc.if_test(expr.equal(source, 1)):
            qc.cx(0, 3)

    if entry == "compile_distributed":
        result = compile_distributed(qc, cfg, seed=1)
        programs = [result.physical_circuit, result.local_routed[0]]
    elif entry == "map_and_transpile":
        programs = [map_and_transpile(qc, cfg, seed=1).mapped_circuit]
    else:
        programs = [transpile_baseline(qc, cfg, seed=1).mapped_circuit]

    for mapped in programs:
        assert mapped.cregs == [source, spare]
        assert mapped.clbits == qc.clbits
        assert {reg.name for reg in mapped.qregs}.isdisjoint(
            reg.name for reg in mapped.cregs
        )
        condition = next(
            item.operation for item in mapped.data if item.operation.name == "if_else"
        )
        assert condition.condition == (source, 1)
        nested = next(
            item.operation
            for item in condition.blocks[0].data
            if item.operation.name == "if_else"
        )
        assert nested.condition == expr.equal(source, 1)
        assert "bit[2] q;" in qasm3_text(mapped)

    routed = programs[-1]
    assert routed.layout.final_index_layout() != routed.layout.initial_index_layout()
    assert qc.qregs[0].name == "quport_classical"
    assert qc.cregs == [source, spare]


@pytest.mark.parametrize("subnormal", [False, True])
def test_classical_q_alias_survives_nested_nonadjacent_routing(subnormal: bool) -> None:
    from math import ulp

    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    register = ClassicalRegister(1, "q")
    source = QuantumCircuit(QuantumRegister(3, "quport_classical"), register)
    angle = 16 * ulp(0.0) if subnormal else 0.125
    with source.for_loop(range(2)):
        with source.if_test((register, 0)):
            source.cp(angle, 0, 2)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        basis_gates=("u", "cp", "cx"),
        optimization_level=3,
    )

    distributed = compile_distributed(source, cfg, seed=0)
    for output in (
        distributed.local_routed[0],
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ):
        (loop,) = output.data
        (loop_body,) = loop.operation.blocks
        (condition,) = loop_body.data
        (branch,) = condition.operation.blocks
        assert condition.operation.condition == (register, 0)
        assert output.cregs == loop_body.cregs == branch.cregs == [register]
        assert all(
            quantum.name != "q"
            for scope in (output, loop_body, branch)
            for quantum in scope.qregs
        )
        assert [
            item.operation.params for item in branch.data if item.operation.name == "cp"
        ] == [[angle]]


@pytest.mark.parametrize(
    ("field", "value"),
    [("n_qpus", None), ("n_qpus", "3"), ("compute_qubits_per_qpu", None)],
)
def test_pipelines_report_a_non_numeric_size_as_a_value_error(
    field: str, value: object
) -> None:
    """The capacity check ran first and tripped over it as a TypeError."""
    from qiskit import QuantumCircuit

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    cfg = MultiQPUConfig(**{field: value})  # type: ignore[arg-type]
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    for run in (compile_distributed, map_and_transpile, transpile_baseline):
        with pytest.raises(ValueError, match=f"{field} must be an integer"):
            run(qc, cfg, seed=0)


@pytest.mark.parametrize("entry", ["sweep", "benchmark"])
def test_an_unusable_out_csv_is_refused_before_any_trial_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    import quport.pipeline as pipeline

    calls = []
    real = pipeline.map_and_transpile

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pipeline, "map_and_transpile", counting)
    with pytest.raises(ValueError, match="names a directory"):
        if entry == "sweep":
            pipeline.sweep_topologies(
                n_logical=4,
                depth=3,
                trials=1,
                seed=0,
                out_csv=str(tmp_path),
                intra_topologies=("clique",),
                inter_topologies=("switch",),
                comm_ports=(1,),
                compute_per_qpu=2,
                n_qpus=3,
                strategies=("balanced",),
            )
        else:
            pipeline.benchmark_random_circuits(
                MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=2),
                4,
                3,
                2,
                out_csv=str(tmp_path),
                strategies=("balanced",),
            )
    assert calls == []

    with pytest.raises(ValueError, match="filesystem path"):
        pipeline.sweep_topologies(
            n_logical=4, depth=3, trials=1, seed=0, out_csv=None  # type: ignore[arg-type]
        )


def test_an_empty_benchmark_out_csv_does_not_skip_the_requested_write() -> None:
    from quport.pipeline import benchmark_random_circuits

    with pytest.raises(ValueError, match="out_csv must be a non-empty path"):
        benchmark_random_circuits(
            MultiQPUConfig(), n_logical=0, depth=0, trials=0, out_csv=""
        )


def test_basis_translation_keeps_a_namesake_nested_in_another_custom_gate() -> None:
    """Qiskit unrolls the wrapper and then translates what it holds by name,
    so a nested custom ``swap`` became a real SWAP and a nested parameterless
    ``rzz`` came out as ``rzz(theta)`` with ``theta`` unbound."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import _translate_to_basis

    def custom(name: str, definition: QuantumCircuit) -> object:
        gate = definition.to_gate()
        gate.name = name
        return gate

    one_cx = QuantumCircuit(2)
    one_cx.cx(0, 1)
    one_cz = QuantumCircuit(2)
    one_cz.cz(0, 1)
    wrapped = QuantumCircuit(2)
    wrapped.append(custom("swap", one_cx), [0, 1])
    wrapped.append(custom("rzz", one_cz), [0, 1])
    deeper = QuantumCircuit(2)
    deeper.append(custom("wrap", wrapped), [0, 1])
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.append(custom("outer", deeper), [0, 1])
    expected = QuantumCircuit(2)
    expected.x(0)
    expected.cx(0, 1)
    expected.cz(0, 1)

    translated = _translate_to_basis(qc, ("rz", "sx", "x", "cx"), 0)
    assert not translated.parameters
    assert Operator(translated).equiv(Operator(expected))

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    compiled = compile_distributed(qc, cfg, seed=0, strategy="balanced")
    assert not compiled.basis_circuit.parameters
    assert Operator(compiled.basis_circuit).equiv(Operator(expected))
    mapped = map_and_transpile(qc, cfg, seed=0, strategy="balanced").mapped_circuit
    assert not mapped.parameters
    assert Operator.from_circuit(mapped).equiv(Operator(expected))


@pytest.mark.parametrize("entry", ["baseline", "distributed"])
def test_legacy_sabre_reports_lexical_scope_routing_failure(entry: str) -> None:
    from qiskit import QuantumCircuit
    from qiskit import __version__ as qiskit_version
    from qiskit.circuit import BoxOp

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(4)
    source.x(0)
    source.cx(0, 3)
    for wire, value in ((0, True), (3, False)):
        with source.box(label=f"private-{wire}"):
            flag = source.add_var("flag", value)
            with source.if_test(flag):
                source.x(wire)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        optimization_level=0,
        basis_gates=("x", "cx"),
    )

    def compile_circuit() -> QuantumCircuit:
        if entry == "baseline":
            return transpile_baseline(source, config, seed=0).mapped_circuit
        return compile_distributed(
            source, config, strategy="balanced", seed=0
        ).local_routed[0]

    if qiskit_version.partition("+")[0] in {"2.0.0", "2.0.1", "2.0.2"}:
        with pytest.raises(
            ValueError, match=r"SABRE cannot route classical variables.*Qiskit 2\.0\.3"
        ) as error:
            compile_circuit()
        assert type(error.value.__cause__).__name__ == "PanicException"
        return

    mapped = compile_circuit()
    layout = mapped.layout.final_index_layout()
    assert layout != list(range(4))
    assert {
        item.operation.label: mapped.find_bit(item.qubits[0]).index
        for item in mapped.data
        if isinstance(item.operation, BoxOp)
    } == {f"private-{wire}": layout[wire] for wire in (0, 3)}


def test_global_routing_reports_a_failure_that_is_not_disconnection() -> None:
    """Routing method ``basic`` cannot handle control flow on any machine;
    the failure was blamed on the disconnected QPUs instead."""
    from qiskit import QuantumCircuit
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(4, 1)
    qc.cx(0, 2)
    qc.cx(0, 2)
    qc.measure(1, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)

    with pytest.raises(TranspilerError, match="control flow"):
        transpile_baseline(
            qc, _disconnected_cfg(routing_method="basic", optimization_level=1), seed=0
        )


@pytest.mark.parametrize(
    "routing_method, target", [("sabre", 3), ("sabre", 1), ("none", 1)]
)
def test_global_routing_preserves_or_diagnoses_nested_classical_scope(
    routing_method: str, target: int
) -> None:
    import qiskit
    from qiskit.circuit.classical import types
    from qiskit.quantum_info import Operator

    from quport.pipeline import transpile_baseline

    qc = qiskit.QuantumCircuit(4)
    flag = qc.add_input("flag", types.Bool())
    with qc.for_loop(range(1)):
        with qc.if_test(flag):
            qc.h(0)
            qc.cx(0, target)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        routing_method=routing_method,
        optimization_level=0,
    )
    version = qiskit.__version__.partition("+")[0]
    if target == 3 and version in {"2.0.0", "2.0.1", "2.0.2"}:
        with pytest.raises(ValueError, match=r"SABRE.*control-flow.*Qiskit 2\.0\.3"):
            transpile_baseline(qc, cfg, seed=0)
        return

    mapped = transpile_baseline(qc, cfg, seed=0).mapped_circuit
    (loop,) = mapped.data
    (body,) = loop.operation.blocks
    (conditional,) = body.data
    (branch,) = conditional.operation.blocks
    assert tuple(mapped.iter_input_vars()) == (flag,)
    assert tuple(body.iter_captured_vars()) == (flag,)
    assert conditional.operation.condition == flag

    physical_operands = {
        bit: mapped.find_bit(loop.qubits[body.find_bit(outer).index]).index
        for bit, outer in zip(branch.qubits, conditional.qubits, strict=True)
    }
    actual = qiskit.QuantumCircuit(4, global_phase=branch.global_phase)
    for instruction in branch.data:
        positions = [physical_operands[bit] for bit in instruction.qubits]
        if len(positions) == 2:
            assert abs(positions[0] - positions[1]) == 1
        actual.append(instruction.operation, positions)
    expected = qiskit.QuantumCircuit(4)
    expected.h(0)
    expected.cx(0, target)
    assert Operator(actual).equiv(Operator(expected))


@pytest.mark.parametrize("optimization_level", [0, 3])
@pytest.mark.parametrize("exit_name", ["break_loop", "continue_loop"])
@pytest.mark.parametrize("width", [0, 1])
@pytest.mark.parametrize("standalone", [False, True])
def test_narrow_loop_exit_orders_quantum_gates_and_stores(
    optimization_level: int, exit_name: str, width: int, standalone: bool
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import BreakLoopOp, ContinueLoopOp, ForLoopOp, IfElseOp, Store
    from qiskit.circuit.classical import types
    from qiskit.circuit.library import HGate, XGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(3, 2)
    if standalone:
        flag = source.add_input("flag", types.Bool())
        slot = source.add_var("slot", True)
        body = QuantumCircuit(3, 2, captures=(flag, slot))
        condition = flag
    else:
        body = QuantumCircuit(3, 2)
        slot = body.clbits[1]
        condition = (body.clbits[0], True)
    branch = QuantumCircuit(width, 1)
    jump = BreakLoopOp if exit_name == "break_loop" else ContinueLoopOp
    branch.append(jump(width, 1, label="exit"), branch.qubits, branch.clbits)
    body.x(0)
    body.store(slot, False)
    body.append(
        IfElseOp(condition, branch), body.qubits[1 : 1 + width], body.clbits[:1]
    )
    body.h(2)
    body.store(slot, True)
    source.append(ForLoopOp(range(2), None, body), source.qubits, source.clbits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=optimization_level,
    )
    outputs = (
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    )
    for output in outputs:
        loop = next(
            item for item in output.data if isinstance(item.operation, ForLoopOp)
        )
        (mapped_body,) = loop.operation.blocks
        boundary = next(
            index
            for index, item in enumerate(mapped_body.data)
            if isinstance(item.operation, IfElseOp)
        )
        conditional = mapped_body.data[boundary]
        (mapped_branch,) = conditional.operation.blocks
        (exit_instruction,) = mapped_branch.data
        assert exit_instruction.operation.name == exit_name
        assert exit_instruction.operation.label == "exit"
        assert exit_instruction.qubits == tuple(mapped_branch.qubits)
        assert len(exit_instruction.qubits) == mapped_body.num_qubits == 3
        assert len(exit_instruction.clbits) == mapped_body.num_clbits == 2
        if standalone:
            assert conditional.operation.condition == flag
            assert mapped_branch.has_var(slot)
        for segment, value, gate in (
            (mapped_body.data[:boundary], False, XGate()),
            (mapped_body.data[boundary + 1 :], True, HGate()),
        ):
            (store,) = [
                item.operation for item in segment if isinstance(item.operation, Store)
            ]
            assert store.rvalue.value == value
            if standalone:
                assert store.lvalue == slot
            else:
                assert (
                    loop.clbits[mapped_body.find_bit(store.lvalue.var).index]
                    == output.clbits[1]
                )
            (executed,) = [item.operation for item in segment if item.qubits]
            np.testing.assert_allclose(
                Operator(executed).data, Operator(gate).data, rtol=0, atol=2e-16
            )

    assert branch.num_qubits == width
    assert len(body.data[2].qubits) == width


def test_loop_exit_preserves_stores_when_a_branch_shadows_the_target() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BreakLoopOp, ForLoopOp, IfElseOp, Store
    from qiskit.circuit.classical import types

    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2)
    flag = source.add_input("flag", types.Bool())
    target = source.add_var("target", False)
    with source.for_loop(range(2)):
        source.x(0)
        source.store(target, True)
        with source.if_test(flag, label="exit"):
            local = source.add_var("target", True)
            with source.if_test(local):
                source.store(local, False)
            source.break_loop()
        source.store(target, False)
        source.h(1)

    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        optimization_level=3,
        basis_gates=("u", "cx"),
    )
    for compile_circuit in (map_and_transpile, transpile_baseline):
        mapped = compile_circuit(source, config, seed=0).mapped_circuit
        (body,) = next(
            item.operation.blocks
            for item in mapped.data
            if isinstance(item.operation, ForLoopOp)
        )
        boundary = next(
            index
            for index, item in enumerate(body.data)
            if isinstance(item.operation, IfElseOp)
        )
        before, after = (
            [
                item.operation
                for item in instructions
                if isinstance(item.operation, Store)
            ]
            for instructions in (body.data[:boundary], body.data[boundary + 1 :])
        )
        assert [(store.lvalue, store.rvalue.value) for store in before] == [
            (target, True)
        ]
        assert [(store.lvalue, store.rvalue.value) for store in after] == [
            (target, False)
        ]
        exit_scope = body.data[boundary].operation
        assert exit_scope.label == "exit"
        (branch,) = exit_scope.blocks
        assert branch.has_var(target)
        (renamed,) = branch.iter_declared_vars()
        assert renamed.type == local.type and renamed.name != target.name
        init, nested, jump = [item.operation for item in branch.data]
        assert init.lvalue == nested.condition == renamed
        (nested_branch,) = nested.blocks
        assert nested_branch.data[0].operation.lvalue == renamed
        assert isinstance(jump, BreakLoopOp)

    (original_body,) = source.data[-1].operation.blocks
    (original_branch,) = original_body.data[2].operation.blocks
    assert original_branch.has_var(local) and not original_branch.has_var(target)


@pytest.mark.parametrize("unit", ["dt", "ns"])
def test_compilation_keeps_the_duration_and_wire_of_numeric_delays(unit: str) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2)
    source.h(0)
    source.delay(11, 0, unit=unit)
    source.delay(17, 1, unit=unit)
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=3,
    )
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        physical_wires = mapped.layout.final_index_layout()
        delays = {
            mapped.find_bit(item.qubits[0]).index: item.operation
            for item in mapped.data
            if isinstance(item.operation, Delay)
        }
        assert set(delays) == set(physical_wires)
        for wire, duration in zip(physical_wires, (11, 17), strict=True):
            delay = delays[wire]
            if unit == "dt":
                assert (delay.duration, delay.unit) == (duration, unit)
            else:
                assert delay.unit == "s"
                assert delay.duration == pytest.approx(
                    duration * 1e-9, rel=1e-15, abs=0
                )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("unit", ["dt", "ns"])
@pytest.mark.parametrize("optimization_level", [0, 3])
def test_compilation_preserves_labels_of_adjacent_delays_on_the_routed_wire(
    nested: bool, unit: str, optimization_level: int
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(3)
    body = QuantumCircuit(2) if nested else source
    literal = Duration.dt if unit == "dt" else Duration.ns
    authored = (
        Delay(5, unit=unit),
        Delay(expr.sub(literal(9), literal(2))),
        Delay(3, unit=unit),
    )
    authored[0].label = "first wait"
    authored[1].label = "second wait"
    for delay in authored:
        body.append(delay, [0])
    if nested:
        body.cx(0, 1)
        source.append(BoxOp(body, duration=25, unit=unit), [0, 2])
    else:
        source.cx(0, 2)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        basis_gates=("u", "cx"),
        optimization_level=optimization_level,
    )
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        if nested:
            box = mapped.data[0]
            assert isinstance(box.operation, BoxOp)
            scope, operands = box.operation.body, box.qubits
        else:
            scope, operands = mapped, mapped.qubits
        waits = [item for item in scope.data if isinstance(item.operation, Delay)]
        assert mapped.layout is not None
        wire = mapped.layout.initial_index_layout(filter_ancillas=True)[0]
        assert [
            mapped.find_bit(operands[scope.find_bit(item.qubits[0]).index]).index
            for item in waits
        ] == [wire, wire, wire]
        first, second, unlabelled = [item.operation for item in waits]
        assert (first.duration, first.unit, first.label) == (5, unit, "first wait")
        assert (second.duration, second.unit, second.label) == (
            authored[1].duration,
            "expr",
            "second wait",
        )
        expected = (3e-9, "s") if unit == "ns" and not nested else (3, unit)
        assert (unlabelled.duration, unlabelled.unit, unlabelled.label) == (
            *expected,
            None,
        )


@pytest.mark.parametrize("shape", ["root_delay", "nested_delay", "box_duration"])
@pytest.mark.parametrize("kind", ["numeric", "duration_literal", "nested_literal"])
@pytest.mark.parametrize("amount", [float("nan"), float("inf")])
def test_compilation_rejects_explicit_nonfinite_timing_literals(
    shape: str, kind: str, amount: float
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    unit = "ns" if kind == "numeric" else "expr"
    if kind == "nested_literal":
        duration = expr.add(Duration.ns(1), Duration.ns(amount))
    elif kind == "duration_literal":
        duration = expr.lift(Duration.ns(amount))
    else:
        duration = amount
    source = QuantumCircuit(2)
    if shape == "box_duration":
        with source.box(duration=duration, unit=unit):
            source.cx(0, 1)
    else:
        body = QuantumCircuit(2) if shape == "nested_delay" else source
        delay = Delay(duration, unit=unit)
        delay.label = "invalid wait"
        body.append(delay, [0])
        body.cx(0, 1)
        if shape == "nested_delay":
            source.append(BoxOp(body, duration=25, unit="ns"), [0, 1])
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    for compile_circuit in (map_and_transpile, transpile_baseline, compile_distributed):
        with pytest.raises(TranspilerError, match="finite duration literals"):
            compile_circuit(source, config, seed=0)


@pytest.mark.parametrize("optimization_level", [0, 3])
@pytest.mark.parametrize(
    ("active_duration", "active_unit", "zero_unit"),
    [
        (2, "ns", "dt"),
        (2, "ns", "expr"),
        (2, "dt", "ns"),
        (0, "dt", "ns"),
        (5e-324, "ns", "dt"),
    ],
)
def test_compilers_keep_zero_delays_from_a_different_clock_domain(
    optimization_level: int,
    active_duration: int | float,
    active_unit: str,
    zero_unit: str,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    zero = (
        Delay(expr.sub(Duration.dt(10), Duration.dt(10)))
        if zero_unit == "expr"
        else Delay(0, unit=zero_unit)
    )
    zero.label = "idle wire reference"
    source = QuantumCircuit(2)
    source.delay(active_duration, 0, unit=active_unit)
    source.append(zero, [1])
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=optimization_level,
    )
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        wire_of = mapped.layout.final_index_layout()
        delays = {
            mapped.find_bit(item.qubits[0]).index: item.operation
            for item in mapped.data
            if isinstance(item.operation, Delay)
        }
        assert set(delays) == set(wire_of)
        active, idle = [delays[wire] for wire in wire_of]
        if active_unit == "ns" and active_duration == 2:
            assert (active.duration, active.unit) == (2e-9, "s")
        else:
            assert (active.duration, active.unit) == (active_duration, active_unit)
        assert (idle.duration, idle.unit, idle.label) == (
            zero.duration,
            zero.unit,
            zero.label,
        )
        assert not mapped.parameters


@pytest.mark.parametrize("scope", ["flat", "stretch_first", "stretch_last", "nested"])
@pytest.mark.parametrize(
    ("wall_duration", "written_expression"),
    [(5, False), (5e-324, False), (5e-324, True)],
)
def test_compilation_still_rejects_nonzero_delays_in_two_uncalibrated_units(
    scope: str, wall_duration: float, written_expression: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2, 1)

    def add_mixed_delays() -> None:
        source.delay(3, 0, unit="dt")
        source.delay(0, 1, unit="dt")
        if written_expression:
            source.delay(expr.lift(Duration.ns(wall_duration)), 0)
        else:
            source.delay(wall_duration, 0, unit="ns")
        source.cx(0, 1)

    if scope == "nested":
        with source.box(duration=10, unit="dt"):
            with source.if_test((source.clbits[0], True)):
                add_mixed_delays()
    else:
        if scope == "stretch_first":
            source.delay(source.add_stretch("gap"), 0)
        add_mixed_delays()
        if scope == "stretch_last":
            source.delay(source.add_stretch("gap"), 0)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    for compile_circuit in (map_and_transpile, transpile_baseline, compile_distributed):
        with pytest.raises(
            TranspilerError, match="SI units and dt unit must not be mixed"
        ):
            compile_circuit(source, config, seed=0)


@pytest.mark.parametrize("scope", ["box", "if_else"])
@pytest.mark.parametrize("scaled", [False, True])
def test_compilation_rejects_two_active_clocks_inside_a_single_scoped_delay(
    scope: str, scaled: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(3, 1)
    duration = expr.add(Duration.dt(2), Duration.ns(3))
    if scaled:
        duration = expr.div(expr.mul(4.0, duration), 2.0)
    if scope == "if_else":
        source.h(1)
        source.measure(1, 0)
    context = (
        source.box() if scope == "box" else source.if_test((source.clbits[0], True))
    )
    with context:
        source.delay(duration, 0)
        source.cx(0, 2)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        basis_gates=("u", "cx"),
    )
    for compile_circuit in (map_and_transpile, transpile_baseline, compile_distributed):
        with pytest.raises(
            TranspilerError, match="SI units and dt unit must not be mixed"
        ):
            compile_circuit(source, config, seed=0)


@pytest.mark.parametrize("boxed", [False, True])
@pytest.mark.parametrize("case", ["wall", "ticks", "scaled"])
def test_compilation_keeps_a_delay_when_one_clock_cancels_exactly(
    tmp_path: Path, boxed: bool, case: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    tick = Duration.dt(2)
    wall = Duration.ns(3)
    if case == "ticks":
        duration = expr.sub(expr.add(tick, wall), wall)
    elif case == "scaled":
        duration = expr.sub(expr.mul(expr.add(wall, tick), 2.0), Duration.dt(4))
    else:
        duration = expr.sub(expr.add(wall, tick), tick)
    box_time = expr.add(Duration.dt(10), Duration.ns(10))
    source = QuantumCircuit(3)
    if boxed:
        with source.box(duration=box_time, unit="expr"):
            source.delay(duration, 0)
            source.cx(0, 2)
    else:
        source.delay(duration, 0)
        source.cx(0, 2)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        basis_gates=("u", "cx"),
    )

    def delay_of(circuit: QuantumCircuit) -> Delay:
        if boxed:
            box = circuit.data[0].operation
            assert isinstance(box, BoxOp) and box.duration == box_time
            circuit = box.body
        (delay,) = [
            item.operation for item in circuit.data if isinstance(item.operation, Delay)
        ]
        return delay

    destination = tmp_path / "recovered_clock.qasm"
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        assert (delay_of(mapped).duration, delay_of(mapped).unit) == (duration, "expr")
        destination.write_text(qasm3_text(mapped), encoding="utf-8")
        reloaded = delay_of(_load_qasm_circuit(destination))
        assert (reloaded.duration, reloaded.unit) == (duration, "expr")


@pytest.mark.parametrize("negative", [False, True])
def test_compilation_validates_the_net_clock_of_a_scoped_delay(negative: bool) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    tick = Duration.dt(2)
    duration = expr.sub(expr.add(Duration.ns(1), tick), tick)
    source = QuantumCircuit(3)
    with source.box():
        if negative:
            duration = expr.sub(duration, Duration.ns(2))
        else:
            source.delay(1, 0, unit="dt")
        source.delay(duration, 0)
        source.cx(0, 2)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        basis_gates=("u", "cx"),
    )
    diagnostic = (
        "resolves to a negative duration"
        if negative
        else "SI units and dt unit must not be mixed"
    )
    for compile_circuit in (map_and_transpile, transpile_baseline, compile_distributed):
        with pytest.raises(TranspilerError, match=diagnostic):
            compile_circuit(source, config, seed=0)


@pytest.mark.parametrize("with_active_wait", [False, True])
def test_compilation_and_scheduling_keep_a_fully_cancelled_mixed_clock_delay(
    tmp_path: Path, with_active_wait: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.architecture import MultiQPUArchitecture
    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline
    from quport.schedule import _is_zero_delay, estimate_parallel_makespan

    tick, wall = Duration.dt(2), Duration.ns(3)
    duration = expr.sub(expr.sub(expr.add(wall, tick), tick), wall)
    hold = Delay(duration)
    hold.label = "cancelled wait"
    source = QuantumCircuit(2)
    source.append(hold, [0])
    if with_active_wait:
        source.delay(5, 0, unit="ns")
    source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    arch = MultiQPUArchitecture(config)
    model = LatencyModel(oneq=7.0, twoq=11.0)
    expected = 18.0 if with_active_wait else 11.0
    destination = tmp_path / "cancelled_wait.qasm"

    assert _is_zero_delay(source.data[0].operation)
    assert estimate_parallel_makespan(source, arch, model).makespan == expected
    for circuit in (
        source,
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        operation = circuit.data[0].operation
        assert isinstance(operation, Delay) and operation.label == "cancelled wait"
        assert (operation.duration, operation.unit) == (duration, "expr")
        assert _is_zero_delay(operation)
        assert estimate_parallel_makespan(circuit, arch, model).makespan == expected

        destination.write_text(qasm3_text(circuit), encoding="utf-8")
        reloaded = _load_qasm_circuit(destination)
        operation = reloaded.data[0].operation
        assert isinstance(operation, Delay)
        assert (operation.duration, operation.unit) == (duration, "expr")
        assert _is_zero_delay(operation)
        assert estimate_parallel_makespan(reloaded, arch, model).makespan == expected


@pytest.mark.parametrize("unknown", [False, True])
def test_cancelled_clocks_do_not_hide_unresolved_or_invalid_terms(
    unknown: bool,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.pipeline import transpile_baseline
    from quport.schedule import _is_zero_delay

    tick, wall = Duration.dt(2), Duration.ns(3)
    cancelled = expr.sub(expr.sub(expr.add(wall, tick), tick), wall)
    source = QuantumCircuit(1)
    if unknown:
        duration = expr.add(cancelled, source.add_stretch("gap"))
    else:
        duration = expr.div(cancelled, 0.0)
    source.delay(duration, 0)
    assert not _is_zero_delay(source.data[0].operation)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    if unknown:
        mapped = transpile_baseline(source, config, seed=0).mapped_circuit
        assert mapped.data[0].operation.duration == duration
    else:
        with pytest.raises(TranspilerError, match="exact zero divisor"):
            transpile_baseline(source, config, seed=0)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("shape", ["literal", "rounded_zero", "cancelled_stretch"])
def test_compilation_rejects_exact_negative_delay_expressions(
    nested: bool, shape: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline
    from quport.schedule import _constant_duration_value

    source = QuantumCircuit(2)
    if shape == "rounded_zero":
        large = Duration.s(2**53)
        lost = expr.sub(expr.add(large, Duration.s(1)), large)
        duration = expr.sub(Duration.s(0), lost)
        assert _constant_duration_value(duration) == (-1, 0, "s")
    elif shape == "cancelled_stretch":
        gap = source.add_stretch("gap")
        duration = expr.sub(expr.sub(gap, gap), Duration.ns(1))
    else:
        duration = expr.sub(Duration.ns(2), Duration.ns(3))
    if nested:
        with source.box(duration=10, unit="ns"):
            source.delay(duration, 0)
            source.cx(0, 1)
    else:
        source.delay(duration, 0)
        source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    for compile_circuit in (map_and_transpile, transpile_baseline, compile_distributed):
        with pytest.raises(TranspilerError, match="resolves to a negative duration"):
            compile_circuit(source, config, seed=0)


@pytest.mark.parametrize("owner", ["delay", "box"])
@pytest.mark.parametrize("nested", [False, True])
def test_compilation_rejects_duration_with_an_exact_zero_divisor(
    owner: str, nested: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    duration = expr.div(Duration.ns(4), expr.sub(1.0, 1.0))
    source = QuantumCircuit(2)

    def add_timing() -> None:
        if owner == "box":
            with source.box(duration=duration, unit="expr"):
                source.cx(0, 1)
        else:
            source.delay(duration, 0)
            source.cx(0, 1)

    if nested:
        with source.box(duration=20, unit="ns"):
            add_timing()
    else:
        add_timing()
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    for compile_circuit in (map_and_transpile, transpile_baseline, compile_distributed):
        with pytest.raises(TranspilerError, match=f"{owner} .*exact zero divisor"):
            compile_circuit(source, config, seed=0)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("form", ["literal", "grouped", "mixed"])
def test_compilation_and_loading_reject_zero_duration_divisors_in_ratios(
    tmp_path: Path, nested: bool, form: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError
    from typer import BadParameter

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    ticks, wall = Duration.dt(2), Duration.ns(3)
    if form == "literal":
        divisor = Duration.dt(0)
        written = "0dt"
    elif form == "grouped":
        divisor = expr.add(expr.sub(ticks, ticks), expr.sub(wall, wall))
        written = "(2dt - 2dt) + (3ns - 3ns)"
    else:
        divisor = expr.sub(expr.sub(expr.add(ticks, wall), ticks), wall)
        written = "2dt + 3ns - 2dt - 3ns"
    duration = expr.mul(Duration.ns(4), expr.div(Duration.ns(1), divisor))
    source = QuantumCircuit(3)
    if nested:
        with source.box():
            source.delay(duration, 0)
            source.cx(0, 2)
    else:
        source.delay(duration, 0)
        source.cx(0, 2)
    config = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=3, comm_qubits_per_qpu=0, intra_topology="line"
    )
    for compile_circuit in (map_and_transpile, transpile_baseline, compile_distributed):
        with pytest.raises(TranspilerError, match="exact zero divisor"):
            compile_circuit(source, config, seed=0)

    statements = f"delay[4ns * (1ns / ({written}))] q[0]; cx q[0], q[2];"
    if nested:
        statements = f"box {{ {statements} }}"
    path = tmp_path / "invalid_ratio.qasm"
    path.write_text(
        f'OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; {statements}',
        encoding="utf-8",
    )
    with pytest.raises(BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_compilation_recovers_a_nonzero_duration_divisor_that_rounds_to_zero() -> None:
    from fractions import Fraction
    from math import ulp

    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline
    from quport.schedule import _constant_duration_value

    tiny = Duration.ns(ulp(0.0))
    duration = expr.mul(tiny, expr.div(Duration.ns(1), tiny))
    assert _constant_duration_value(duration) == (Fraction(1, 10**9), None, "s")
    source = QuantumCircuit(2)
    source.delay(duration, 0)
    source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        delay = mapped.data[0].operation
        assert isinstance(delay, Delay) and delay.duration == duration
        assert "delay[1.0ns]" in qasm3_text(mapped)


def test_compilation_retains_an_unresolved_duration_ratio_in_a_box() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.pipeline import transpile_baseline

    divisor = expr.sub(Duration.dt(2), Duration.ns(3))
    duration = expr.mul(Duration.ns(4), expr.div(Duration.ns(1), divisor))
    source = QuantumCircuit(2)
    with source.box():
        source.delay(duration, 0)
        source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    mapped = transpile_baseline(source, config, seed=0).mapped_circuit
    box = mapped.data[0].operation
    assert isinstance(box, BoxOp)
    delay = box.body.data[0].operation
    assert isinstance(delay, Delay) and (delay.duration, delay.unit) == (
        duration,
        "expr",
    )


@pytest.mark.parametrize("operator", ["and", "or"])
@pytest.mark.parametrize("short_circuits", [False, True])
@pytest.mark.parametrize("divisor_unit", ["dt", "ns"])
def test_duration_ratio_validation_follows_constant_boolean_branches(
    tmp_path: Path, operator: str, short_circuits: bool, divisor_unit: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr, types
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    left = operator == "or" if short_circuits else operator == "and"
    logical = expr.logic_and if operator == "and" else expr.logic_or
    zero = Duration.dt(0) if divisor_unit == "dt" else Duration.ns(0)
    right = expr.greater(expr.div(Duration.ns(1), zero), 0.0)
    duration = expr.mul(Duration.ns(3), expr.cast(logical(left, right), types.Float()))
    source = QuantumCircuit(2)
    with source.box():
        source.delay(duration, 0)
        source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    if not short_circuits:
        with pytest.raises(TranspilerError, match="exact zero divisor"):
            transpile_baseline(source, config, seed=0)
        return

    mapped = transpile_baseline(source, config, seed=0).mapped_circuit
    destination = tmp_path / "short_circuit_duration.qasm"
    destination.write_text(qasm3_text(mapped), encoding="utf-8")

    def wait(circuit: QuantumCircuit) -> Delay:
        box = circuit.data[0].operation
        assert isinstance(box, BoxOp)
        delay = box.body.data[0].operation
        assert isinstance(delay, Delay)
        return delay

    assert wait(mapped).duration == duration
    reloaded = wait(_load_qasm_circuit(destination))
    assert (reloaded.duration, reloaded.unit) == (0 if operator == "and" else 3, "ns")


@pytest.mark.parametrize("operator", ["and", "or"])
def test_compilation_and_scheduling_evaluate_short_circuited_duration_logic(
    tmp_path: Path, operator: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr, types

    from quport.architecture import MultiQPUArchitecture
    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline
    from quport.schedule import estimate_parallel_makespan

    rhs = expr.greater(expr.div(Duration.ns(1), Duration.dt(0)), 0.0)
    condition = (
        expr.logic_and(False, rhs) if operator == "and" else expr.logic_or(True, rhs)
    )
    duration = expr.mul(Duration.ns(3), expr.cast(condition, types.Float()))
    source = QuantumCircuit(2)
    source.delay(duration, 0)
    source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    arch = MultiQPUArchitecture(config)
    model = LatencyModel(oneq=7.0, twoq=11.0)
    expected = 11.0 if operator == "and" else 18.0
    destination = tmp_path / "boolean_duration.qasm"
    for circuit in (
        source,
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        delay = circuit.data[0].operation
        assert isinstance(delay, Delay) and delay.duration == duration
        assert estimate_parallel_makespan(circuit, arch, model).makespan == expected
        destination.write_text(qasm3_text(circuit), encoding="utf-8")
        reloaded = _load_qasm_circuit(destination)
        assert estimate_parallel_makespan(reloaded, arch, model).makespan == expected


@pytest.mark.parametrize("operator", ["bit_and", "bit_or", "unresolved_logical_and"])
def test_duration_divisor_validation_checks_potentially_evaluated_operands(
    operator: str,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr, types
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2)
    rhs = expr.greater(expr.div(Duration.ns(1), Duration.dt(0)), 0.0)
    if operator == "bit_and":
        condition = expr.bit_and(False, rhs)
    elif operator == "bit_or":
        condition = expr.bit_or(True, rhs)
    else:
        gap = source.add_stretch("gap")
        condition = expr.logic_and(expr.less(gap, Duration.ns(1)), rhs)
    duration = expr.mul(Duration.ns(3), expr.cast(condition, types.Float()))
    with source.box():
        source.delay(duration, 0)
        source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    with pytest.raises(TranspilerError, match="exact zero divisor"):
        transpile_baseline(source, config, seed=0)


@pytest.mark.parametrize(
    ("shape", "unit", "factor", "reciprocal"),
    [
        ("root", "ns", 1, False),
        ("root", "dt", 1, False),
        ("nested_delay", "ns", 3, False),
        ("nested_delay", "dt", 3, False),
        ("box_duration", "dt", 1, False),
        ("box_duration", "ns", 3, True),
    ],
)
def test_compilation_round_trips_duration_with_a_divisor_that_rounds_to_zero(
    tmp_path: Path, shape: str, unit: str, factor: int, reciprocal: bool
) -> None:
    from fractions import Fraction

    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline
    from quport.schedule import _DURATION_SI_DIVISORS, _constant_duration_value

    large = float(2**53)
    divisor = expr.sub(expr.add(large, 1.0), large)
    assert _constant_duration_value(divisor) == (1, 0, None)
    if reciprocal:
        divisor = expr.div(divisor, float(factor))
    elif factor != 1:
        divisor = expr.mul(divisor, float(factor))
    magnitude = Fraction(4 * factor) if reciprocal else Fraction(4, factor)
    exact, clock = (magnitude, "dt") if unit == "dt" else (magnitude / 10**9, "s")
    duration = expr.div(Duration.ns(4) if unit == "ns" else Duration.dt(4), divisor)
    assert _constant_duration_value(duration) == (exact, None, clock)
    source = QuantumCircuit(2)
    if shape == "box_duration":
        with source.box(duration=duration, unit="expr"):
            source.cx(0, 1)
    elif shape == "nested_delay":
        with source.box(duration=20, unit=unit):
            source.delay(duration, 0)
            source.cx(0, 1)
    else:
        source.delay(duration, 0)
        source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)

    def timing(circuit: QuantumCircuit) -> BoxOp | Delay:
        operation = circuit.data[0].operation
        if shape != "root":
            assert isinstance(operation, BoxOp)
            if shape == "box_duration":
                return operation
            operation = operation.body.data[0].operation
        assert isinstance(operation, Delay)
        return operation

    destination = tmp_path / "recovered_duration.qasm"
    for mapped in (
        source,
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        assert timing(mapped).duration == duration
        destination.write_text(qasm3_text(mapped), encoding="utf-8")
        reloaded = timing(_load_qasm_circuit(destination))
        if isinstance(reloaded.duration, expr.Expr):
            proof = _constant_duration_value(reloaded.duration)
            assert proof is not None and proof[1] is not None
            assert (proof[0], proof[2]) == (exact, clock)
        elif clock == "dt":
            assert (reloaded.duration, reloaded.unit) == (exact, "dt")
        else:
            assert (
                Fraction(reloaded.duration) / _DURATION_SI_DIVISORS[reloaded.unit]
                == exact
            )


def test_compilation_treats_recovered_exact_zero_duration_as_neutral() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline
    from quport.schedule import _is_zero_delay

    high = float(2**53)
    recovered_zero = expr.div(Duration.dt(0), expr.sub(expr.add(high, 1.0), high))
    source = QuantumCircuit(2)
    source.delay(3, 0, unit="ns")
    source.delay(recovered_zero, 0)
    source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        waits = [
            item.operation for item in mapped.data if isinstance(item.operation, Delay)
        ]
        assert len(waits) == 2
        assert (waits[0].duration, waits[0].unit) == (3e-9, "s")
        assert waits[1].duration == recovered_zero
        assert _is_zero_delay(waits[1])


@pytest.mark.parametrize("zero_divisor", [False, True])
def test_stretch_duration_division_is_validated_in_compilation_and_reload(
    tmp_path: Path, zero_divisor: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError
    from typer import BadParameter

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2)
    gap = source.add_stretch("gap")
    divisor = expr.sub(1.0 if zero_divisor else 2.0, 1.0)
    with source.box(duration=20, unit="ns"):
        source.delay(expr.div(gap, divisor), 0)
        source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    destination = tmp_path / "stretched_delay.qasm"
    destination.write_text(qasm3_text(source), encoding="utf-8")
    if zero_divisor:
        with pytest.raises(BadParameter, match="Unable to parse OpenQASM 3"):
            _load_qasm_circuit(destination)
        for compile_circuit in (
            map_and_transpile,
            transpile_baseline,
            compile_distributed,
        ):
            with pytest.raises(TranspilerError, match="exact zero divisor"):
                compile_circuit(source, config, seed=0)
        return

    reloaded = _load_qasm_circuit(destination)
    (reloaded_gap,) = reloaded.iter_declared_stretches()
    for circuit in (
        reloaded,
        transpile_baseline(reloaded, config, seed=0).mapped_circuit,
        map_and_transpile(reloaded, config, seed=0).mapped_circuit,
    ):
        box = circuit.data[0].operation
        assert isinstance(box, BoxOp)
        delay = box.body.data[0].operation
        assert isinstance(delay, Delay)
        assert delay.duration == expr.div(reloaded_gap, divisor)


@pytest.mark.parametrize("as_expression", [False, True])
@pytest.mark.parametrize("negative", [False, True])
def test_compilation_validates_the_duration_of_a_nested_box(
    tmp_path: Path, negative: bool, as_expression: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    value = -1 if negative else 6
    duration = (
        expr.sub(Duration.ns(value + 3), Duration.ns(3)) if as_expression else value
    )
    unit = "expr" if as_expression else "ns"
    source = QuantumCircuit(2)
    with source.box(duration=20, unit="ns"):
        with source.box(duration=duration, unit=unit, label="timed scope"):
            source.delay(2, 0, unit="dt")
            source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
    )
    if negative:
        for compile_circuit in (
            map_and_transpile,
            transpile_baseline,
            compile_distributed,
        ):
            with pytest.raises(TranspilerError, match="box .*negative duration"):
                compile_circuit(source, config, seed=0)
        return

    destination = tmp_path / "timed_box.qasm"
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        outer = mapped.data[0].operation
        assert isinstance(outer, BoxOp)
        inner = outer.body.data[0].operation
        assert isinstance(inner, BoxOp)
        assert (inner.duration, inner.unit, inner.label) == (
            duration,
            unit,
            "timed scope",
        )
        destination.write_text(qasm3_text(mapped), encoding="utf-8")
        reloaded = (
            _load_qasm_circuit(destination).data[0].operation.body.data[0].operation
        )
        assert isinstance(reloaded, BoxOp)
        assert (reloaded.duration, reloaded.unit) == (6, "ns")
        delay = reloaded.body.data[0].operation
        assert isinstance(delay, Delay) and (delay.duration, delay.unit) == (2, "dt")


def test_compilation_keeps_independent_clocks_in_separate_timing_scopes() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline
    from quport.schedule import _constant_duration_value

    cancelled = expr.sub(Duration.dt(2), Duration.dt(2))
    wall = expr.add(Duration.ns(3), cancelled)
    assert _constant_duration_value(cancelled) == (0, 0, "dt")
    source = QuantumCircuit(2)
    source.delay(2, 0, unit="dt")
    with source.box(duration=10, unit="ns"):
        source.delay(wall, 0)
        source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=3,
    )
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        outer, box = [item.operation for item in mapped.data]
        assert isinstance(outer, Delay) and (outer.duration, outer.unit) == (2, "dt")
        assert isinstance(box, BoxOp) and (box.duration, box.unit) == (10, "ns")
        (inner,) = [
            item.operation
            for item in box.body.data
            if isinstance(item.operation, Delay)
        ]
        assert (inner.duration, inner.unit) == (wall, "expr")


@pytest.mark.parametrize(
    "case", ["literal", "mixed_expression", "recovered", "recovered_uint"]
)
def test_routing_unifies_active_clocks_with_a_calibrated_target(
    case: str,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr, types
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler import Target

    from quport.distributed import _route_keeping_order

    source = QuantumCircuit(2)
    source.delay(2, 0, unit="dt")
    clock = 1e-9
    wall_ticks = 3
    if case == "mixed_expression":
        source.delay(expr.add(Duration.dt(2), Duration.ns(3)), 0)
        wall_ticks = 5
    elif case == "recovered":
        large = float(2**53)
        divisor = expr.sub(expr.add(large, 1.0), large)
        source.delay(expr.div(Duration.ns(3), divisor), 0)
    elif case == "recovered_uint":
        large = float(2**56)
        divisor = expr.sub(expr.add(large, 3.0), large)
        numerator = expr.mul(Duration.ns(1), expr.add(expr.Value(2, types.Uint(8)), 2))
        source.delay(expr.div(numerator, divisor), 0)
        clock = 4e-9 / 3
        wall_ticks = 1
    else:
        source.delay(3, 0, unit="ns")
    source.cx(0, 1)
    target = Target(num_qubits=2, dt=clock)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    mapped = _route_keeping_order(
        source, target=target, optimization_level=0, seed_transpiler=0
    )
    assert [
        (item.operation.duration, item.operation.unit)
        for item in mapped.data
        if isinstance(item.operation, Delay)
    ] == [(2, "dt"), (wall_ticks, "dt")]


@pytest.mark.parametrize(
    "case", ["mixed_clocks", "recovered", "box", "delay", "zero_divisor"]
)
def test_calibrated_routing_validates_exact_durations_in_a_box(
    tmp_path: Path, case: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler import Target
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.cli import _load_qasm_circuit
    from quport.distributed import _route_keeping_order, qasm3_text

    negative = expr.sub(Duration.ns(2), Duration.ns(3))
    large = float(2**53)
    divisor = expr.sub(expr.add(large, 1.0), large)
    box_duration = expr.sub(Duration.dt(5), Duration.ns(3))
    if case == "box":
        box_duration = negative
    elif case == "recovered":
        box_duration = expr.div(Duration.dt(5), divisor)
    source = QuantumCircuit(2)
    with source.box(duration=box_duration, unit="expr"):
        if case == "delay":
            source.delay(negative, 0)
        elif case == "zero_divisor":
            source.delay(expr.div(Duration.ns(1), 0.0), 0)
        elif case == "recovered":
            source.delay(expr.div(Duration.ns(3), divisor), 0)
        else:
            source.delay(1, 0, unit="dt")
        source.cx(0, 1)
    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(BoxOp, name="box")
    if case in {"box", "delay", "zero_divisor"}:
        diagnostic = (
            "exact zero divisor" if case == "zero_divisor" else "negative duration"
        )
        with pytest.raises(TranspilerError, match=diagnostic):
            _route_keeping_order(
                source, target=target, optimization_level=0, seed_transpiler=0
            )
        return

    mapped = _route_keeping_order(
        source, target=target, optimization_level=0, seed_transpiler=0
    )
    destination = tmp_path / "calibrated_box.qasm"
    destination.write_text(qasm3_text(mapped), encoding="utf-8")
    result = _load_qasm_circuit(destination).data[0].operation
    assert isinstance(result, BoxOp)
    delay = result.body.data[0].operation
    assert isinstance(delay, Delay)
    if case == "recovered":
        assert (result.duration, result.unit) == (5, "dt")
        assert (delay.duration, delay.unit) == (3, "ns")
    else:
        assert result.duration == box_duration
        assert (delay.duration, delay.unit) == (1, "dt")


@pytest.mark.parametrize("scope", ["root_delay", "nested_delay", "box_duration"])
@pytest.mark.parametrize(
    ("case", "ticks"),
    [
        ("negative_sub", -1),
        ("negative_add", -1),
        ("negative_grouped", -1),
        ("negative_scaled", -2),
        ("zero", 0),
        ("grouped_zero", 0),
        ("positive", 1),
        ("grouped_positive", 5),
    ],
)
def test_calibrated_routing_checks_the_sign_of_mixed_clock_durations(
    scope: str, case: str, ticks: int
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler import Target
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.distributed import _route_keeping_order

    if case == "zero":
        duration = expr.sub(Duration.ns(1), Duration.dt(1))
    elif case == "negative_add":
        duration = expr.add(Duration.dt(2), Duration.ns(-3))
    elif case == "negative_scaled":
        duration = expr.mul(expr.sub(Duration.dt(2), Duration.ns(3)), 2.0)
    elif case == "grouped_zero":
        duration = expr.add(Duration.dt(1), expr.sub(Duration.ns(1), Duration.ns(2)))
    elif case in {"negative_grouped", "grouped_positive"}:
        left, right = (1, 4) if case == "negative_grouped" else (4, 1)
        duration = expr.add(
            Duration.dt(2), expr.sub(Duration.ns(left), Duration.ns(right))
        )
    else:
        duration = expr.sub(
            Duration.dt(2), Duration.ns(3 if case == "negative_sub" else 1)
        )
    circuit = QuantumCircuit(2)
    if scope == "box_duration":
        with circuit.box(duration=duration, unit="expr"):
            circuit.cx(0, 1)
    elif scope == "nested_delay":
        with circuit.box():
            circuit.delay(duration, 0)
            circuit.cx(0, 1)
    else:
        circuit.delay(duration, 0)
        circuit.cx(0, 1)
    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(BoxOp, name="box")
    if ticks < 0:
        with pytest.raises(TranspilerError, match="resolves to a negative duration"):
            _route_keeping_order(
                circuit, target=target, optimization_level=0, seed_transpiler=0
            )
        return

    routed = _route_keeping_order(
        circuit, target=target, optimization_level=0, seed_transpiler=0
    )
    timed = routed.data[0].operation
    if scope == "root_delay":
        assert isinstance(timed, Delay)
        assert (timed.duration, timed.unit) == (ticks, "dt")
    else:
        assert isinstance(timed, BoxOp)
        if scope == "nested_delay":
            timed = timed.body.data[0].operation
            assert isinstance(timed, Delay)
        assert (timed.duration, timed.unit) == (duration, "expr")


@pytest.mark.parametrize("scope", ["root_delay", "nested_delay", "box_duration"])
@pytest.mark.parametrize(
    "case", ["rounded_divisor", "calibrated_zero", "rounded_negative"]
)
def test_calibrated_routing_recovers_mixed_clock_rounding(
    scope: str, case: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler import Target
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.distributed import _route_keeping_order

    half = Duration.s(0.5)
    if case == "rounded_negative":
        large, tick = Duration.s(2.0**60), Duration.dt(3)
        duration = expr.sub(expr.sub(expr.add(large, tick), large), tick)
        expected = 0
    else:
        large_ticks = Duration.dt(2**53)
        divisor = (
            expr.sub(Duration.s(1), Duration.dt(1))
            if case == "calibrated_zero"
            else expr.sub(expr.add(large_ticks, half), large_ticks)
        )
        duration = expr.mul(Duration.dt(4), expr.div(half, divisor))
        expected = 4

    circuit = QuantumCircuit(2)
    if scope == "box_duration":
        with circuit.box(duration=duration, unit="expr"):
            circuit.cx(0, 1)
    elif scope == "nested_delay":
        with circuit.box():
            circuit.delay(duration, 0)
            circuit.cx(0, 1)
    else:
        circuit.delay(duration, 0)
        circuit.cx(0, 1)
    target = Target(num_qubits=2, dt=1.0)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(BoxOp, name="box")
    if case == "calibrated_zero":
        with pytest.raises(TranspilerError, match="exact zero divisor"):
            _route_keeping_order(
                circuit, target=target, optimization_level=0, seed_transpiler=0
            )
        return

    result = _route_keeping_order(
        circuit, target=target, optimization_level=0, seed_transpiler=0
    )
    operation = result.data[0].operation
    if scope == "nested_delay":
        operation = operation.blocks[0].data[0].operation
    assert (operation.duration, operation.unit) == (expected, "dt")


@pytest.mark.parametrize("scope", ["root_delay", "nested_delay", "box_duration"])
@pytest.mark.parametrize(
    ("case", "expected"),
    [("uint", 6), ("boolean", 3), ("mixed_uint", 9), ("above_half_tick", 1)],
)
def test_calibrated_routing_converts_typed_durations(
    scope: str, case: str, expected: int
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration, Parameter
    from qiskit.circuit.classical import expr, types
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler import Target

    from quport.distributed import _route_keeping_order

    uint = expr.Value(3, types.Uint(8))
    predicate = expr.cast(expr.logic_not(expr.equal(1, 2)), types.Float())
    # The exact extra time is positive even though it rounds away in binary64.
    above_half = expr.add(expr.div(Duration.dt(1), 2.0), Duration.s(1e-30))
    duration = {
        "uint": expr.mul(Duration.ns(2), uint),
        "boolean": expr.mul(Duration.ns(3), predicate),
        "mixed_uint": expr.mul(expr.add(Duration.ns(2), Duration.dt(1)), uint),
        "above_half_tick": expr.mul(above_half, expr.Value(1, types.Uint(8))),
    }[case]

    circuit = QuantumCircuit(2)
    if scope == "box_duration":
        with circuit.box(duration=duration, unit="expr"):
            circuit.cx(0, 1)
    elif scope == "nested_delay":
        with circuit.box():
            circuit.delay(duration, 0)
            circuit.cx(0, 1)
    else:
        circuit.delay(duration, 0)
        circuit.cx(0, 1)
    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(BoxOp, name="box")

    result = _route_keeping_order(
        circuit, target=target, optimization_level=0, seed_transpiler=0
    )
    operation = result.data[0].operation
    if scope == "nested_delay":
        operation = operation.blocks[0].data[0].operation
    assert (operation.duration, operation.unit) == (expected, "dt")


@pytest.mark.parametrize(
    ("case", "expected"),
    [("cancellation", 3), ("above_half", 1), ("below_half", 1), ("ns", 1), ("s", 1)],
)
def test_calibrated_routing_rounds_outer_delays_from_their_exact_duration(
    case: str, expected: int
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.transpiler import Target

    from quport.distributed import _route_keeping_order

    circuit = QuantumCircuit(1)
    if case in {"ns", "s"}:
        circuit.delay(1.5 if case == "ns" else 1.5e-9, 0, unit=case)
        clock = 1e-9
    else:
        large = Duration.s(2.0**60)
        correction = Duration.s(1e-30)
        duration = {
            "cancellation": expr.sub(expr.add(large, Duration.dt(3)), large),
            "above_half": expr.add(expr.div(Duration.dt(1), 2.0), correction),
            "below_half": expr.sub(expr.div(Duration.dt(3), 2.0), correction),
        }[case]
        circuit.delay(duration, 0)
        clock = 1.0

    target = Target(num_qubits=1, dt=clock)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    mapped = _route_keeping_order(circuit, target=target, optimization_level=0)
    delay = mapped.data[0].operation
    assert (delay.duration, delay.unit) == (expected, "dt")


@pytest.mark.parametrize(("extra", "clock"), [(0, 1.0), (1, 1.0), (0, 0.35)])
def test_calibrated_routing_recovers_negative_rounding_residue(
    extra: int, clock: float
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler import Target

    from quport.distributed import _route_keeping_order

    large, small = (
        (Duration.s(2.0**60), Duration.s(3))
        if clock == 1.0
        else (Duration.s(2.0**52), Duration.s(1))
    )
    cancelled = expr.sub(expr.sub(expr.add(large, small), large), small)
    duration = expr.add(cancelled, Duration.s(extra))
    source = QuantumCircuit(2)
    source.delay(duration, 0)
    source.cx(0, 1)
    target = Target(num_qubits=2, dt=clock)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})

    result = _route_keeping_order(
        source, target=target, optimization_level=0, seed_transpiler=0
    )
    operation = result.data[0].operation
    assert (operation.duration, operation.unit) == (extra, "dt")


@pytest.mark.parametrize("unit", ["dt", "s"])
@pytest.mark.parametrize(("direction", "ticks"), [(-1, 0), (0, 0), (1, 1)])
def test_calibrated_routing_rounds_recovered_delays_once(
    unit: str, direction: int, ticks: int
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler import Target

    from quport.distributed import _route_keeping_order

    large = float(2**53)
    divisor = expr.sub(expr.add(large, 1.0), large)
    tick = Duration.dt(1) if unit == "dt" else Duration.s(0.25)
    half = expr.div(tick, expr.mul(2.0, divisor))
    offset = expr.div(tick, float(2**54))
    if direction < 0:
        duration = expr.sub(half, offset)
    elif direction > 0:
        duration = expr.add(half, offset)
    else:
        duration = half
    source = QuantumCircuit(2)
    source.delay(duration, 0)
    source.cx(0, 1)
    target = Target(num_qubits=2, dt=0.25)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})

    result = _route_keeping_order(
        source, target=target, optimization_level=0, seed_transpiler=0
    )
    operation = result.data[0].operation
    assert (operation.duration, operation.unit) == (ticks, "dt")


def test_uncalibrated_compilation_preserves_negative_rounding_residue(
    tmp_path: Path,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline
    from quport.schedule import _constant_duration_value

    large, small = Duration.s(2.0**60), Duration.s(3)
    duration = expr.sub(expr.sub(expr.add(large, small), large), small)
    source = QuantumCircuit(2)
    source.delay(duration, 0)
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
    )
    for circuit in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        operation = circuit.data[0].operation
        assert isinstance(operation, Delay) and operation.duration == duration
        path = tmp_path / "negative_residue.qasm"
        path.write_text(qasm3_text(circuit), encoding="utf-8")
        restored = _load_qasm_circuit(path).data[0].operation
        assert _constant_duration_value(restored.duration) == (0, -3.0, "s")


@pytest.mark.parametrize(
    ("case", "literal"),
    [
        ("wall_plus_zero_ticks", "3.0ns"),
        ("ticks_minus_zero_wall", "4dt"),
        ("zero_ticks_plus_wall", "3.0ns"),
        ("scaled_cancellation", "6.0ns"),
        ("two_zeros", "0dt"),
        ("odd_ticks", "9007199254740993dt"),
    ],
)
def test_compilation_preserves_delay_expressions_with_a_neutral_clock(
    tmp_path: Path, case: str, literal: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline
    from quport.schedule import _is_zero_delay

    odd_ticks = 2**53 + 1
    expressions = {
        "wall_plus_zero_ticks": expr.add(Duration.ns(3), Duration.dt(0)),
        "ticks_minus_zero_wall": expr.sub(Duration.dt(4), Duration.ns(0)),
        "zero_ticks_plus_wall": expr.add(Duration.dt(0), Duration.ns(3)),
        "scaled_cancellation": expr.mul(
            expr.add(Duration.ns(3), expr.sub(Duration.dt(2), Duration.dt(2))), 2
        ),
        "two_zeros": expr.add(Duration.dt(0), Duration.ns(0)),
        "odd_ticks": expr.add(Duration.dt(odd_ticks), Duration.ns(0)),
    }
    duration = expressions[case]
    delay = Delay(duration)
    delay.label = "neutral duration"
    source = QuantumCircuit(2)
    source.append(delay, [0])
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=3,
    )
    destination = tmp_path / "routed.qasm"
    assert _is_zero_delay(delay) == (case == "two_zeros")
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        (routed,) = [
            item.operation for item in mapped.data if isinstance(item.operation, Delay)
        ]
        expected = (odd_ticks, "dt") if case == "odd_ticks" else (duration, "expr")
        assert (routed.duration, routed.unit, routed.label) == (*expected, delay.label)
        assert _is_zero_delay(routed) == (case == "two_zeros")
        exported = qasm3_text(mapped)
        assert f"delay[{literal}]" in exported
        destination.write_text(exported, encoding="utf-8")
        (reloaded,) = [
            item.operation
            for item in _load_qasm_circuit(destination).data
            if isinstance(item.operation, Delay)
        ]
        assert _is_zero_delay(reloaded) == (case == "two_zeros")


def test_compilation_still_rejects_a_mixed_delay_with_a_rounded_away_term() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.pipeline import _translate_to_basis
    from quport.schedule import _constant_duration_value

    positive = expr.sub(Duration.ns(5e-324), Duration.ns(0))
    proof = _constant_duration_value(positive)
    assert proof is not None and proof[0] > 0 and proof[1] == 0
    circuit = QuantumCircuit(1)
    circuit.delay(expr.add(Duration.dt(1), positive), 0)
    with pytest.raises(TranspilerError, match="SI units and dt unit must not be mixed"):
        _translate_to_basis(circuit, ("u", "cx"), seed=0)


@pytest.mark.parametrize("optimization_level", [0, 3])
def test_compilation_keeps_si_delay_expression_through_cancellation(
    tmp_path: Path, optimization_level: int
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline
    from quport.schedule import _constant_duration_value

    large = Duration.s(2**53)
    duration = expr.sub(expr.add(large, Duration.s(3)), large)
    delay = Delay(duration)
    delay.label = "three seconds"
    source = QuantumCircuit(2)
    source.append(delay, [1])
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=optimization_level,
    )
    assert _constant_duration_value(duration) == (3, 4, "s")
    destination = tmp_path / "timing.qasm"
    for circuit in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        (item,) = [item for item in circuit.data if isinstance(item.operation, Delay)]
        assert (item.operation.duration, item.operation.unit, item.operation.label) == (
            duration,
            "expr",
            delay.label,
        )
        assert (
            circuit.find_bit(item.qubits[0]).index
            == circuit.layout.final_index_layout()[1]
        )
        output = qasm3_text(circuit)
        assert "delay[3000000000.0ns]" in output
        destination.write_text(output, encoding="utf-8")
        (reloaded,) = [
            item.operation
            for item in _load_qasm_circuit(destination).data
            if isinstance(item.operation, Delay)
        ]
        assert (reloaded.duration, reloaded.unit) == (3e9, "ns")


@pytest.mark.parametrize("nested_box", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_compilation_preserves_exact_duration_after_binary64_overflow(
    tmp_path: Path, nested_box: bool, cancel: bool
) -> None:
    from fractions import Fraction

    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration
    from qiskit.circuit.classical import expr
    from qiskit.qasm3.exceptions import QASM3ExporterError

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline
    from quport.schedule import _constant_duration_value

    large = Duration.s(1e308)
    total = expr.add(large, large)
    duration = expr.sub(total, large) if cancel else total
    exact = Fraction(1e308) * (1 if cancel else 2)
    assert _constant_duration_value(duration) == (exact, None, "s")
    source = QuantumCircuit(2)
    if nested_box:
        with source.box():
            with source.box(duration=duration, unit="expr"):
                source.cx(0, 1)
    else:
        source.delay(duration, 0)
        source.cx(0, 1)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)

    def timed(circuit: QuantumCircuit) -> BoxOp | Delay:
        operation = circuit.data[0].operation
        if nested_box:
            assert isinstance(operation, BoxOp)
            inner = operation.body.data[0].operation
            assert isinstance(inner, BoxOp)
            return inner
        assert isinstance(operation, Delay)
        return operation

    destination = tmp_path / "wide_duration.qasm"
    for circuit in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        assert timed(circuit).duration == duration
        if not cancel:
            with pytest.raises(
                QASM3ExporterError, match="cannot represent the exact duration"
            ):
                qasm3_text(circuit)
            continue
        destination.write_text(qasm3_text(circuit), encoding="utf-8")
        reloaded = timed(_load_qasm_circuit(destination))
        assert (reloaded.duration, reloaded.unit) == (1e308, "s")


@pytest.mark.parametrize("with_neutral_offset", [False, True])
def test_compilation_exports_scoped_box_duration_without_explicit_unit(
    tmp_path: Path, with_neutral_offset: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Duration
    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2)
    gap = source.add_stretch("gap")
    offset = expr.add(Duration.ns(8), Duration.dt(0))
    duration = expr.add(gap, offset) if with_neutral_offset else gap
    with source.box(duration=duration, unit=None, label="timed scope"):
        source.delay(expr.add(Duration.ns(3), Duration.dt(0)), 1)
        source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=3,
    )
    destination = tmp_path / "box_timing.qasm"
    for circuit in (
        source,
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
    ):
        (box,) = [
            item.operation for item in circuit.data if isinstance(item.operation, BoxOp)
        ]
        assert (box.duration, box.label) == (duration, "timed scope")
        output = qasm3_text(circuit)
        assert "delay[3.0ns]" in output
        destination.write_text(output, encoding="utf-8")
        loaded = _load_qasm_circuit(destination)
        (declared_gap,) = loaded.iter_declared_stretches()
        (reloaded,) = [
            item.operation for item in loaded.data if isinstance(item.operation, BoxOp)
        ]
        expected = (
            expr.add(declared_gap, offset) if with_neutral_offset else declared_gap
        )
        assert (reloaded.duration, reloaded.unit) == (expected, "expr")
        assert qasm3_text(loaded) == output


@pytest.mark.parametrize("optimization_level", [0, 3])
@pytest.mark.parametrize("active_unit", ["dt", "ns"])
@pytest.mark.parametrize("stretch_first", [False, True])
def test_mixed_zero_units_do_not_depend_on_stretch_position(
    optimization_level: int, active_unit: str, stretch_first: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2)
    gap = source.add_stretch("gap")
    stretched = Delay(expr.add(gap, Duration.dt(2)))
    active = Delay(3, unit=active_unit)
    zero = Delay(0, unit="ns" if active_unit == "dt" else "dt")
    zero.label = "idle reference"
    delays = (stretched, active, zero) if stretch_first else (active, zero, stretched)
    for delay in delays:
        source.append(delay, [0])
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=optimization_level,
    )
    for compile_circuit in (map_and_transpile, transpile_baseline):
        mapped = compile_circuit(source, config, seed=0).mapped_circuit
        assert tuple(mapped.iter_declared_stretches()) == (gap,)
        emitted = [item for item in mapped.data if isinstance(item.operation, Delay)]
        assert [(item.operation.duration, item.operation.unit) for item in emitted] == [
            (delay.duration, delay.unit) for delay in delays
        ]
        assert (
            next(
                item.operation.label for item in emitted if item.operation.duration == 0
            )
            == zero.label
        )
        assert {mapped.find_bit(item.qubits[0]).index for item in emitted} == {
            mapped.layout.final_index_layout()[0]
        }
        assert not mapped.parameters


@pytest.mark.parametrize("optimization_level", [0, 3])
@pytest.mark.parametrize("in_scope", [False, True])
def test_compilation_preserves_delays_that_lose_precision_in_seconds(
    optimization_level: int, in_scope: bool
) -> None:
    from math import ulp

    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2, 1)
    user_parameter = Parameter("_quport_delay0")
    source.rx(user_parameter, 0)
    authored = [
        Delay(ulp(0.0), unit="ns"),
        Delay(1e-312, unit="ns"),
        Delay(expr.add(Duration.ns(1e-320), Duration.ns(2e-320))),
    ]
    for index, delay in enumerate(authored):
        delay.label = f"pause {index}"
    if in_scope:
        branch = QuantumCircuit(1, 1)
        for delay in authored:
            branch.append(delay, [0])
        source.if_test((source.clbits[0], True), branch, [1], source.clbits)
    else:
        for delay in authored:
            source.append(delay, [1])
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=optimization_level,
    )
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        assert tuple(mapped.parameters) == (user_parameter,)
        if in_scope:
            parent = next(
                item for item in mapped.data if item.operation.name == "if_else"
            )
            (scope,) = parent.operation.blocks
            outer_wires = parent.qubits
        else:
            scope = mapped
            outer_wires = mapped.qubits
        delays = [item for item in scope.data if isinstance(item.operation, Delay)]
        assert len(delays) == len(authored)
        for expected, item in zip(authored, delays, strict=True):
            assert item.operation.duration == expected.duration
            assert item.operation.unit == expected.unit
            assert item.operation.label == expected.label
            physical = outer_wires[scope.find_bit(item.qubits[0]).index]
            assert (
                mapped.find_bit(physical).index == mapped.layout.final_index_layout()[1]
            )
        exported = qasm3_text(mapped)
        assert "delay[5e-324ns]" in exported
        assert "delay[1e-312ns]" in exported


@pytest.mark.parametrize("optimization_level", [0, 3])
def test_compilation_preserves_exact_integer_delay_expressions(
    optimization_level: int,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2)
    odd_ticks = 2**53 + 1
    delay = Delay(expr.add(Duration.dt(2**53), Duration.dt(1)))
    delay.label = "exact tick count"
    source.append(delay, [0])
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=optimization_level,
    )
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        (item,) = [item for item in mapped.data if isinstance(item.operation, Delay)]
        assert (item.operation.duration, item.operation.unit) == (odd_ticks, "dt")
        assert item.operation.label == delay.label
        assert f"delay[{odd_ticks}dt]" in qasm3_text(mapped)
        assert not mapped.parameters


@pytest.mark.parametrize("kind", ["wide_ticks", "subnormal_si", "cancelled_si"])
@pytest.mark.parametrize("nested", [False, True])
def test_compilation_preserves_delays_in_custom_instruction_definitions(
    kind: str, nested: bool
) -> None:
    from math import ulp

    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration, Instruction
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    if kind == "wide_ticks":
        delay = Delay(expr.add(Duration.dt(2**53), Duration.dt(1)))
        expected = (2**53 + 1, "dt")
    elif kind == "subnormal_si":
        delay = Delay(ulp(0.0), unit="ns")
        expected = (delay.duration, delay.unit)
    else:
        neutral = expr.sub(Duration.ns(7), Duration.ns(7))
        delay = Delay(expr.add(Duration.dt(7), neutral))
        expected = (delay.duration, delay.unit)
    delay.label = "authored wait"
    definition = QuantumCircuit(1)
    definition.append(delay, [0])
    call = Instruction("local_wait", 1, 0, [])
    call.definition = definition
    if nested:
        wrapper = QuantumCircuit(1)
        wrapper.append(call, [0])
        call = Instruction("wrapped_wait", 1, 0, [])
        call.definition = wrapper

    source = QuantumCircuit(2)
    source.x(0)
    source.append(call, [1])
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0, optimization_level=0
    )
    distributed = compile_distributed(source, config, seed=0)
    for mapped in (
        distributed.basis_circuit,
        distributed.physical_circuit,
        distributed.local_routed[0],
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
    ):
        (item,) = [item for item in mapped.data if isinstance(item.operation, Delay)]
        assert (item.operation.duration, item.operation.unit) == expected
        assert item.operation.label == delay.label
        wire = 1 if mapped.layout is None else mapped.layout.final_index_layout()[1]
        assert item.qubits == (mapped.qubits[wire],)
        assert not mapped.parameters


@pytest.mark.parametrize("optimization_level", [0, 3])
@pytest.mark.parametrize(
    ("magnitude", "unit", "divisor", "emitted"),
    [
        (1, "dt", 2, "1dt / uint[2](2)"),
        (3, "dt", 2.0, "3dt / 2.0"),
        (4, "dt", 2, "2dt"),
        (3, "ns", 2, "1.5ns"),
    ],
)
def test_unscheduled_compilation_preserves_typed_delay_arithmetic(
    optimization_level: int,
    magnitude: int,
    unit: str,
    divisor: int | float,
    emitted: str,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2)
    constant = Duration.dt(magnitude) if unit == "dt" else Duration.ns(magnitude)
    duration = expr.div(constant, divisor)
    delay = Delay(duration)
    delay.label = "timed arithmetic"
    source.append(delay, [0])
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=optimization_level,
    )
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        (item,) = [item for item in mapped.data if isinstance(item.operation, Delay)]
        assert item.operation.duration == duration
        assert item.operation.unit == "expr"
        assert item.operation.label == delay.label
        assert f"delay[{emitted}]" in qasm3_text(mapped)


@pytest.mark.parametrize("optimization_level", [0, 3])
def test_compilation_keeps_authored_units_for_late_bound_delays(
    optimization_level: int,
) -> None:
    from math import ulp

    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, Parameter

    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    duration = Parameter("wait_ns")
    source = QuantumCircuit(2)
    delay = Delay(duration / 2, unit="ns")
    delay.label = "wait"
    source.append(delay, [0])
    source.cx(0, 1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=optimization_level,
    )
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        assert tuple(mapped.parameters) == (duration,)
        (item,) = [item for item in mapped.data if isinstance(item.operation, Delay)]
        assert item.operation.duration == delay.duration
        assert item.operation.unit == delay.unit
        assert item.operation.label == delay.label
        bound = mapped.assign_parameters({duration: 2 * ulp(0.0)})
        assert "delay[5e-324ns]" in qasm3_text(bound)


@pytest.mark.parametrize("optimization_level", [0, 3])
@pytest.mark.parametrize("stretch_name", ["gap", "slot"])
def test_loop_exit_preserves_stretched_durations_and_outer_stores(
    optimization_level: int, stretch_name: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, Delay, Duration, ForLoopOp, IfElseOp, Store
    from qiskit.circuit.classical import expr

    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(2, 1)
    slot = source.add_var("slot", False)
    with source.for_loop(range(3)):
        source.x(0)
        source.store(slot, True)
        with source.if_test((source.clbits[0], True)):
            authored_stretch = source.add_stretch(stretch_name)
            with source.box(duration=expr.add(authored_stretch, Duration.dt(7))):
                source.delay(expr.add(authored_stretch, Duration.dt(2)), 1)
            source.continue_loop()
        source.store(slot, False)
        source.h(1)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=optimization_level,
    )
    for compile_circuit in (map_and_transpile, transpile_baseline):
        mapped = compile_circuit(source, config, seed=0).mapped_circuit
        loop = next(
            item.operation
            for item in mapped.data
            if isinstance(item.operation, ForLoopOp)
        )
        (body,) = loop.blocks
        boundary = next(
            index
            for index, item in enumerate(body.data)
            if isinstance(item.operation, IfElseOp)
        )
        for segment, value in (
            (body.data[:boundary], True),
            (body.data[boundary + 1 :], False),
        ):
            (store,) = [
                item.operation for item in segment if isinstance(item.operation, Store)
            ]
            assert store.lvalue == slot and store.rvalue.value == value
        (branch,) = body.data[boundary].operation.blocks
        assert branch.has_var(slot)
        (stretch,) = branch.iter_declared_stretches()
        assert stretch.name != slot.name
        assert (stretch == authored_stretch) == (stretch_name != slot.name)
        box, jump = [item.operation for item in branch.data]
        assert jump.name == "continue_loop"
        assert isinstance(box, BoxOp)
        assert box.duration == expr.add(stretch, Duration.dt(7))
        (box_body,) = box.blocks
        assert tuple(box_body.iter_captured_stretches()) == (stretch,)
        (delay,) = box_body.data
        assert isinstance(delay.operation, Delay)
        assert delay.operation.duration == expr.add(stretch, Duration.dt(2))
        assert f"stretch {stretch.name};" in qasm3_text(mapped)


@pytest.mark.parametrize("optimization_level", [0, 3])
def test_loop_exit_keeps_a_reused_typed_index_in_its_own_scope(
    optimization_level: int,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BreakLoopOp, CircuitError, ForLoopOp, IfElseOp, Store
    from qiskit.circuit.classical import expr, types

    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    local = expr.Var.new("slot", types.Uint(8))
    indexed = QuantumCircuit(1, inputs=[local])
    with indexed.if_test(expr.equal(local, 1)):
        indexed.x(0)
    try:
        nested = ForLoopOp(range(2), local, indexed, label="typed loop")
    except CircuitError as error:
        if "expects a loop_parameter parameter" not in str(error):
            raise
        pytest.skip("this Qiskit version supports only legacy loop indices")
    source = QuantumCircuit(1, 1)
    outer = source.add_var("slot", False)
    with source.for_loop(range(2)):
        source.store(outer, True)
        with source.if_test((source.clbits[0], True)):
            source.add_var(local, 9)
            with source.if_test(expr.equal(local, 9)):
                source.append(nested, [0])
            source.break_loop()
        source.store(outer, False)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        optimization_level=optimization_level,
        basis_gates=("u", "cx"),
    )
    for compile_circuit in (map_and_transpile, transpile_baseline):
        mapped = compile_circuit(source, config, seed=0).mapped_circuit
        (body,) = mapped.data[-1].operation.blocks
        before, exit_scope, after = [item.operation for item in body.data]
        assert before.lvalue == after.lvalue == outer
        assert before.rvalue.value and not after.rvalue.value
        (branch,) = exit_scope.blocks
        assert branch.has_var(outer)
        initializer, conditional, jump = [item.operation for item in branch.data]
        assert isinstance(initializer, Store)
        assert isinstance(conditional, IfElseOp)
        assert isinstance(jump, BreakLoopOp)
        renamed = initializer.lvalue
        assert renamed != local and renamed.type == local.type
        assert conditional.condition == expr.equal(renamed, 9)
        (enclosure,) = conditional.blocks
        (loop,) = [item.operation for item in enclosure.data]
        assert loop.label == "typed loop" and loop.params[1] == local
        (index_scope,) = loop.blocks
        assert tuple(index_scope.iter_input_vars()) == (local,)
        assert index_scope.data[0].operation.condition == expr.equal(local, 1)
        assert "for uint[8]" in qasm3_text(mapped)

    assert tuple(indexed.iter_input_vars()) == (local,)


@pytest.mark.parametrize("boxed", [False, True])
def test_compilers_keep_an_imported_unused_uint_loop_declaration(
    tmp_path: Path, boxed: bool
) -> None:
    import json

    from typer.testing import CliRunner

    from quport.cli import _load_qasm_circuit, app
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import _translate_to_basis, transpile_baseline

    source_file = tmp_path / "loop.qasm"
    program = (
        "uint[3] mode = 1; flag[0] = mode[0]; "
        "for uint[3] index in [uint[3](1):uint[3](3)] { "
        "switch (mode) { case 1 { cx q[0], q[2]; } default { h q[2]; } } }"
    )
    if boxed:
        program = f"box {{ {program} }}"
    source_file.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; bit[1] flag; ' + program,
        encoding="utf-8",
    )
    settings = {
        "n_qpus": 1,
        "compute_qubits_per_qpu": 3,
        "comm_qubits_per_qpu": 0,
        "intra_topology": "clique",
        "basis_gates": ["u", "cx"],
        "optimization_level": 3,
    }
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(settings), encoding="utf-8")
    cfg = MultiQPUConfig(**settings)
    source = _load_qasm_circuit(source_file)
    circuits = [
        source,
        _translate_to_basis(source, cfg.basis_gates, seed=0),
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
    ]
    if boxed:
        result = compile_distributed(source, cfg, seed=0)
        circuits.extend((result.physical_circuit, result.local_routed[0]))
    for circuit in circuits:
        assert "for uint[3]" in qasm3_text(circuit)

    mapped_file = tmp_path / "mapped.qasm"
    runner = CliRunner()
    arguments = [
        "--input-qasm",
        str(source_file),
        "--config",
        str(config_file),
        "--seed",
        "0",
    ]
    result = runner.invoke(app, ["map", *arguments, "--out", str(mapped_file)])
    assert result.exit_code == 0, result.output
    assert "for uint[3]" in mapped_file.read_text(encoding="utf-8")
    if boxed:
        bundle = tmp_path / "compiled"
        result = runner.invoke(
            app, ["compile-dist", *arguments, "--out-dir", str(bundle)]
        )
        assert result.exit_code == 0, result.output
        assert "for uint[3]" in (bundle / "qpu_0_routed.qasm").read_text(
            encoding="utf-8"
        )


@pytest.mark.parametrize("uses_index", [False, True])
def test_compilation_does_not_apply_a_stale_uint_declaration(uses_index: bool) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ForLoopOp, Parameter

    from quport._classical import _UnusedUintDeclaration
    from quport.distributed import qasm3_text
    from quport.pipeline import _translate_to_basis

    index = _UnusedUintDeclaration(Parameter("j"), range(3), 3).bind()
    body = QuantumCircuit(1)
    if uses_index:
        body.rx(index, 0)
    else:
        body.x(0)
    source = QuantumCircuit(1)
    source.append(ForLoopOp(range(3 if uses_index else 2), index, body), [0])

    translated = _translate_to_basis(source, ("u", "cx"), seed=0)
    text = qasm3_text(translated)
    assert "for int j" in text
    (loop,) = translated.data
    assert (index in loop.operation.blocks[0].parameters) == uses_index


@pytest.mark.parametrize("optimization_level", [1, 2, 3])
def test_routing_keeps_typed_loop_input_with_an_idle_wire(
    optimization_level: int,
) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import CircuitError, ForLoopOp, IfElseOp
    from qiskit.circuit.classical import expr, types
    from qiskit.circuit.library import XGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    index = expr.Var.new("index", types.Uint(8))
    body = QuantumCircuit(2, inputs=[index])
    body.h(1)
    body.h(1)
    with body.if_test(expr.equal(index, 1)):
        body.x(1)
    try:
        loop = ForLoopOp(range(3), index, body, label="typed loop")
    except CircuitError as error:
        if "expects a loop_parameter parameter" not in str(error):
            raise
        pytest.skip("this Qiskit version supports only legacy loop indices")
    source = QuantumCircuit(2)
    source.append(loop, source.qubits)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        optimization_level=optimization_level,
        basis_gates=("u", "cx"),
    )
    for mapped in (
        map_and_transpile(source, config, seed=0).mapped_circuit,
        transpile_baseline(source, config, seed=0).mapped_circuit,
        compile_distributed(source, config, seed=0).local_routed[0],
    ):
        (instruction,) = mapped.data
        assert instruction.operation.label == "typed loop"
        assert instruction.operation.params[1] == index
        (scoped,) = instruction.operation.blocks
        assert tuple(scoped.iter_input_vars()) == (index,)
        (conditional,) = scoped.data
        assert isinstance(conditional.operation, IfElseOp)
        assert conditional.operation.condition == expr.equal(index, 1)
        (target,) = conditional.qubits
        physical_target = instruction.qubits[scoped.find_bit(target).index]
        assert (
            mapped.find_bit(physical_target).index
            == mapped.layout.final_index_layout()[1]
        )
        (branch,) = conditional.operation.blocks
        np.testing.assert_allclose(
            Operator(branch).data, Operator(XGate()).data, atol=2e-16
        )


def test_narrow_jump_keeps_the_nearest_loop_as_its_boundary() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BreakLoopOp, ForLoopOp, IfElseOp

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    branch = QuantumCircuit(0, 1)
    branch.append(BreakLoopOp(0, 1), [], branch.clbits)
    inner = QuantumCircuit(1, 1)
    inner.append(IfElseOp((inner.clbits[0], True), branch), [], inner.clbits)
    inner.x(0)
    outer = QuantumCircuit(3, 1)
    outer.append(ForLoopOp(range(2), None, inner), [1], outer.clbits)
    outer.h(2)
    source = QuantumCircuit(3, 1)
    source.append(ForLoopOp(range(2), None, outer), source.qubits, source.clbits)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=3,
    )

    for mapped in (
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
        compile_distributed(source, cfg, seed=0).local_routed[0],
    ):
        (outer_loop,) = mapped.data
        (mapped_outer,) = outer_loop.operation.blocks
        nested = next(
            item for item in mapped_outer.data if isinstance(item.operation, ForLoopOp)
        )
        assert len(nested.qubits) == 1
        (mapped_inner,) = nested.operation.blocks
        conditional, after = mapped_inner.data
        assert conditional.operation.name == "if_else"
        (mapped_branch,) = conditional.operation.blocks
        assert mapped_branch.data[0].qubits == tuple(mapped_branch.qubits)
        assert len(mapped_branch.qubits) == 1
        assert after.operation.name == "u"


@pytest.mark.parametrize("optimization_level", range(4))
@pytest.mark.parametrize("exit_name", ["break_loop", "continue_loop"])
def test_routing_restores_the_layout_before_leaving_a_loop_body(
    optimization_level: int, exit_name: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp, ForLoopOp, IfElseOp
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture
    from quport.compiler import compile_distributed
    from quport.distributed import reassemble_distributed_program
    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(4, 1)
    # A non-basis gate outside the loop runs Qiskit 2.0's high-level synthesis
    # before translation. It must see the loop directives in the target basis.
    qc.h(1)
    with qc.box(label="quport_loop_gate"):
        qc.x(1)
    with qc.for_loop(range(3)):
        with qc.if_test((qc.clbits[0], 0)):
            qc.h(0)
            qc.cx(0, 3)
            getattr(qc, exit_name)()
    expected = QuantumCircuit(4)
    expected.h(0)
    expected.cx(0, 3)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=0,
        intra_topology="line",
        optimization_level=optimization_level,
    )
    distributed = compile_distributed(qc, cfg, seed=0, strategy="balanced")
    for mapped in (
        transpile_baseline(qc, cfg, seed=0).mapped_circuit,
        map_and_transpile(qc, cfg, seed=0).mapped_circuit,
        reassemble_distributed_program(
            distributed.physical_circuit,
            distributed.local_routed,
            distributed.routed_remote_ops,
            MultiQPUArchitecture(cfg),
        ),
    ):
        boxes = [
            item.operation for item in mapped.data if isinstance(item.operation, BoxOp)
        ]
        assert [operation.label for operation in boxes] == ["quport_loop_gate"]
        loop = next(
            item for item in mapped.data if isinstance(item.operation, ForLoopOp)
        )
        body = loop.operation.blocks[0]
        branch = next(
            item for item in body.data if isinstance(item.operation, IfElseOp)
        )
        early_exit = branch.operation.blocks[0]
        qubit_at = {
            bit: mapped.find_bit(loop.qubits[body.find_bit(outer).index]).index
            for bit, outer in zip(early_exit.qubits, branch.qubits, strict=True)
        }
        # Once the exit runs, no instruction after it can restore the layout.
        # The physical operation before the exit must already be correct on
        # every wire, including the intervening qubits used for routing.
        assert early_exit.data[-1].operation.name == exit_name
        prefix = QuantumCircuit(4, global_phase=early_exit.global_phase)
        for item in early_exit.data[:-1]:
            assert item.operation.name in cfg.basis_gates
            prefix.append(item.operation, [qubit_at[bit] for bit in item.qubits])
        assert Operator(prefix).equiv(Operator(expected))


@pytest.mark.parametrize("problem", ["under a file", "nul"])
def test_an_out_csv_that_can_never_be_written_is_refused_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    """Every trial ran, and then creating the file failed."""
    import quport.pipeline as pipeline

    calls = []
    real = pipeline.map_and_transpile

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pipeline, "map_and_transpile", counting)
    blocker = tmp_path / "results.txt"
    blocker.write_text("", encoding="utf-8")
    out_csv = (
        str(blocker / "deeper" / "bench.csv")
        if problem == "under a file"
        else str(tmp_path / "a\x00b.csv")
    )
    message = "is not a directory" if problem == "under a file" else "NUL"

    with pytest.raises(ValueError, match=message):
        pipeline.benchmark_random_circuits(
            MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=2),
            4,
            3,
            2,
            out_csv=out_csv,
            strategies=("balanced",),
        )
    assert calls == []


def test_global_routing_keeps_two_final_measurements_into_one_bit_in_order() -> None:
    """Qiskit's routing put the final measurements back in qubit order, so the
    earlier of two measurements into c[0] decided it."""
    from qiskit import QuantumCircuit, transpile
    from qiskit.providers.basic_provider import BasicSimulator

    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(8, 1)
    for a, b in ((0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)):
        qc.cx(a, b)
    qc.x(3)
    qc.cx(0, 3)
    qc.measure(3, 0)  # 1, overwritten by
    qc.measure(1, 0)  # 0
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        optimization_level=0,
    )
    simulator = BasicSimulator()

    for mapped in (
        map_and_transpile(qc, cfg, seed=3, strategy="balanced").mapped_circuit,
        transpile_baseline(qc, cfg, seed=3).mapped_circuit,
    ):
        assert not any(
            getattr(instruction.operation, "label", None) == "quport_order"
            for instruction in mapped.data
        )
        counts = (
            simulator.run(transpile(mapped, simulator), shots=64, seed_simulator=1)
            .result()
            .get_counts()
        )
        assert counts == {"0": 64}


def test_global_routing_keeps_a_user_barrier_with_the_default_order_label() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Barrier

    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(3, 1)
    qc.x(2)
    qc.barrier(1, label="quport_order")
    qc.measure(2, 0)
    qc.measure(0, 0)
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        optimization_level=0,
    )

    mapped = transpile_baseline(qc, cfg, seed=3).mapped_circuit
    order_labels = [
        instruction.operation.label
        for instruction in mapped.data
        if isinstance(instruction.operation, Barrier)
        and (instruction.operation.label or "").startswith("quport_order")
    ]
    assert order_labels == ["quport_order"]


def test_basis_preparation_materializes_zero_operand_global_barriers() -> None:
    from qiskit import QuantumCircuit, qasm3
    from qiskit.circuit import Barrier

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    qc = QuantumCircuit(4, global_phase=0.125)
    qc.h(0)
    qc.append(Barrier(0, label="global"), [])
    qc.x(3)
    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)

    distributed = compile_distributed(qc, cfg, seed=0)
    for mapped in (
        map_and_transpile(qc, cfg, seed=0).mapped_circuit,
        transpile_baseline(qc, cfg, seed=0).mapped_circuit,
        distributed.basis_circuit,
        distributed.physical_circuit,
    ):
        (barrier,) = [
            item for item in mapped.data if isinstance(item.operation, Barrier)
        ]
        assert set(barrier.qubits) == set(mapped.qubits)
        assert barrier.operation.label == "global"
        assert "barrier ;" not in qasm3.dumps(mapped)

    assert len(qc.data) == 3
    assert not qc.data[1].qubits
    assert qc.global_phase == 0.125


@pytest.mark.parametrize(
    ("shape", "store"),
    [
        ("direct", False),
        ("direct", True),
        ("nested", False),
        ("nested", True),
        ("annotated", False),
    ],
)
def test_inlining_zero_qubit_definitions_does_not_add_caller_barriers(
    shape: str, store: bool
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Barrier, Instruction, Store

    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline

    definition = QuantumCircuit(0, int(store))
    definition.append(Barrier(0, label="empty_scope"), [])
    if store:
        definition.store(definition.clbits[0], True)
    call = Instruction("empty_scope", 0, definition.num_clbits, [])
    call.definition = definition

    source = QuantumCircuit(4, definition.num_clbits)
    source.x(0)
    if shape == "nested":
        outer = QuantumCircuit(1, definition.num_clbits)
        outer.append(call, [], outer.clbits)
        source.append(outer.to_instruction(), [0], source.clbits)
    elif shape == "annotated":
        source.append(call.inverse(annotated=True), [], [])
    else:
        source.append(call, [], source.clbits)
    source.x(3)
    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0, optimization_level=0
    )

    distributed = compile_distributed(source, cfg, seed=0)
    for circuit in (
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
        distributed.basis_circuit,
        distributed.physical_circuit,
    ):
        assert not any(isinstance(item.operation, Barrier) for item in circuit.data)
        assert "barrier" not in qasm3_text(circuit)
        stores = [
            item.operation for item in circuit.data if isinstance(item.operation, Store)
        ]
        assert len(stores) == int(store)
        if store:
            assert stores[0].lvalue.var == circuit.clbits[0]
            assert stores[0].rvalue.value == 1
    assert all(
        not isinstance(item.operation, Barrier)
        for circuit in distributed.local_routed.values()
        for item in circuit.data
    )
    assert isinstance(definition.data[0].operation, Barrier)


@pytest.mark.parametrize("scope", ["if", "box", "loop"])
def test_compilation_exports_zero_qubit_control_bodies_with_empty_barriers(
    tmp_path: Path, scope: str
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Barrier, ControlFlowOp, Store

    pytest.importorskip("qiskit_qasm3_import")
    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import (
        DistributedProgram,
        qasm3_text,
        write_distributed_program,
    )
    from quport.pipeline import transpile_baseline

    source = QuantumCircuit(4, 2)
    source.x(0)
    context = {
        "if": lambda: source.if_test((source.clbits[0], False)),
        "box": source.box,
        "loop": lambda: source.for_loop(range(2)),
    }[scope]
    with context():
        source.append(Barrier(0, label="wireless"), [])
        source.store(source.clbits[1], True)
    source.x(3)
    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0, optimization_level=0
    )

    def verify_store(circuit: QuantumCircuit) -> None:
        (control,) = [
            item for item in circuit.data if isinstance(item.operation, ControlFlowOp)
        ]
        assert not control.qubits
        (body,) = control.operation.blocks
        (item,) = body.data
        store = item.operation
        assert isinstance(store, Store)
        assert (
            control.clbits[body.find_bit(store.lvalue.var).index] == circuit.clbits[1]
        )
        assert store.rvalue.value == 1

    compiled = compile_distributed(source, cfg, seed=0)
    for index, output in enumerate(
        (
            transpile_baseline(source, cfg, seed=0).mapped_circuit,
            map_and_transpile(source, cfg, seed=0).mapped_circuit,
            compiled.physical_circuit,
        )
    ):
        path = tmp_path / f"compiled-{index}.qasm"
        path.write_text(qasm3_text(output), encoding="utf-8")
        verify_store(_load_qasm_circuit(path))

    written = write_distributed_program(
        DistributedProgram(compiled.local_routed, compiled.routed_remote_ops),
        tmp_path / "bundle",
    )
    reloaded = [
        _load_qasm_circuit(written[f"qpu_{qpu}"]) for qpu in compiled.local_routed
    ]
    (classical_owner,) = [
        circuit
        for circuit in reloaded
        if any(isinstance(item.operation, ControlFlowOp) for item in circuit.data)
    ]
    verify_store(classical_owner)
    assert isinstance(source.data[1].operation.blocks[0].data[0].operation, Barrier)


def test_basis_preparation_scopes_empty_barriers_to_their_containing_circuit() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Barrier, Instruction

    from quport.pipeline import _translate_to_basis

    qc = QuantumCircuit(3)
    with qc.box():
        qc.x(0)
        qc.append(Barrier(0), [])
        qc.x(2)

    wrapped = Instruction("wrapped", 2, 0, [])
    wrapped.definition = QuantumCircuit(2)
    wrapped.definition.append(Barrier(0), [])
    qc.append(wrapped, [1, 2])

    translated = _translate_to_basis(qc, ("rz", "sx", "x", "cx"), 0)
    body = translated.data[0].operation.blocks[0]
    assert set(body.data[1].qubits) == set(body.qubits)
    assert len(body.qubits) == 2
    assert translated.data[-1].qubits == tuple(translated.qubits[1:])


@pytest.mark.parametrize("wrap", ["control", "power", "inverse"])
def test_basis_translation_keeps_a_namesake_inside_an_annotated_operation(
    wrap: str,
) -> None:
    """Synthesis builds an annotated operation's base by its name, so a custom
    ``swap`` (one CX) controlled with ``annotated=True`` became a Fredkin."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed

    body = QuantumCircuit(2)
    body.cx(0, 1)
    fake_swap = body.to_gate()
    fake_swap.name = "swap"
    definition_name = fake_swap.definition.name
    operation = {
        "control": lambda: fake_swap.control(1, annotated=True),
        "power": lambda: fake_swap.power(3, annotated=True),
        "inverse": lambda: fake_swap.inverse(annotated=True),
    }[wrap]()
    width = operation.num_qubits
    qc = QuantumCircuit(width)
    qc.h(range(width))
    qc.append(operation, range(width))
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=width, comm_qubits_per_qpu=0)

    mapped = map_and_transpile(qc, cfg, seed=0).mapped_circuit
    basis = compile_distributed(qc, cfg, seed=0, strategy="balanced").basis_circuit

    assert Operator.from_circuit(mapped).equiv(Operator(qc))
    assert Operator(basis).equiv(Operator(qc))
    assert fake_swap.definition.name == definition_name


@pytest.mark.parametrize("path", ["results.csv/", "sub/results.csv/.", "x.csv/.."])
def test_an_out_csv_shaped_like_a_directory_is_refused(path: str) -> None:
    from quport.pipeline import _validate_out_csv

    with pytest.raises(ValueError, match="names a directory"):
        _validate_out_csv(path)


def test_an_out_csv_the_filesystem_rejects_is_a_value_error() -> None:
    from quport.pipeline import _validate_out_csv

    with pytest.raises(ValueError, match="cannot be used"):
        _validate_out_csv("a" * 300 + ".csv")


def test_out_csv_reports_windows_invalid_path_even_when_errno_is_enoent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from errno import ENOENT
    from os import stat_result

    from quport.pipeline import _validate_out_csv

    target = Path("results.csv")
    original_lstat = Path.lstat

    def lstat(path: Path) -> stat_result:
        if path == target:
            error = FileNotFoundError(ENOENT, "filename or extension is too long")
            error.winerror = 206  # type: ignore[attr-defined]
            raise error
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", lstat)

    with pytest.raises(ValueError, match="cannot be used"):
        _validate_out_csv(target)


@pytest.mark.parametrize(
    "kind",
    ["dangling", "loop", "broken file", "directory spelling"],
)
def test_an_out_csv_through_a_broken_link_is_refused(tmp_path: Path, kind: str) -> None:
    """mkdir could not create a directory where a broken link stood, and every
    trial ran first."""
    import os

    from quport.pipeline import _validate_out_csv

    if kind == "dangling":
        os.symlink(tmp_path / "missing" / "dir", tmp_path / "link")
        path = tmp_path / "link" / "x.csv"
    elif kind == "loop":
        os.symlink(tmp_path / "b", tmp_path / "a")
        os.symlink(tmp_path / "a", tmp_path / "b")
        path = tmp_path / "a" / "x.csv"
    elif kind == "broken file":
        os.symlink(tmp_path / "missing" / "x.csv", tmp_path / "out.csv")
        path = tmp_path / "out.csv"
    else:
        os.symlink("missing/", tmp_path / "inner")
        os.symlink("inner", tmp_path / "out.csv")
        path = tmp_path / "out.csv"

    with pytest.raises(ValueError, match="cannot be created"):
        _validate_out_csv(str(path))

    os.symlink(tmp_path / "target.csv", tmp_path / "fine.csv")
    assert _validate_out_csv(str(tmp_path / "fine.csv"))


def test_out_csv_link_with_missing_traversal_matches_file_open(tmp_path: Path) -> None:
    import errno

    from quport.pipeline import _validate_out_csv

    link = tmp_path / "out.csv"
    target = tmp_path / "target.csv"
    link.symlink_to("missing/../target.csv")

    # Platforms can normalize '..' before the filesystem checks the missing
    # directory. Try the actual write to determine which behavior applies.
    try:
        link.write_bytes(b"probe")
    except OSError as exc:
        assert exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.EINVAL)
        with pytest.raises(ValueError, match="cannot be created"):
            _validate_out_csv(str(link))
    else:
        assert target.read_bytes() == b"probe"
        target.unlink()
        assert _validate_out_csv(str(link)) == str(link)


@pytest.mark.parametrize("level", [2, 3])
def test_a_unitary_gate_named_measure_is_compiled_as_the_gate_it_is(
    level: int,
) -> None:
    """Qiskit drops diagonal gates before anything named ``measure``, so a
    custom ``measure`` (here an H, undoing the H before it) lost the rz in
    front of it at levels 2 and 3 and the circuit came out as a bare H."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    from quport.entanglement import is_standard_namesake
    from quport.pipeline import map_and_transpile, transpile_baseline

    body = QuantumCircuit(1, name="measure")
    body.h(0)
    fake = body.to_gate()
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.append(fake, [0])
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        optimization_level=level,
    )

    assert is_standard_namesake(fake)
    for result in (
        transpile_baseline(qc, cfg, seed=0),
        map_and_transpile(qc, cfg, seed=0, strategy="balanced"),
    ):
        mapped = result.mapped_circuit
        assert all(
            instruction.operation.name != "measure" for instruction in mapped.data
        )
        qubit = mapped.layout.final_index_layout()[0]
        assert Statevector(mapped).probabilities([qubit])[1] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "wrapper", ["native", "inherited", "nested", "scoped", "matrix-scoped"]
)
def test_public_pipelines_keep_custom_annotation_matrices(wrapper: str) -> None:
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        ForLoopOp,
        IfElseOp,
        InverseModifier,
    )
    from qiskit.circuit.library import UnitaryGate, XGate, ZGate
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.pipeline import transpile_baseline

    class MatrixAnnotation(AnnotatedOperation):
        def to_matrix(self) -> np.ndarray:
            return ZGate().to_matrix()

    class InheritedAnnotation(AnnotatedOperation):
        pass

    width = 3 if wrapper == "nested" else 2
    scoped = wrapper in ("scoped", "matrix-scoped")
    source = QuantumCircuit(width, int(scoped))
    expected = QuantumCircuit(width)
    if not scoped:
        source.append(MatrixAnnotation(XGate(), InverseModifier()), [0])
        expected.z(0)
    annotation = AnnotatedOperation if wrapper == "native" else InheritedAnnotation
    base = (
        UnitaryGate(ZGate().to_matrix())
        if wrapper == "matrix-scoped"
        else MatrixAnnotation(XGate(), InverseModifier())
    )
    controlled = annotation(base, ControlModifier(1))
    if wrapper == "nested":
        controlled = AnnotatedOperation(controlled, ControlModifier(1))
    source.append(controlled, range(width))
    if wrapper == "nested":
        expected.ccz(0, 1, 2)
    else:
        expected.cz(0, 1)
    if scoped:
        # Qiskit's context-manager builder copies annotations, which discards
        # Python subclasses. Supply blocks explicitly to keep the authored gate.
        body = QuantumCircuit(width, 1)
        body.append(IfElseOp((body.clbits[0], 0), source), range(width), [0])
        source = QuantumCircuit(width, 1)
        source.append(ForLoopOp(range(2), None, body), range(width), [0])
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=width, comm_qubits_per_qpu=0)

    distributed = compile_distributed(source, cfg, seed=0)
    programs = [
        distributed.basis_circuit,
        distributed.physical_circuit,
        transpile_baseline(source, cfg, seed=0).mapped_circuit,
        map_and_transpile(source, cfg, seed=0).mapped_circuit,
    ]
    if scoped:
        programs.append(distributed.local_routed[0])
    for result in programs:
        if scoped:
            body = result.data[0].operation.blocks[0]
            branch = body.data[0].operation.blocks[0]
            actual = Operator(branch)
        else:
            actual = Operator.from_circuit(result)
        np.testing.assert_allclose(actual.data, Operator(expected).data, atol=1e-12)
