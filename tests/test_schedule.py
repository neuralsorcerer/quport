# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from contextlib import nullcontext
from math import ulp
from pathlib import Path

import pytest

pytest.importorskip("qiskit")

from qiskit import QuantumCircuit

from quport.architecture import MultiQPUArchitecture
from quport.config import LatencyModel, MultiQPUConfig
from quport.network import UNREACHABLE_DISTANCE, QpuShortestPaths
from quport.schedule import (
    UNSCHEDULABLE_PENALTY,
    LayerScheduleTrace,
    RemoteRoundTrace,
    TopologySchedulePlan,
    TopologyScheduleSummary,
    audit_entanglement_schedule,
    audit_topology_schedule_plan,
    estimate_entanglement_schedule,
    estimate_parallel_makespan,
    estimate_parallel_makespan_layered,
    estimate_parallel_makespan_topology,
    estimate_topology_schedule_plan,
)


def _assert_schedule_plan_timeline_is_consistent(plan: object) -> None:
    layers = plan.layers
    if not layers:
        assert plan.summary.makespan == 0.0
        return

    assert layers[0].start_time == 0.0
    for previous, current in zip(layers[:-1], layers[1:], strict=True):
        assert current.start_time == previous.end_time
    assert layers[-1].end_time == plan.summary.makespan

    for layer in layers:
        assert layer.end_time == layer.start_time + layer.duration
        previous_round_end = layer.start_time
        for round_trace in layer.remote_rounds:
            assert round_trace.start_time == previous_round_end
            assert round_trace.end_time == round_trace.start_time + round_trace.duration
            assert round_trace.end_time <= layer.end_time
            previous_round_end = round_trace.end_time


def test_unschedulable_penalty_matches_unreachable_distance() -> None:
    assert UNSCHEDULABLE_PENALTY == float(UNREACHABLE_DISTANCE)


def test_topology_keeps_finite_latency_after_exact_classical_overlap() -> None:
    from sys import float_info

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        async_classical=True,
        async_overlap=2.0**-54,
    )
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    model = LatencyModel(
        epr_gen=float_info.max / 2,
        classical_rtt=float_info.max / 2,
        remote_gate_overhead=2.0**970,
    )

    plan = estimate_topology_schedule_plan(mapped, arch, model)
    assert plan.summary.makespan == float_info.max
    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()


def test_topology_audits_a_trace_with_previously_rounded_classical_overlap() -> None:
    from dataclasses import replace

    large = 2.0**53
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            async_classical=True,
            async_overlap=2.0**-54,
        )
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    for _ in range(3):
        mapped.cx(0, 2)
    model = LatencyModel(
        oneq=large, epr_gen=0.0, classical_rtt=1.0, remote_gate_overhead=0.0
    )

    plan = estimate_topology_schedule_plan(mapped, arch, model)
    assert plan.summary.makespan == large + 2
    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()

    # The original exact clock accumulated rounded RTTs of exactly 1.0.
    # The final offset rounded up at the midpoint, while the current one
    # is based on a time just below that midpoint.
    last = plan.layers[-1]
    (last_round,) = last.remote_rounds
    historical = replace(
        plan,
        layers=(
            *plan.layers[:-1],
            replace(
                last,
                end_time=large + 4,
                remote_rounds=(replace(last_round, end_time=large + 4),),
            ),
        ),
        summary=replace(plan.summary, makespan=large + 4),
    )
    assert audit_topology_schedule_plan(historical, arch, model, mapped) == ()


@pytest.mark.parametrize(
    "estimate", (estimate_parallel_makespan, estimate_parallel_makespan_layered)
)
def test_parallel_schedules_accumulate_small_remote_latency_at_late_times(estimate):
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    source, target = [arch.block_of_qpu(qpu).compute[0] for qpu in range(2)]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(source)
    for _ in range(4):
        mapped.cx(source, target)
    model = LatencyModel(
        oneq=float(2**53), epr_gen=1.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )

    summary = estimate(mapped, arch, model)
    assert summary.remote_ops == 4
    assert summary.makespan == float(2**53 + 4)


@pytest.mark.parametrize(
    "estimate", (estimate_parallel_makespan, estimate_parallel_makespan_layered)
)
def test_parallel_schedules_scale_remote_rounds_before_rounding(estimate):
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=5, comm_qubits_per_qpu=1)
    )
    source, target = [arch.block_of_qpu(qpu).compute for qpu in range(2)]
    mapped = QuantumCircuit(arch.n_phys)
    for a, b in zip(source, target, strict=True):
        mapped.cx(a, b)
    model = LatencyModel(
        epr_gen=float(2**53), classical_rtt=1.0, remote_gate_overhead=0.0
    )

    summary = estimate(mapped, arch, model)
    assert summary.remote_ops == 5
    assert summary.makespan == float(5 * (2**53 + 1))


@pytest.mark.parametrize(
    "field,value",
    [
        ("oneq", -1.0),
        ("twoq", -1.0),
        ("swap", -1.0),
        ("epr_gen", float("nan")),
        ("classical_rtt", -1.0),
        ("remote_gate_overhead", float("inf")),
        ("oneq", True),
        ("oneq", object()),
        ("oneq", 10**400),
    ],
)
def test_schedule_estimators_reject_invalid_latency_model_values(
    field: str, value: object
) -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)
    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    model = LatencyModel()
    object.__setattr__(model, field, value)

    for estimator in (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
    ):
        with pytest.raises(ValueError):
            estimator(qc, arch, model)


def test_topology_estimator_counts_parallel_remote_rounds_with_port_limits() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 3)
    qc.cx(1, 4)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 2
    assert summary.remote_rounds == 2
    assert summary.peak_qpu_ports_used == 1
    assert summary.makespan > 0.0


def _architecture_with_reduced_first_port_count(
    cfg: MultiQPUConfig, first_ports: int
) -> MultiQPUArchitecture:
    class CustomArchitecture(MultiQPUArchitecture):
        def _block_ranges(self, qpu_id: int) -> tuple[range, range]:
            compute, comm = super()._block_ranges(qpu_id)
            if qpu_id == 0:
                split = comm.stop - first_ports
                return range(compute.start, split), range(split, comm.stop)
            return compute, comm

    return CustomArchitecture(cfg)


def test_schedule_and_audits_use_the_actual_per_qpu_port_capacity() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2, link_capacity=2
    )
    arch = _architecture_with_reduced_first_port_count(cfg, first_ports=1)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)
    qc.cx(1, 8)
    model = LatencyModel(epr_gen=10.0, classical_rtt=4.0, remote_gate_overhead=2.0)

    assert estimate_parallel_makespan_layered(qc, arch, model).makespan == 32.0
    plan = estimate_topology_schedule_plan(qc, arch, model)
    assert plan.summary.makespan == 28.0
    assert [rnd.qpu_ports_used for rnd in plan.layers[0].remote_rounds] == [
        (1, 1, 0),
        (1, 0, 1),
    ]
    assert audit_topology_schedule_plan(plan, arch, model, qc) == ()

    uniform_plan = estimate_topology_schedule_plan(qc, MultiQPUArchitecture(cfg), model)
    assert audit_topology_schedule_plan(uniform_plan, arch, model, qc) == (
        "layer 0 round 0: QPU 0 holds 2 ports, budget is 1",
    )

    summary = estimate_entanglement_schedule(qc, arch, model)
    assert summary.peak_ports_in_use == (1, 1, 1)
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()

    override = estimate_entanglement_schedule(qc, arch, model, ports_per_qpu=2)
    assert override.peak_ports_in_use == (2, 1, 1)
    assert audit_entanglement_schedule(override, qc, arch, model, ports_per_qpu=2) == ()
    assert (
        "QPU 0 holds 2 cat copies at once, budget is 1"
        in audit_entanglement_schedule(override, qc, arch, model)
    )


def test_portless_custom_qpu_does_not_prevent_other_communication() -> None:
    cfg = MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    arch = _architecture_with_reduced_first_port_count(cfg, first_ports=0)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 3)
    qc.cx(4, 6)
    model = LatencyModel(epr_gen=10.0, classical_rtt=4.0, remote_gate_overhead=2.0)

    assert (
        estimate_parallel_makespan_layered(qc, arch, model).makespan
        == UNSCHEDULABLE_PENALTY + 16.0
    )
    plan = estimate_topology_schedule_plan(qc, arch, model)
    assert plan.summary.makespan == UNSCHEDULABLE_PENALTY + 14.0
    penalty, served = plan.layers[0].remote_rounds
    assert penalty.qpu_pairs == ((0, 1),)
    assert penalty.unschedulable_ops == 1
    assert served.qpu_pairs == ((1, 2),)
    assert served.qpu_ports_used == (0, 1, 1)
    assert audit_topology_schedule_plan(plan, arch, model, qc) == ()


@pytest.mark.parametrize("remote_wires", [(6, 0), (0, 6)])
def test_layered_wide_gate_penalizes_any_portless_participant(
    remote_wires: tuple[int, int],
) -> None:
    cfg = MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    arch = _architecture_with_reduced_first_port_count(cfg, first_ports=0)
    qc = QuantumCircuit(arch.n_phys)
    qc.ccx(3, *remote_wires)

    summary = estimate_parallel_makespan_layered(qc, arch, LatencyModel())

    assert summary.makespan == UNSCHEDULABLE_PENALTY
    assert summary.remote_ops == 1


def test_local_layer_does_not_allocate_unused_qpu_port_budgets() -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2**70, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    qc = QuantumCircuit(1)
    qc.x(0)

    summary = estimate_parallel_makespan_layered(qc, arch, LatencyModel(oneq=3.0))

    assert summary.makespan == 3.0
    assert summary.remote_ops == 0


def test_topology_estimator_handles_disconnected_qpus_with_penalty_not_crash() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 1
    assert summary.remote_rounds == 1
    assert summary.makespan >= UNSCHEDULABLE_PENALTY


@pytest.mark.parametrize(
    ("paths", "message"),
    [
        (
            QpuShortestPaths([[0, 1], [1, 0]], [[0, -1], [-1, 1]]),
            "not a neighbour one step closer",
        ),
        (
            QpuShortestPaths(
                [[0, 2, 1], [2, 0, 1], [1, 1, 0]],
                [[0, 2, 2], [2, 1, 2], [0, 1, 2]],
            ),
            "distance table must be square for 2 configured QPUs",
        ),
        (
            QpuShortestPaths(
                [[0, UNREACHABLE_DISTANCE], [UNREACHABLE_DISTANCE, 0]],
                [[0, 1], [0, 1]],
                [[1], [0]],
            ),
            "does not match the graph's distance",
        ),
        (
            QpuShortestPaths(
                [[0, UNREACHABLE_DISTANCE], [UNREACHABLE_DISTANCE, 0]],
                [[0, 1], [0, 1]],
            ),
            "which the graph does not connect",
        ),
    ],
)
def test_resource_schedulers_reject_inconsistent_qpu_route_tables(
    paths: QpuShortestPaths, message: str
) -> None:
    class BrokenRouteArchitecture(MultiQPUArchitecture):
        def qpu_shortest_paths(self) -> QpuShortestPaths:
            return paths

    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    arch = BrokenRouteArchitecture(cfg)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 2)
    model = LatencyModel()
    valid_arch = MultiQPUArchitecture(cfg)
    plan = estimate_topology_schedule_plan(qc, valid_arch, model)
    summary = estimate_entanglement_schedule(qc, valid_arch, model)

    with pytest.raises(ValueError, match=message):
        estimate_topology_schedule_plan(qc, arch, model)
    with pytest.raises(ValueError, match=message):
        audit_topology_schedule_plan(plan, arch, model, qc)
    with pytest.raises(ValueError, match=message):
        estimate_entanglement_schedule(qc, arch, model)
    with pytest.raises(ValueError, match=message):
        audit_entanglement_schedule(summary, qc, arch, model)


def test_topology_estimator_disconnected_pairs_are_unschedulable_even_with_zero_latencies() -> (
    None
):
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    summary = estimate_parallel_makespan_topology(
        qc,
        arch,
        LatencyModel(epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=0.0),
    )

    assert summary.remote_ops == 1
    assert summary.remote_rounds == 1
    assert summary.makespan >= UNSCHEDULABLE_PENALTY


def test_topology_estimator_scales_penalty_with_multiple_unreachable_remote_ops() -> (
    None
):
    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=1,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)
    qc.cx(1, 3)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 2
    assert summary.remote_rounds == 2
    assert summary.makespan >= 2e9


def test_topology_estimator_penalizes_unschedulable_switch_pair_budget() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        switch_parallel_links=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 1
    assert summary.remote_rounds == 1
    assert summary.makespan >= UNSCHEDULABLE_PENALTY


def test_topology_estimator_counts_penalty_rounds_when_ports_unavailable() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        inter_topology="switch",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)
    qc.cx(1, 3)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 2
    assert summary.remote_rounds == 2
    assert summary.makespan >= 2e9


def test_topology_estimator_scales_unschedulable_switch_pair_budget_penalty() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        switch_parallel_links=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 3)
    qc.cx(1, 3)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 2
    assert summary.remote_rounds == 2
    assert summary.makespan >= 2e9


def test_topology_estimator_allows_same_pair_when_switch_pair_budget_is_one() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=2,
        inter_topology="switch",
        switch_parallel_links=1,
        link_capacity=2,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 4)
    qc.cx(1, 5)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 2
    assert summary.remote_rounds == 1
    assert summary.peak_qpu_ports_used == 2


def test_topology_estimator_scales_zero_switch_budget_penalty_for_many_ops() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        switch_parallel_links=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 4)
    qc.cx(1, 4)
    qc.cx(2, 4)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 3
    assert summary.remote_rounds == 3
    assert summary.makespan >= 3e9


def test_topology_estimator_rejects_invalid_switch_reconfig_delay() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        switch_reconfig_delay=0.0,
    )
    object.__setattr__(cfg, "switch_reconfig_delay", float("nan"))
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    with pytest.raises(ValueError, match="switch_reconfig_delay"):
        estimate_parallel_makespan_topology(qc, arch, LatencyModel())


def test_schedule_estimators_reject_boolean_n_qpus() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    object.__setattr__(cfg, "n_qpus", True)

    with pytest.raises(ValueError, match="n_qpus"):
        MultiQPUArchitecture(cfg)


def test_schedule_estimators_handle_zero_and_multi_qubit_ops_consistently() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits(), 1)
    qc.barrier()  # full-width directive: no gate time
    qc.ccx(0, 1, 2)  # multi-qubit op: modeled conservatively on first-qpu only
    qc.measure(0, 0)

    model = LatencyModel(oneq=1.0, twoq=5.0, swap=7.0)
    summary_linear = estimate_parallel_makespan(qc, arch, model)
    summary_layered = estimate_parallel_makespan_layered(qc, arch, model)

    assert summary_linear.remote_ops == 0
    assert summary_layered.remote_ops == 0
    assert summary_linear.makespan > 0.0
    assert summary_linear.makespan == pytest.approx(summary_layered.makespan)


def test_schedule_estimators_ignore_qubit_scoped_barrier_directives() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.barrier(0)  # single-qubit directive: no local gate time
    qc.barrier(0, 4)  # spans both QPUs but is a directive, not a remote op

    model = LatencyModel()
    summary_linear = estimate_parallel_makespan(qc, arch, model)
    summary_layered = estimate_parallel_makespan_layered(qc, arch, model)
    summary_topology = estimate_parallel_makespan_topology(qc, arch, model)

    assert summary_linear.remote_ops == 0
    assert summary_layered.remote_ops == 0
    assert summary_topology.remote_ops == 0
    assert summary_linear.makespan == 0.0
    assert summary_layered.makespan == 0.0
    assert summary_topology.makespan == 0.0
    assert summary_topology.remote_rounds == 0


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_loop_body_scope_markers_do_not_require_communication(jump: str) -> None:
    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=2.0)
    body = QuantumCircuit(arch.n_phys)
    body.x(0)
    body.x(arch.block)
    getattr(body, jump)()

    loop = QuantumCircuit(arch.n_phys)
    loop.for_loop(range(2), None, body, loop.qubits, [])
    scoped = loop.data[0].operation.blocks[0]
    assert len(scoped.data[-1].qubits) == arch.n_phys

    linear = estimate_parallel_makespan(scoped, arch, model)
    layered = estimate_parallel_makespan_layered(scoped, arch, model)
    topology = estimate_topology_schedule_plan(scoped, arch, model)
    for summary in (linear, layered, topology.summary):
        assert summary.makespan == 2.0
        assert summary.remote_ops == 0
    assert layered.steps == topology.summary.layers == 1
    assert audit_topology_schedule_plan(topology, arch, model, scoped) == ()

    entanglement = estimate_entanglement_schedule(scoped, arch, model)
    assert entanglement.makespan == 2.0
    assert entanglement.remote_gates == entanglement.epr_pairs == 0
    assert audit_entanglement_schedule(entanglement, scoped, arch, model) == ()


@pytest.mark.parametrize("unit", ["dt", "s"])
@pytest.mark.parametrize(
    "form",
    [
        "numeric",
        "subclass_numeric",
        "literal",
        "bound_parameter",
        "difference",
        "mixed_clock_zero",
        "mixed_clock_zero_comparison",
        "mixed_clock_order_comparison",
        "mixed_clock_opposite_signs",
        "product",
        "numpy_scalar",
        "numpy_boolean_scalar",
        "numpy_unsigned_scalar",
        "cast_to_float",
        "narrowed_zero",
        "boolean_zero",
        "uint_to_float_difference",
        "float_to_uint_difference",
        "narrow_uint_difference",
        "logical_not",
        "bitwise_not",
        "boolean_xor",
        "constant_predicate",
        "unsigned_truth_test",
        "uint_and",
        "uint_composed_or",
        "uint_xor",
        "uint_left_shift",
        "uint_right_shift",
        "uint_not",
        "dimensionless_ratio",
    ],
)
def test_zero_duration_delays_preserve_schedule_and_audit(unit: str, form: str) -> None:
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr, types

    from quport.schedule import (
        audit_entanglement_schedule,
        audit_topology_schedule_plan,
        estimate_entanglement_schedule,
        estimate_topology_schedule_plan,
    )

    class DelaySubclass(Delay):
        pass

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=20.0)
    if form == "subclass_numeric":
        delay = DelaySubclass(0, unit=unit)
    elif form == "difference":
        if unit == "dt":
            zero = expr.sub(expr.add(Duration.dt(3), Duration.dt(4)), Duration.dt(7))
        else:
            zero = expr.sub(Duration.us(1), Duration.ns(1000))
        delay = Delay(zero)
    elif form == "mixed_clock_zero":
        dt = expr.sub(Duration.dt(2), Duration.dt(2))
        wall = expr.sub(Duration.us(1), Duration.ns(1000))
        operands = (dt, wall) if unit == "dt" else (wall, dt)
        delay = Delay(expr.add(*operands))
    elif form.startswith("mixed_clock_"):
        duration = Duration.dt(3) if unit == "dt" else Duration.s(3.0)
        if form == "mixed_clock_zero_comparison":
            comparison = expr.not_equal(Duration.dt(0), Duration.ns(0))
        elif form == "mixed_clock_order_comparison":
            comparison = expr.greater(Duration.dt(0), Duration.ns(1))
        else:
            negative = expr.sub(Duration.ns(0), Duration.ns(1))
            comparison = expr.greater(negative, Duration.dt(1))
        delay = Delay(expr.mul(duration, expr.cast(comparison, types.Uint(1))))
    elif form == "product":
        magnitude = Duration.dt(3) if unit == "dt" else Duration.s(3.0)
        delay = Delay(expr.mul(magnitude, expr.sub(1.0, 1.0)))
    elif form in {"numpy_scalar", "numpy_boolean_scalar", "numpy_unsigned_scalar"}:
        import numpy as np

        duration = Duration.dt(3) if unit == "dt" else Duration.s(3.0)
        if form == "numpy_scalar":
            scalar = expr.lift(np.float64(0.0))
        elif form == "numpy_boolean_scalar":
            scalar = expr.cast(expr.Value(np.bool_(False), types.Bool()), types.Float())
        else:
            scalar = expr.Value(np.uint64(0), types.Uint(8))
        delay = Delay(expr.mul(duration, scalar))
    elif form in {"cast_to_float", "narrowed_zero", "boolean_zero"}:
        duration = Duration.dt(3) if unit == "dt" else Duration.s(3.0)
        if form == "boolean_zero":
            scalar = expr.cast(False, types.Uint(2))
        else:
            target = types.Float() if form == "cast_to_float" else types.Uint(1)
            scalar = expr.cast(expr.lift(0, types.Uint(64)), target)
        delay = Delay(expr.mul(duration, scalar))
    elif form in {
        "uint_to_float_difference",
        "float_to_uint_difference",
        "narrow_uint_difference",
    }:
        duration = Duration.dt(3) if unit == "dt" else Duration.s(3.0)
        if form == "uint_to_float_difference":
            scalar = expr.sub(expr.cast(3, types.Float()), 3.0)
        elif form == "float_to_uint_difference":
            scalar = expr.sub(expr.cast(3.0, types.Uint(8)), 3)
        else:
            scalar = expr.sub(expr.cast(expr.lift(3, types.Uint(64)), types.Uint(8)), 3)
        delay = Delay(expr.mul(duration, scalar))
    elif form in {
        "logical_not",
        "bitwise_not",
        "boolean_xor",
        "constant_predicate",
        "unsigned_truth_test",
    }:
        duration = Duration.dt(3) if unit == "dt" else Duration.s(3.0)
        if form == "logical_not":
            predicate = expr.logic_not(True)
        elif form == "bitwise_not":
            predicate = expr.bit_not(True)
        elif form == "boolean_xor":
            predicate = expr.bit_xor(True, True)
        elif form == "unsigned_truth_test":
            predicate = expr.logic_not(expr.cast(12, types.Bool()))
        else:
            predicate = expr.logic_and(True, expr.logic_or(expr.equal(1, 2), False))
        scalar = expr.cast(predicate, types.Float())
        delay = Delay(expr.mul(duration, scalar))
    elif form.startswith("uint_"):
        duration = Duration.dt(3) if unit == "dt" else Duration.s(3.0)
        if form == "uint_and":
            scalar = expr.bit_and(6, 1)
        elif form == "uint_composed_or":
            scalar = expr.bit_xor(expr.bit_or(2, 4), 6)
        elif form == "uint_xor":
            scalar = expr.bit_xor(expr.lift(42, types.Uint(8)), 42)
        elif form == "uint_left_shift":
            scalar = expr.bit_xor(expr.shift_left(expr.lift(3, types.Uint(8)), 2), 12)
        elif form == "uint_right_shift":
            scalar = expr.shift_right(1, 1)
        else:
            scalar = expr.bit_not(expr.lift(255, types.Uint(8)))
        delay = Delay(expr.mul(duration, scalar))
    elif form == "dimensionless_ratio":
        ratio_duration = Duration.ns(3) if unit == "dt" else Duration.dt(3)
        value = expr.lift(ratio_duration)
        ratio = expr.Binary(expr.Binary.Op.DIV, value, value, types.Float())
        zero = Duration.dt(0) if unit == "dt" else Duration.s(0.0)
        delay = Delay(expr.mul(zero, ratio))
    elif form == "literal":
        duration = Duration.dt(0) if unit == "dt" else Duration.s(0.0)
        delay = Delay(expr.lift(duration))
    elif form == "bound_parameter":
        parameter = Parameter("duration")
        delay = Delay((2 * parameter).bind({parameter: 0.0}), unit=unit)
    else:
        delay = Delay(0, unit=unit)

    def circuit(pad: bool) -> QuantumCircuit:
        qc = QuantumCircuit(arch.n_phys)
        qc.h(0)
        if pad:
            qc.append(delay, [0])
        qc.cx(0, 3)
        if pad:
            qc.append(delay, [0])
        qc.cx(0, 4)
        return qc

    reference, padded = circuit(False), circuit(True)
    for estimate in (estimate_parallel_makespan, estimate_parallel_makespan_layered):
        assert estimate(padded, arch, model) == estimate(reference, arch, model)
    topology = estimate_topology_schedule_plan(padded, arch, model)
    assert topology == estimate_topology_schedule_plan(reference, arch, model)
    assert audit_topology_schedule_plan(topology, arch, model, padded) == ()
    schedule = estimate_entanglement_schedule(padded, arch, model)
    assert schedule == estimate_entanglement_schedule(reference, arch, model)
    assert audit_entanglement_schedule(schedule, padded, arch, model) == ()
    assert padded.count_ops()["delay"] == 2


@pytest.mark.parametrize(
    ("offset", "shift", "mask", "expected"),
    [
        (1, 1, 0xFF, 2.0),  # Both paths shift to zero.
        (3, 3, 0xFF, 2.0),
        (1, 0, 0b10, 2.0),  # The mask clears their differing bit.
        (1, 0, 0xFF, 4.0),  # The exact result is still nonzero.
        (3, 2, 0xFF, 4.0),  # The native result is still nonzero.
    ],
)
def test_bitwise_duration_checks_both_paths_after_float_rounding(
    offset: int, shift: int, mask: int, expected: float
) -> None:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr, types

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=2.0)
    circuit = QuantumCircuit(arch.n_phys)
    # Subtracting after binary64 conversion leaves 0 or 4, instead of 1 or 3.
    start = expr.cast(2**53 + offset, types.Float())
    end = expr.cast(2**53, types.Float())
    word = expr.cast(expr.sub(start, end), types.Uint(8))
    factor = expr.bit_and(expr.shift_right(word, shift), mask)
    circuit.delay(expr.mul(Duration.dt(4), factor), 0)
    circuit.x(0)

    assert estimate_parallel_makespan(circuit, arch, model).makespan == expected
    assert estimate_parallel_makespan_layered(circuit, arch, model).makespan == expected
    topology = estimate_topology_schedule_plan(circuit, arch, model)
    assert topology.summary.makespan == expected
    assert audit_topology_schedule_plan(topology, arch, model, circuit) == ()
    result = estimate_entanglement_schedule(circuit, arch, model)
    assert result.makespan == expected
    assert audit_entanglement_schedule(result, circuit, arch, model) == ()


@pytest.mark.parametrize(
    ("operation", "expected"),
    [("and", 0), ("or", 3), ("xor", 3), ("not", 14), ("left", 4), ("right", 0)],
)
def test_bitwise_duration_recovers_when_a_divisor_rounds_to_zero(
    tmp_path: Path, operation: str, expected: int
) -> None:
    from fractions import Fraction

    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.schedule import _constant_duration_value

    width = types.Uint(4)
    large = float(2**53)
    divisor = expr.sub(expr.add(large, 1.0), large)
    word = expr.cast(expr.div(1.0, divisor), width)
    two = expr.Value(2, width)
    coefficient = {
        "and": expr.bit_and(word, two),
        "or": expr.bit_or(word, two),
        "xor": expr.bit_xor(two, word),
        "not": expr.bit_not(word),
        "left": expr.shift_left(two, word),
        "right": expr.shift_right(word, two),
    }[operation]
    assert _constant_duration_value(coefficient) == (Fraction(expected), None, None)

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel(oneq=20.0)
    mapped = QuantumCircuit(1)
    mapped.delay(expr.mul(Duration.ns(4), coefficient), 0)
    expected_makespan = model.oneq if expected else 0.0
    for estimate in _all_estimators():
        assert estimate(mapped, arch, model).makespan == expected_makespan  # type: ignore[operator]

    pytest.importorskip("qiskit_qasm3_import")
    compiled = compile_distributed(mapped, cfg, model, seed=0)
    assert compiled.schedule_plan.summary.makespan == expected_makespan
    path = tmp_path / "bitwise-delay.qasm"
    path.write_text(qasm3_text(compiled.physical_circuit), encoding="utf-8")
    (restored,) = _load_qasm_circuit(path).data
    assert (restored.operation.duration, restored.operation.unit) == (
        4 * expected,
        "ns",
    )


@pytest.mark.parametrize(
    ("case", "bits"),
    [
        ("zero", (0, 0)),
        ("one", (1, 1)),
        ("computed", (0, 0)),
        ("rounded-word", (0, 1)),
        ("rounded-index", (1, 0)),
        ("rounded-outside-clear", (0, None)),
        ("rounded-outside-set", (1, None)),
        ("rounded-index-divisor", (0, None)),
        ("rounded-word-divisor", (1, None)),
        ("outside", None),
    ],
)
def test_indexed_uint_bits_keep_exact_and_native_delay_timing(
    tmp_path: Path, case: str, bits: tuple[int, int | None] | None
) -> None:
    from fractions import Fraction

    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr, types

    from quport.schedule import _constant_duration_value

    word: expr.Expr = expr.Value(42, types.Uint(8))
    index: expr.Expr = expr.Value(int(case == "one"), types.Uint(4))
    if case == "computed":
        two = expr.Value(2, types.Uint(4))
        index = expr.add(two, two)
    elif case == "rounded-word":
        uint = types.Uint(64)
        stored = expr.cast(expr.Value(2**53 + 1, uint), types.Float())
        word = expr.bit_xor(expr.cast(stored, uint), expr.Value(1, uint))
    elif case == "rounded-index":
        large = float(2**53)
        index = expr.cast(expr.sub(expr.add(large, 1.0), large), types.Uint(4))
    elif case in ("rounded-outside-clear", "rounded-outside-set"):
        large = float(2**53)
        index = expr.cast(expr.sub(expr.add(large, 7.0), large), types.Uint(4))
        if case == "rounded-outside-set":
            word = expr.Value(170, types.Uint(8))
    elif case in ("rounded-index-divisor", "rounded-word-divisor"):
        large = float(2**53)
        divisor = expr.sub(expr.add(large, 1.0), large)
        if case == "rounded-index-divisor":
            index = expr.cast(expr.div(0.0, divisor), types.Uint(4))
        else:
            word = expr.cast(expr.div(1.0, divisor), types.Uint(8))
    elif case == "outside":
        index = expr.Value(8, types.Uint(4))
    bit = expr.index(word, index)
    coefficient = expr.cast(bit, types.Float())
    delay = expr.mul(Duration.ns(4), coefficient)
    assert _constant_duration_value(bit) == (
        (Fraction(bits[0]), bits[1], None) if bits is not None else None
    )

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel(oneq=20.0)
    mapped = QuantumCircuit(1)
    mapped.delay(delay, 0)
    zero = bits is not None and bits[0] == 0 and bits[1] in (0, None)
    expected = 0.0 if zero else model.oneq
    for estimate in _all_estimators():
        assert estimate(mapped, arch, model).makespan == expected  # type: ignore[operator]
    topology = estimate_topology_schedule_plan(mapped, arch, model)
    assert audit_topology_schedule_plan(topology, arch, model, mapped) == ()
    entanglement = estimate_entanglement_schedule(mapped, arch, model)
    assert audit_entanglement_schedule(entanglement, mapped, arch, model) == ()

    if bits is not None and bits[1] in (None, bits[0]):
        from qiskit.transpiler.exceptions import TranspilerError

        from quport.cli import _load_qasm_circuit
        from quport.compiler import compile_distributed
        from quport.distributed import qasm3_text

        pytest.importorskip("qiskit_qasm3_import")
        compiled = compile_distributed(mapped, cfg, model, seed=0)
        assert compiled.schedule_plan == topology
        destination = tmp_path / "indexed-delay.qasm"
        destination.write_text(qasm3_text(compiled.physical_circuit), encoding="utf-8")
        restored = _load_qasm_circuit(destination).data[0].operation
        assert (restored.duration, restored.unit) == (4 * bits[0], "ns")
        if case == "zero":
            invalid = QuantumCircuit(1)
            invalid.delay(expr.div(Duration.ns(4), coefficient), 0)
            with pytest.raises(TranspilerError, match="exact zero divisor"):
                compile_distributed(invalid, cfg, model, seed=0)


@pytest.mark.parametrize(
    ("numerator_unit", "denominator_unit"), [("dt", "ns"), ("ns", "dt")]
)
@pytest.mark.parametrize(("numerator", "denominator"), [(0, 3), (3, 2), (0, 0)])
def test_mixed_clock_duration_ratios_require_a_clock_only_when_nonzero(
    tmp_path: Path,
    numerator_unit: str,
    denominator_unit: str,
    numerator: int,
    denominator: int,
) -> None:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr, types
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel(oneq=2.0)
    left = expr.lift(getattr(Duration, numerator_unit)(numerator))
    right = expr.lift(getattr(Duration, denominator_unit)(denominator))
    ratio = expr.Binary(expr.Binary.Op.DIV, left, right, types.Float())
    circuit = QuantumCircuit(1)
    circuit.delay(expr.mul(Duration.ns(4), ratio), 0)
    circuit.x(0)
    proven_zero = numerator == 0 and denominator != 0
    expected = 2.0 if proven_zero else 4.0
    for estimate in _all_estimators():
        assert estimate(circuit, arch, model).makespan == expected  # type: ignore[operator]
    topology = estimate_topology_schedule_plan(circuit, arch, model)
    assert audit_topology_schedule_plan(topology, arch, model, circuit) == ()
    entanglement = estimate_entanglement_schedule(circuit, arch, model)
    assert audit_entanglement_schedule(entanglement, circuit, arch, model) == ()

    if proven_zero:
        pytest.importorskip("qiskit_qasm3_import")
        compiled = compile_distributed(circuit, cfg, model, seed=0)
        assert compiled.schedule_plan == topology
        destination = tmp_path / "mixed-clock-ratio.qasm"
        destination.write_text(qasm3_text(compiled.physical_circuit), encoding="utf-8")
        restored = _load_qasm_circuit(destination).data[0].operation
        assert (restored.duration, restored.unit) == (0, "ns")
    else:
        message = "exact zero divisor" if denominator == 0 else "SI units and dt unit"
        with pytest.raises(TranspilerError, match=message):
            compile_distributed(circuit, cfg, model, seed=0)


@pytest.mark.parametrize("residual", [0, 1])
def test_negated_mixed_clock_duration_cancels_before_timing(
    tmp_path: Path, residual: int
) -> None:
    from fractions import Fraction

    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.schedule import _mixed_duration_clock_totals

    mixed = expr.add(Duration.dt(2), Duration.ns(3))
    negate = getattr(expr.Unary.Op, "NEGATE", None)
    negative = (
        expr.Unary(negate, mixed, types.Duration())
        if negate is not None
        else expr.sub(Duration.dt(0), mixed)
    )
    duration = expr.add(expr.add(mixed, negative), Duration.dt(residual))
    assert _mixed_duration_clock_totals(duration) == {"dt": Fraction(residual), "s": 0}

    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel(oneq=2.0)
    circuit = QuantumCircuit(1)
    circuit.delay(duration, 0)
    circuit.x(0)
    expected = 4.0 if residual else 2.0
    for estimate in _all_estimators():
        assert estimate(circuit, arch, model).makespan == expected  # type: ignore[operator]
    topology = estimate_topology_schedule_plan(circuit, arch, model)
    assert audit_topology_schedule_plan(topology, arch, model, circuit) == ()
    entanglement = estimate_entanglement_schedule(circuit, arch, model)
    assert audit_entanglement_schedule(entanglement, circuit, arch, model) == ()

    pytest.importorskip("qiskit_qasm3_import")
    compiled = compile_distributed(circuit, cfg, model, seed=0)
    assert compiled.schedule_plan == topology
    path = tmp_path / "negated-mixed-duration.qasm"
    path.write_text(qasm3_text(compiled.physical_circuit), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    assert estimate_parallel_makespan(reloaded, arch, model).makespan == expected


@pytest.mark.parametrize("part", ["word", "offset"])
@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf")])
def test_nonfinite_literals_inside_timing_indices_are_diagnosed(
    part: str, nonfinite: float
) -> None:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr, types
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.compiler import compile_distributed

    uint = types.Uint(8)
    bad = expr.cast(nonfinite, uint)
    word = bad if part == "word" else expr.Value(42, uint)
    offset = bad if part == "offset" else expr.Value(0, uint)
    coefficient = expr.cast(expr.index(word, offset), types.Float())
    circuit = QuantumCircuit(1)
    circuit.delay(expr.mul(Duration.ns(4), coefficient), 0)
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    with pytest.raises(TranspilerError, match="finite duration literals"):
        compile_distributed(circuit, cfg, LatencyModel(), seed=0)


@pytest.mark.parametrize("case", ["literal", "rounds_in_range", "calibrated"])
@pytest.mark.parametrize("boxed", [False, True])
def test_timing_rejects_a_provably_out_of_range_bit_index(
    case: str, boxed: bool
) -> None:
    from qiskit.circuit import BoxOp, Delay, Duration, Parameter
    from qiskit.circuit.classical import expr, types
    from qiskit.transpiler import Target, TranspilerError

    from quport.compiler import compile_distributed
    from quport.distributed import _route_keeping_order

    width = 8
    offset: expr.Expr = expr.Value(width, types.Uint(4))
    if case == "rounds_in_range":
        width = 1
        large = float(2**53)
        offset = expr.cast(expr.sub(expr.add(large, 1.0), large), types.Uint(4))
    elif case == "calibrated":
        ratio = expr.Binary(
            expr.Binary.Op.DIV,
            expr.lift(Duration.s(width)),
            expr.lift(Duration.dt(1)),
            types.Float(),
        )
        offset = expr.cast(ratio, types.Uint(4))
    word = expr.Value(1, types.Uint(width))
    coefficient = expr.cast(expr.index(word, offset), types.Float())
    circuit = QuantumCircuit(1)
    duration = expr.mul(Duration.ns(4), coefficient)
    if boxed:
        circuit.append(BoxOp(QuantumCircuit(1), duration=duration, unit="expr"), [0])
    else:
        circuit.delay(duration, 0)

    with pytest.raises(
        TranspilerError, match=rf"out-of-range bit index for uint\[{width}\]"
    ):
        if case == "calibrated":
            target = Target(num_qubits=1, dt=1.0)
            target.add_instruction(Delay(Parameter("duration")), {(0,): None})
            target.add_instruction(BoxOp, name="box")
            _route_keeping_order(circuit, target=target, optimization_level=0)
        else:
            cfg = MultiQPUConfig(
                n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0
            )
            compile_distributed(circuit, cfg, LatencyModel(), seed=0)


@pytest.mark.parametrize("decisive", [False, True])
def test_timing_bit_index_validation_respects_short_circuiting(decisive: bool) -> None:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr, types

    from quport.compiler import compile_distributed

    bit = expr.index(expr.Value(1, types.Uint(8)), 8)
    operation = expr.logic_or if decisive else expr.logic_and
    coefficient = expr.cast(operation(decisive, bit), types.Float())
    circuit = QuantumCircuit(1)
    circuit.delay(expr.mul(Duration.ns(4), coefficient), 0)
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    model = LatencyModel(oneq=20.0)

    compiled = compile_distributed(circuit, cfg, model, seed=0)
    assert compiled.schedule_plan.summary.makespan == (model.oneq if decisive else 0)


@pytest.mark.parametrize("predicate", ["clock_dependent", "native_rounding"])
def test_mixed_clock_comparisons_keep_delays_that_are_not_proven_zero(
    predicate: str,
) -> None:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr, types

    if predicate == "clock_dependent":
        comparison = expr.equal(Duration.dt(1), Duration.ns(1))
    else:
        # Exactly one nanosecond, but the native sum loses the extra term.
        coarse = Duration.ns(10**17)
        wall = expr.sub(expr.add(coarse, Duration.ns(1)), coarse)
        comparison = expr.greater_equal(Duration.dt(0), wall)

    mapped = QuantumCircuit(1)
    mapped.delay(expr.mul(Duration.dt(5), expr.cast(comparison, types.Uint(1))), 0)
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    model = LatencyModel(oneq=3.0)

    for estimate in (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
        estimate_entanglement_schedule,
    ):
        assert estimate(mapped, arch, model).makespan == 3.0


@pytest.mark.parametrize(
    ("form", "zero"),
    [
        ("left_factor", True),
        ("right_factor", True),
        ("same_stretch", True),
        ("dt_addition", True),
        ("wall_time_addition", True),
        ("other_stretch", False),
        ("zero_divisor", False),
        ("mixed_units", True),
        ("mixed_units_right_factor", True),
        ("mixed_units_rounded_nonzero", False),
        ("mixed_units_zero_divisor", False),
        ("mixed_units_unknown", False),
    ],
)
def test_stretch_delay_scanning_only_skips_proven_zeros(form: str, zero: bool) -> None:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    from quport.schedule import (
        audit_entanglement_schedule,
        audit_topology_schedule_plan,
        estimate_entanglement_schedule,
        estimate_topology_schedule_plan,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=20.0)
    reference = QuantumCircuit(arch.n_phys)
    reference.h(0)
    reference.cx(0, 3)
    mapped = reference.copy()
    stretch = mapped.add_stretch("extension")
    if form == "left_factor":
        duration = expr.mul(0, stretch)
    elif form == "right_factor":
        duration = expr.mul(stretch, expr.sub(1, 1))
    elif form == "same_stretch":
        duration = expr.sub(stretch, stretch)
    elif form == "dt_addition":
        duration = expr.add(Duration.dt(0), expr.sub(stretch, stretch))
    elif form == "wall_time_addition":
        duration = expr.add(expr.mul(stretch, 0), Duration.ns(0))
    elif form == "other_stretch":
        duration = expr.sub(stretch, mapped.add_stretch("other"))
    elif form == "zero_divisor":
        duration = expr.mul(0, expr.div(stretch, 0))
    elif form == "mixed_units":
        duration = expr.mul(0, expr.sub(Duration.dt(1), Duration.ns(1)))
    else:
        mixed = expr.add(Duration.dt(1), Duration.ns(1))
        if form == "mixed_units_right_factor":
            duration = expr.mul(mixed, 0)
        elif form == "mixed_units_rounded_nonzero":
            large = float(2**53)
            lost = expr.sub(expr.add(large, 1.0), large)
            duration = expr.mul(expr.sub(1.0, lost), mixed)
        elif form == "mixed_units_zero_divisor":
            duration = expr.mul(expr.div(mixed, 0), 0)
        else:
            duration = expr.mul(expr.add(mixed, stretch), 0)
    mapped.delay(duration, 0)
    mapped.cx(0, 4)
    reference.cx(0, 4)

    for estimate in (estimate_parallel_makespan, estimate_parallel_makespan_layered):
        assert (
            estimate(mapped, arch, model) == estimate(reference, arch, model)
        ) is zero
    topology = estimate_topology_schedule_plan(mapped, arch, model)
    assert (topology == estimate_topology_schedule_plan(reference, arch, model)) is zero
    assert audit_topology_schedule_plan(topology, arch, model, mapped) == ()
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert (summary == estimate_entanglement_schedule(reference, arch, model)) is zero
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()


@pytest.mark.parametrize("padding", ["delay", "phase", "barrier", "zero_cost_gate"])
def test_entanglement_audit_ignores_untimed_operations_in_legacy_clock_tolerance(
    padding: str,
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    model = LatencyModel(oneq=1.0, swap=0.0)
    reference = QuantumCircuit(2)
    reference.x(0)
    reference.x(0)
    padded = reference.copy()
    for _ in range(4):
        if padding == "delay":
            padded.delay(expr.sub(Duration.dt(2), Duration.dt(2)), 0)
        elif padding == "phase":
            padded.append(GlobalPhaseGate(0.125), [])
        elif padding == "barrier":
            padded.barrier(0)
        else:
            padded.swap(0, 1)

    schedule = estimate_entanglement_schedule(reference, arch, model)
    assert estimate_entanglement_schedule(padded, arch, model) == schedule
    clock_ulp = ulp(schedule.makespan)
    legacy = replace(schedule, makespan=schedule.makespan - clock_ulp)
    assert audit_entanglement_schedule(legacy, reference, arch, model) == ()
    assert audit_entanglement_schedule(legacy, padded, arch, model) == ()

    forged = replace(schedule, makespan=schedule.makespan - 5 * clock_ulp)
    problems = audit_entanglement_schedule(forged, reference, arch, model)
    assert any("busiest single qubit" in problem for problem in problems)
    assert any("penalties the plan serialises" in problem for problem in problems)
    assert audit_entanglement_schedule(forged, padded, arch, model) == problems


@pytest.mark.parametrize(
    ("protocol", "side"), [("teleport", "root"), ("cat", "root"), ("cat", "host")]
)
def test_entanglement_audit_checks_peak_on_one_physical_source(
    protocol: str, side: str
) -> None:
    from dataclasses import replace

    from quport.aggregation import aggregate_remote_operations
    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=2)
    )
    model = LatencyModel(epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0)
    mapped = QuantumCircuit(arch.n_phys)
    first, second = (block.compute[0] for block in arch.all_blocks())
    if protocol == "teleport":
        mapped.swap(first, second)
    else:
        mapped.cx(first, second)
        mapped.x(first)
        mapped.cx(first, second)
    plan = aggregate_remote_operations(mapped, arch)
    assert [block.protocol for block in plan.blocks] == [protocol] * (
        1 if protocol == "teleport" else 2
    )
    block = plan.blocks[0]
    qpu = block.root_qpu if side == "root" else block.remote_qpu
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert summary.peak_ports_in_use[qpu] == 1
    assert summary.port_busy_time[qpu] == (20.0 if side == "root" else 40.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()

    # Two positive holds use the same physical root and must run in sequence.
    peak = list(summary.peak_ports_in_use)
    peak[qpu] = 2
    forged = replace(summary, peak_ports_in_use=tuple(peak))
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert problems == (
        f"QPU {qpu} reports a peak of 2 ports, but only 1 can overlap given "
        "its host holds and distinct source qubits",
    )


def test_entanglement_audit_accepts_overlapping_cat_holds_from_one_root() -> None:
    from dataclasses import replace

    from quport.aggregation import aggregate_remote_operations
    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=3, comm_qubits_per_qpu=2)
    )
    model = LatencyModel(epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0)
    mapped = QuantumCircuit(arch.n_phys)
    root = arch.block_of_qpu(0).compute[0]
    for target in arch.block_of_qpu(1).compute:
        mapped.cx(root, target)
    aggregate = aggregate_remote_operations(mapped, arch)
    (block,) = aggregate.blocks
    plan = replace(
        aggregate,
        blocks=(
            replace(block, gate_indices=(0, 2)),
            replace(block, gate_indices=(1,)),
        ),
        epr_pairs=2,
        peak_cat_copies=(0, 2),
    )
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert summary.peak_ports_in_use == (1, 2)
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()


def test_entanglement_audit_bounds_port_windows_at_the_reported_peak() -> None:
    from dataclasses import replace

    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=4,
            compute_qubits_per_qpu=3,
            comm_qubits_per_qpu=3,
            link_capacity=2,
        )
    )
    model = LatencyModel(
        twoq=0.0, epr_gen=100.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    hub = arch.block_of_qpu(0).compute
    first, second, third = [arch.block_of_qpu(qpu).compute[0] for qpu in (1, 2, 3)]
    mapped.cx(hub[0], first)
    mapped.cx(hub[1], second)
    mapped.cx(third, hub[2])
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 100.0
    assert summary.peak_ports_in_use == (3, 1, 1, 1)
    assert summary.port_busy_time[0] == 300.0
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    # 2 ports × 150 fits the total, but one port must take two whole holds.
    forged = replace(summary, makespan=150.0, peak_ports_in_use=(2, 1, 1, 1))
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert problems == (
        "makespan is 150.0, but QPU 0 needs at least 200.0 for its port holds on 2 ports",
    )

    serialised = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=2)
    assert serialised.makespan == 200.0
    assert serialised.peak_ports_in_use == forged.peak_ports_in_use
    assert audit_entanglement_schedule(serialised, mapped, arch, model) == ()


def test_reported_port_peak_preserves_legacy_subnormal_schedule() -> None:
    from dataclasses import replace

    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=4, compute_qubits_per_qpu=3, comm_qubits_per_qpu=3)
    )
    tick = ulp(0.0)
    model = LatencyModel(
        oneq=2 * tick,
        twoq=0.0,
        epr_gen=tick,
        epr_success_prob=0.75,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    hub = arch.block_of_qpu(0).compute
    first, second, third = [arch.block_of_qpu(qpu).compute[0] for qpu in (1, 2, 3)]
    mapped.x(hub[2])
    mapped.cx(third, hub[2])
    mapped.cx(hub[0], first)
    mapped.cx(hub[1], second)

    summary = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=2)
    assert summary.makespan == 3 * tick
    assert summary.peak_ports_in_use == (2, 1, 1, 1)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    # Legacy clocks rounded each transfer to one tick. The first host
    # hold waited two ticks for its local operand, overlapping both setup
    # holds on the other port.
    legacy = replace(
        summary,
        makespan=2 * tick,
        entanglement_time=3 * tick,
        port_busy_time=(4 * tick, tick, tick, tick),
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize("unit", ["dt", "s"])
def test_nonzero_duration_literals_still_count_as_modeled_work(unit: str) -> None:
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    model = LatencyModel(oneq=20.0)
    duration = Duration.dt(3) if unit == "dt" else Duration.s(3.0)
    literal = QuantumCircuit(1)
    literal.append(Delay(expr.lift(duration)), [0])
    for estimate in _all_estimators():
        summary = estimate(literal, arch, model)  # type: ignore[operator]
        assert summary.makespan == model.oneq


@pytest.mark.parametrize(
    ("case", "makespan", "claim"),
    [
        ("store", 120.0, 115.0),
        ("measurements", 120.0, 115.0),
        ("mixed", 120.0, 115.0),
        ("overhead", 125.0, 120.0),
        ("fractional", 1.2000000000000002, 1.15),
        ("one-root", 110.0, None),
        ("earlier-cut", 120.0, None),
    ],
)
def test_entanglement_audit_counts_feedforward_before_the_first_transfer(
    case: str, makespan: float, claim: float | None
) -> None:
    from dataclasses import replace

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=4, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2, link_capacity=1
        )
    )
    epr = 0.1 if case == "fractional" else 10.0
    model = LatencyModel(
        oneq=epr,
        twoq=0.0,
        epr_gen=epr,
        classical_rtt=0.0,
        remote_gate_overhead=epr / 2 if case == "overhead" else 0.0,
    )
    roots, hosts, measured, (worker, _) = (block.compute for block in arch.all_blocks())
    mapped = QuantumCircuit(arch.n_phys, 3)
    bits = mapped.clbits
    for _ in range(4):
        mapped.h(measured[0])
        if case == "measurements":
            mapped.h(measured[1])
    mapped.measure(measured[0], bits[0])
    if case == "measurements":
        mapped.measure(measured[1], bits[1])
        conditions = bits[:2]
    else:
        mapped.store(bits[1], bits[0])
        mapped.store(bits[2], bits[0])
        conditions = bits[1:]
    if case == "earlier-cut":
        # The cut already waits for the first measurement. Later work must
        # fit after the cut without charging for the measurement again.
        mapped.barrier(*roots, measured[0])
    prepared = 1 if case == "one-root" else 2
    for root, bit in zip(roots[:prepared], conditions[:prepared], strict=True):
        with mapped.if_test((bit, True)):
            mapped.x(root)

    pairs = list(zip(roots, hosts, strict=True))
    for root, host in reversed(pairs) if case == "one-root" else pairs:
        mapped.cx(root, host)
    if case == "mixed":
        mapped.barrier(roots[0], hosts[1], worker)
    else:
        mapped.barrier(*hosts, worker)
    for _ in range(4):
        mapped.h(worker)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if claim is not None:
        # Readout and conditional preparation precede both transfers. The
        # host barrier then waits for both transfers before the local work.
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but local work and link transfers ordered "
            f"by barriers need at least {makespan}",
        )
    if case == "fractional":
        previous = 0.0
        for _ in range(12):
            previous += epr
        legacy = replace(summary, makespan=previous)
        assert legacy.makespan == 1.2 < summary.makespan
        assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    "form",
    [
        "stretch",
        "symbolic",
        "mixed",
        "mixed_clock_rounded_zero",
        "mixed_clock_rounded_residue",
        "mixed_clock_interleaved_residue",
        "subtick",
        "lossy_nonzero_cast",
        "rounded_zero",
        "rounded_residue",
        "bool_to_float_rounded_residue",
        "float_literal_rounded_residue",
        "uint_to_float_rounded_residue",
        "uint_to_float_rounded_zero",
        "true_predicate",
        "stretch_predicate",
        "mixed_unit_predicate",
        "rounded_predicate",
        "uint_nonzero",
        "uint_left_overflow",
        "uint_large_expansion",
        "uint_rounded_operand",
    ],
)
def test_only_proven_zero_duration_expressions_are_ignored(form: str) -> None:
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr, types

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    model = LatencyModel(oneq=20.0)
    circuit = QuantumCircuit(1)
    if form == "stretch":
        delay = Delay(circuit.add_stretch("wait"))
    elif form == "symbolic":
        delay = Delay(2 * Parameter("duration"), unit="s")
    elif form == "mixed":
        delay = Delay(expr.add(Duration.dt(1), Duration.ns(1)))
    elif form == "mixed_clock_rounded_zero":
        delay = Delay(expr.add(Duration.dt(0), Duration.ns(ulp(0.0))))
    elif form in {"mixed_clock_rounded_residue", "mixed_clock_interleaved_residue"}:
        tick, large, small = Duration.dt(3), Duration.s(2.0**60), Duration.s(1)
        if form == "mixed_clock_rounded_residue":
            lost = expr.sub(expr.add(large, small), large)
            residue = expr.sub(small, lost)
            duration = expr.sub(expr.add(tick, residue), tick)
        else:
            lost = expr.sub(expr.add(expr.add(large, tick), small), large)
            duration = expr.sub(expr.add(tick, small), lost)
        delay = Delay(duration)
    elif form == "subtick":
        delay = Delay(expr.mul(Duration.dt(1), 0.25))
    elif form == "lossy_nonzero_cast":
        scalar = expr.cast(expr.lift(3, types.Uint(64)), types.Uint(1))
        delay = Delay(expr.mul(Duration.dt(1), scalar))
    elif form == "bool_to_float_rounded_residue":
        one = expr.cast(True, types.Float())
        two = expr.add(one, one)
        large = one
        for _ in range(53):
            large = expr.mul(large, two)
        # Arithmetic on Float operands rounds 2**53 + 1 back to 2**53.
        lost = expr.sub(expr.add(large, one), large)
        delay = Delay(expr.mul(Duration.ns(1), expr.sub(one, lost)))
    elif form == "float_literal_rounded_residue":
        one = expr.Value(1, types.Float())
        large = expr.Value(2**53, types.Float())
        lost = expr.sub(expr.add(large, one), large)
        delay = Delay(expr.mul(Duration.ns(1), expr.sub(one, lost)))
    elif form in {"uint_to_float_rounded_residue", "uint_to_float_rounded_zero"}:
        large = expr.cast(2**53 + 1, types.Float())
        delta = expr.sub(large, float(2**53))
        scalar = expr.sub(1.0, delta) if form.endswith("residue") else delta
        delay = Delay(expr.mul(Duration.ns(1), scalar))
    elif form.startswith("uint_"):
        if form == "uint_nonzero":
            scalar = expr.bit_xor(42, 43)
        elif form == "uint_left_overflow":
            scalar = expr.shift_left(expr.lift(1, types.Uint(1)), 1)
        elif form == "uint_rounded_operand":
            high = expr.cast(expr.cast(2**54 + 2, types.Float()), types.Uint(64))
            scalar = expr.bit_xor(expr.div(high, 2), 2**53 + 1)
        else:
            scalar = expr.shift_left(expr.lift(1, types.Uint(4096)), 2048)
        delay = Delay(expr.mul(Duration.ns(1), scalar))
    elif form.endswith("_predicate"):
        if form == "true_predicate":
            predicate = expr.logic_not(False)
        elif form == "stretch_predicate":
            predicate = expr.logic_not(
                expr.less(circuit.add_stretch("wait"), Duration.ns(1))
            )
        elif form == "mixed_unit_predicate":
            predicate = expr.not_equal(Duration.dt(1), Duration.ns(1))
        else:
            large = float(2**53)
            predicate = expr.greater(expr.add(large, 1.0), large)
        delay = Delay(expr.mul(Duration.ns(1), expr.cast(predicate, types.Float())))
    else:
        large, small = Duration.s(2.0**60), Duration.s(1)
        lost = expr.sub(expr.add(large, small), large)
        duration = lost if form == "rounded_zero" else expr.sub(small, lost)
        delay = Delay(duration)
    circuit.append(delay, [0])
    for estimate in _all_estimators():
        summary = estimate(circuit, arch, model)  # type: ignore[operator]
        assert summary.makespan == model.oneq


@pytest.mark.parametrize(
    ("width", "numerator", "denominator", "subtract", "ticks"),
    [
        (8, 1, 2, 0, 0),
        (8, 3, 2, 1, 0),
        (8, 3, 2, 0, 7),
        (60, (1 << 54) - 1, 1 << 54, 0, 0),
    ],
)
def test_uint_division_keeps_delay_timing_on_protocol_replay(
    tmp_path: Path,
    width: int,
    numerator: int,
    denominator: int,
    subtract: int,
    ticks: int,
) -> None:
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text
    from quport.protocol import build_telegate_circuit

    pytest.importorskip("qiskit_qasm3_import")
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(
        oneq=100, twoq=10, epr_gen=4, classical_rtt=0, remote_gate_overhead=0
    )
    uint = types.Uint(width)
    coefficient = expr.div(expr.lift(numerator, uint), expr.lift(denominator, uint))
    if subtract:
        coefficient = expr.sub(coefficient, expr.lift(subtract, uint))

    live = QuantumCircuit(arch.n_phys)
    live.cx(0, 3)
    live.append(Delay(expr.mul(Duration.dt(7), coefficient)), [0])
    live.cx(0, 4)
    reference = live.copy()
    reference.data[1] = reference.data[1].replace(operation=Delay(ticks))

    path = tmp_path / "uint-delay.qasm"
    path.write_text(qasm3_text(live), encoding="utf-8")
    for circuit in (live, _load_qasm_circuit(path)):
        for estimate in _all_estimators():
            assert estimate(circuit, arch, model) == estimate(reference, arch, model)
        topology = estimate_topology_schedule_plan(circuit, arch, model)
        assert audit_topology_schedule_plan(topology, arch, model, circuit) == ()
        entanglement = estimate_entanglement_schedule(circuit, arch, model)
        assert audit_entanglement_schedule(entanglement, circuit, arch, model) == ()
        assert entanglement.port_busy_time == (4.0, 124.0 if ticks else 24.0)
        for coherent in (False, True):
            protocol = build_telegate_circuit(circuit, arch, coherent=coherent)
            assert protocol.circuit.count_ops().get("barrier", 0) == (2 if ticks else 0)


@pytest.mark.parametrize(
    ("width", "residue", "makespan"),
    [(1027, 0, 0.0), (1027, 1, 20.0), (1024, 0, 20.0)],
)
def test_wide_uint_duration_arithmetic_preserves_exact_zero(
    width: int, residue: int, makespan: float
) -> None:
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr, types

    uint = types.Uint(width)
    operand = expr.Value(1 << 512, uint)
    product = expr.mul(operand, operand)
    scalar = expr.sub(expr.add(product, expr.Value(residue, uint)), product)
    circuit = QuantumCircuit(1)
    circuit.append(Delay(expr.mul(Duration.ns(1), scalar)), [0])

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    model = LatencyModel(oneq=20.0)
    for estimate in _all_estimators():
        summary = estimate(circuit, arch, model)  # type: ignore[operator]
        assert summary.makespan == makespan
    topology = estimate_topology_schedule_plan(circuit, arch, model)
    assert len(topology.layers) == int(makespan > 0)
    assert audit_topology_schedule_plan(topology, arch, model, circuit) == ()
    entanglement = estimate_entanglement_schedule(circuit, arch, model)
    assert audit_entanglement_schedule(entanglement, circuit, arch, model) == ()
    if makespan == 0.0:
        from quport.compiler import compile_distributed

        compiled = compile_distributed(circuit, arch.cfg, model, seed=0)
        assert compiled.schedule_plan == topology


@pytest.mark.parametrize(
    ("form", "magnitude", "clock"),
    [
        ("implicit-cancellation", 0, "s"),
        ("cast-cancellation", 0, "s"),
        ("ratio-cancellation", 0, "s"),
        ("implicit-zero", 0, "s"),
        ("ratio-si", 4, "s"),
        ("ratio-dt", 4, "dt"),
    ],
)
def test_recover_duration_after_converting_wide_uint_to_float(
    tmp_path: Path, form: str, magnitude: int, clock: str
) -> None:
    from fractions import Fraction

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr, types

    from quport.cli import _load_qasm_circuit
    from quport.compiler import compile_distributed
    from quport.distributed import qasm3_text
    from quport.schedule import _DURATION_SI_DIVISORS, _constant_duration_value

    operand = expr.Value(1 << 512, types.Uint(1027))
    product = expr.mul(operand, operand)
    as_float = expr.cast(product, types.Float())
    scaled = expr.mul(Duration.ns(1), product)
    cast_scaled = expr.mul(Duration.ns(1), as_float)
    ratio = expr.div(as_float, as_float)
    duration = {
        "implicit-cancellation": expr.sub(scaled, scaled),
        "cast-cancellation": expr.sub(cast_scaled, cast_scaled),
        "ratio-cancellation": expr.mul(Duration.ns(1), expr.sub(ratio, 1.0)),
        "implicit-zero": expr.mul(Duration.ns(0), product),
        "ratio-si": expr.mul(Duration.ns(4), ratio),
        "ratio-dt": expr.div(Duration.dt(4), ratio),
    }[form]
    expected = Fraction(magnitude, 10**9 if clock == "s" else 1)
    assert _constant_duration_value(duration) == (expected, None, clock)

    circuit = QuantumCircuit(1)
    circuit.append(Delay(duration), [0])
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    model = LatencyModel(oneq=20.0)
    compiled = compile_distributed(circuit, cfg, model, seed=0)
    assert compiled.schedule.makespan == (20.0 if magnitude else 0.0)
    assert compiled.physical_circuit.data[0].operation.duration == duration

    destination = tmp_path / "wide_uint_timing.qasm"
    source = qasm3_text(compiled.physical_circuit)
    assert str(1 << 512) not in source
    destination.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(destination).data[0].operation
    if isinstance(reloaded.duration, expr.Expr):
        proof = _constant_duration_value(reloaded.duration)
        assert proof is not None and proof[1] is not None
        assert (proof[0], proof[2]) == (expected, clock)
    elif clock == "dt":
        assert (reloaded.duration, reloaded.unit) == (magnitude, "dt")
    else:
        assert Fraction(reloaded.duration) / _DURATION_SI_DIVISORS[reloaded.unit] == (
            expected
        )


@pytest.mark.parametrize("invalid_literal", [False, True])
def test_duration_recovery_keeps_literal_and_divisor_errors(
    invalid_literal: bool,
) -> None:
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr, types
    from qiskit.transpiler.exceptions import TranspilerError

    from quport.compiler import compile_distributed

    if invalid_literal:
        scalar = expr.Value(float("inf"), types.Float())
        duration = expr.mul(Duration.ns(0), scalar)
        message = "must have finite duration literals"
    else:
        operand = expr.Value(1 << 512, types.Uint(1027))
        scalar = expr.cast(expr.mul(operand, operand), types.Float())
        duration = expr.div(Duration.ns(1), expr.sub(scalar, scalar))
        message = "exact zero divisor"
    circuit = QuantumCircuit(1)
    circuit.append(Delay(duration), [0])
    cfg = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    with pytest.raises(TranspilerError, match=message):
        compile_distributed(circuit, cfg, seed=0)


def test_exact_duration_survives_a_divisor_that_rounds_to_zero() -> None:
    from fractions import Fraction

    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr, types

    from quport.schedule import _constant_duration_value, _ExactDurationZeroDivisor

    large = float(2**53)
    divisor = expr.sub(expr.add(large, 1.0), large)
    assert _constant_duration_value(divisor) == (1, 0, None)
    assert _constant_duration_value(expr.div(Duration.ns(4), divisor)) == (
        Fraction(4, 10**9),
        None,
        "s",
    )
    quotient = expr.div(2.0, divisor)
    assert _constant_duration_value(quotient) == (2, None, None)
    assert _constant_duration_value(expr.div(Duration.dt(4), quotient)) == (
        2,
        None,
        "dt",
    )
    predicate = expr.greater(quotient, 1.0)
    assert _constant_duration_value(expr.cast(predicate, types.Float())) == (
        1,
        None,
        None,
    )
    assert _constant_duration_value(expr.cast(quotient, types.Uint(8))) == (
        2,
        None,
        None,
    )
    assert _constant_duration_value(expr.cast(quotient, types.Uint(1))) is None
    assert _constant_duration_value(expr.div(Duration.dt(4), 2.0)) == (2, 2, "dt")
    with pytest.raises(_ExactDurationZeroDivisor):
        _constant_duration_value(expr.div(Duration.dt(4), expr.sub(quotient, quotient)))


@pytest.mark.parametrize("unit", ["dt", "s", "mixed"])
@pytest.mark.parametrize(
    "clock_source", ["dt", "backend", "dt-over-backend", "target", "loop"]
)
def test_calibrated_timing_recovery_uses_the_effective_clock(
    clock_source: str, unit: str
) -> None:
    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr
    from qiskit.providers.fake_provider import GenericBackendV2

    from quport.distributed import _route_keeping_order

    clock = 0.25
    basis = ["cx", "delay"]
    large = float(2**53)
    divisor = expr.sub(expr.add(large, 1.0), large)
    tick = Duration.dt(1) if unit == "dt" else Duration.s(clock)
    half = expr.div(tick, expr.mul(2.0, divisor))
    offset = expr.div(Duration.dt(1) if unit == "mixed" else tick, float(2**54))
    source = QuantumCircuit(2)
    source.delay(expr.add(half, offset), 0)
    source.cx(0, 1)
    options: dict[str, object] = {}
    if clock_source == "loop":
        with source.for_loop(range(1)):
            source.break_loop()
        options.update(dt=clock, basis_gates=basis)
    elif clock_source == "backend":
        options["backend"] = GenericBackendV2(2, dt=clock, basis_gates=basis)
    else:
        options["dt"] = clock
        if clock_source != "dt":
            options["backend"] = GenericBackendV2(2, dt=2 * clock, basis_gates=basis)
        if clock_source == "target":
            options["dt"] = 2 * clock
            options["target"] = GenericBackendV2(2, dt=clock, basis_gates=basis).target

    result = _route_keeping_order(
        source, optimization_level=0, seed_transpiler=0, **options
    )
    (delay,) = (item.operation for item in result.data if type(item.operation) is Delay)
    assert (delay.duration, delay.unit) == (1, "dt")


@pytest.mark.parametrize("literal", [False, True])
def test_calibrated_fractional_delay_rounds_once_before_native_timing(
    tmp_path: Path, literal: bool
) -> None:
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.transpiler import Target

    from quport.cli import _load_qasm_circuit
    from quport.distributed import _route_keeping_order, qasm3_text

    pytest.importorskip("qiskit_qasm3_import")
    delay = Delay(1.75, unit="s") if literal else Delay(expr.div(Duration.dt(7), 4.0))
    circuit = QuantumCircuit(1)
    circuit.append(delay, [0])
    target = Target(num_qubits=1, dt=1.0)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})

    routed = _route_keeping_order(circuit, target=target, optimization_level=0)
    path = tmp_path / "fractional-delay.qasm"
    path.write_text(qasm3_text(routed), encoding="utf-8")
    for result in (routed, _load_qasm_circuit(path)):
        restored = result.data[0].operation
        assert (restored.duration, restored.unit) == (2, "dt")


@pytest.mark.parametrize("scope", ["delay", "boxed_delay", "box_duration"])
@pytest.mark.parametrize(
    ("offset", "divisor", "negative"),
    [(0, 1.0, True), (1, 1.0, True), (0, 4.0, False)],
)
def test_calibrated_timing_checks_negative_ticks_before_native_rounding(
    scope: str, offset: int, divisor: float, negative: bool
) -> None:
    from qiskit.circuit import BoxOp, Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import XGate
    from qiskit.transpiler import Target, TranspilerError

    from quport.distributed import _route_keeping_order

    clock = 0.125
    large = Duration.s(2.0**51)
    # Native arithmetic drops the two ticks when converting the larger SI
    # term. The exact result can be negative even if the native count is zero.
    lost_ticks = expr.sub(expr.add(large, Duration.dt(2)), large)
    duration = expr.sub(Duration.dt(offset), expr.div(lost_ticks, divisor))
    circuit = QuantumCircuit(1)
    if scope == "delay":
        circuit.delay(duration, 0)
    elif scope == "boxed_delay":
        with circuit.box():
            circuit.delay(duration, 0)
    else:
        with circuit.box(duration=duration, unit="expr"):
            circuit.x(0)

    target = Target(num_qubits=1, dt=clock)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    target.add_instruction(XGate(), {(0,): None})
    target.add_instruction(BoxOp, name="box")
    if negative:
        with pytest.raises(TranspilerError, match="resolves to a negative duration"):
            _route_keeping_order(
                circuit, target=target, optimization_level=0, seed_transpiler=0
            )
        return

    routed = _route_keeping_order(
        circuit, target=target, optimization_level=0, seed_transpiler=0
    )
    operation = routed.data[0].operation
    if scope == "delay":
        assert (operation.duration, operation.unit) == (0, "dt")
    else:
        if scope == "boxed_delay":
            operation = operation.body.data[0].operation
        assert (operation.duration, operation.unit) == (duration, "expr")


@pytest.mark.parametrize(
    ("form", "clock", "ticks"),
    [
        ("integer", 1.0, 2**53 + 1),
        ("quotient", 1.0, 2**53 + 1),
        ("tie", 1.0, 2**54 + 2),
        ("si", 1.0, 2**53 + 1),
        ("si", float(2**54), 1),
        ("mixed", 1.0, 2**53 + 1),
        ("literal", 0.3, 15_011_998_757_901_657),
        ("signed-limit", 1.0, 2**63 - 1),
    ],
)
def test_calibrated_wide_delays_keep_exact_ticks(
    tmp_path: Path, form: str, clock: float, ticks: int
) -> None:
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.transpiler import Target

    from quport.cli import _load_qasm_circuit
    from quport.distributed import _route_keeping_order, qasm3_text

    if form == "literal":
        delay = Delay(float(2**52 + 1), unit="s")
    else:
        duration = {
            "integer": expr.add(Duration.dt(2**53), Duration.dt(1)),
            "quotient": expr.div(Duration.dt(2**53 + 1), 1.0),
            "tie": expr.add(Duration.dt(2**54 + 1), expr.div(Duration.dt(1), 2.0)),
            "si": expr.add(Duration.s(float(2**53)), Duration.s(1.0)),
            "mixed": expr.add(Duration.dt(2**53), Duration.s(1.0)),
            "signed-limit": expr.div(Duration.dt(2**63 - 1), 1.0),
        }[form]
        delay = Delay(duration)
    source = QuantumCircuit(1)
    source.append(delay, [0])
    target = Target(num_qubits=1, dt=clock)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    routed = _route_keeping_order(source, target=target, optimization_level=0)
    operation = routed.data[0].operation
    assert (operation.duration, operation.unit) == (ticks, "dt")
    pytest.importorskip("qiskit_qasm3_import")
    destination = tmp_path / "wide_ticks.qasm"
    destination.write_text(qasm3_text(routed), encoding="utf-8")
    operation = _load_qasm_circuit(destination).data[0].operation
    assert (operation.duration, operation.unit) == (ticks, "dt")


@pytest.mark.parametrize("ticks", [2**53 + 1, 2**62 + 1, 2**63 - 1])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("recover", [False, True])
def test_routing_and_openqasm_preserve_wide_box_ticks(
    tmp_path: Path, ticks: int, nested: bool, recover: bool
) -> None:
    from qiskit.circuit import BoxOp, Duration, ForLoopOp
    from qiskit.circuit.classical import expr, types
    from qiskit.circuit.library import XGate
    from qiskit.transpiler import Target

    from quport.cli import _load_qasm_circuit
    from quport.distributed import _route_keeping_order, qasm3_text
    from quport.pipeline import transpile_baseline

    box_body = QuantumCircuit(1)
    box_body.x(0)
    if recover:
        scalar = expr.cast(True, types.Uint(1))
        box = BoxOp(
            box_body, duration=expr.mul(Duration.dt(ticks), scalar), unit="expr"
        )
    else:
        box = BoxOp(box_body, duration=ticks, unit="dt")

    circuit = QuantumCircuit(1)
    if nested:
        body = QuantumCircuit(1)
        body.append(box, [0])
        circuit.append(ForLoopOp(range(2), None, body), [0])
    else:
        circuit.append(box, [0])
    if recover:
        target = Target(num_qubits=1, dt=1.0)
        target.add_instruction(XGate(), {(0,): None})
        target.add_instruction(BoxOp, name="box")
        target.add_instruction(ForLoopOp, name="for_loop")
        routed = _route_keeping_order(circuit, target=target, optimization_level=0)
    else:
        config = MultiQPUConfig(
            n_qpus=1,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=0,
            optimization_level=0,
        )
        routed = transpile_baseline(circuit, config, seed=0).mapped_circuit

    pytest.importorskip("qiskit_qasm3_import")
    rendered = qasm3_text(routed)
    assert f"box[{ticks}dt]" in rendered
    path = tmp_path / "box_ticks.qasm"
    path.write_text(rendered, encoding="utf-8")
    for result in (routed, _load_qasm_circuit(path)):
        box = result.data[0].operation
        if nested:
            box = box.blocks[0].data[0].operation
        assert isinstance(box, BoxOp)
        if isinstance(box.duration, expr.Value):
            literal = box.duration.value
            assert isinstance(literal, Duration)
            assert (literal.value(), literal.unit()) == (ticks, "dt")
        else:
            assert (box.duration, box.unit) == (ticks, "dt")


@pytest.mark.parametrize(
    ("spelling", "divisor"), [("s", 1), ("ns", 10**9), ("µs", 10**6)]
)
@pytest.mark.parametrize("magnitude", [2**53 + 1, 2**70 + 1, 2**109 + 2**55 + 1])
def test_wide_si_literals_preserve_exact_delays_and_box_durations(
    tmp_path: Path, spelling: str, divisor: int, magnitude: int
) -> None:
    from fractions import Fraction

    from qiskit.circuit import BoxOp, Delay, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import XGate
    from qiskit.transpiler import Target

    from quport.cli import _load_qasm_circuit
    from quport.distributed import _route_keeping_order, qasm3_text
    from quport.schedule import _DURATION_SI_DIVISORS, _constant_duration_value

    pytest.importorskip("qiskit_qasm3_import")
    exact = Fraction(magnitude, divisor)
    digits = str(magnitude)
    exponent_spelling = f"{digits[0]}.{digits[1:]}e{len(digits) - 1}"
    path = tmp_path / "wide_si.qasm"
    path.write_text(
        "OPENQASM 3.0;\n"
        'include "stdgates.inc";\n'
        "qubit q;\n"
        f"delay[{magnitude}{spelling}] q;\n"
        f"box[{exponent_spelling}{spelling}] {{ x q; }}\n"
        f"delay[{magnitude}{spelling} - {magnitude - 1}{spelling}] q;\n",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(path)
    target = Target(num_qubits=1)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    target.add_instruction(XGate(), {(0,): None})
    target.add_instruction(BoxOp, name="box")

    def values(source: QuantumCircuit) -> list[Fraction]:
        exact_values = []
        for instruction in source.data:
            operation = instruction.operation
            assert isinstance(operation, (Delay, BoxOp))
            if isinstance(operation.duration, expr.Expr):
                result = _constant_duration_value(operation.duration)
                assert result is not None and result[2] == "s"
                exact_values.append(result[0])
            else:
                exact_values.append(
                    Fraction(operation.duration) / _DURATION_SI_DIVISORS[operation.unit]
                )
        return exact_values

    routed = _route_keeping_order(circuit, target=target, optimization_level=0)
    path.write_text(qasm3_text(routed), encoding="utf-8")
    for result in (circuit, routed, _load_qasm_circuit(path)):
        assert values(result) == [exact, exact, Fraction(1, divisor)]


@pytest.mark.parametrize(("unit", "divisor"), [("ns", 10**9), ("ps", 10**12)])
def test_wide_native_si_durations_keep_the_input_count(
    tmp_path: Path, unit: str, divisor: int
) -> None:
    from fractions import Fraction

    from qiskit.circuit.classical import expr

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text
    from quport.pipeline import transpile_baseline
    from quport.schedule import _constant_duration_value

    pytest.importorskip("qiskit_qasm3_import")
    magnitude = 2**53 + 1
    circuit = QuantumCircuit(1)
    circuit.delay(magnitude, 0, unit=unit)
    with circuit.box(duration=magnitude, unit=unit):
        circuit.x(0)
    if any(item.operation.duration != magnitude for item in circuit.data):
        pytest.skip("This SDK rounds native numeric SI durations at construction")

    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    routed = transpile_baseline(circuit, config, seed=0).mapped_circuit
    assert [(item.operation.duration, item.operation.unit) for item in routed.data] == [
        (magnitude, unit),
        (magnitude, unit),
    ]
    path = tmp_path / "native_si.qasm"
    path.write_text(qasm3_text(routed), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    for instruction in loaded.data:
        assert isinstance(instruction.operation.duration, expr.Expr)
        result = _constant_duration_value(instruction.operation.duration)
        assert result is not None and result[2] == "s"
        assert result[0] == Fraction(magnitude, divisor)


def test_saved_wide_si_box_matches_legacy_integer_timing(tmp_path: Path) -> None:
    from dataclasses import replace
    from fractions import Fraction

    from quport.cli import _load_qasm_circuit
    from quport.distributed import reassemble_distributed_program, split_into_qpus
    from quport.schedule import _constant_duration_value

    pytest.importorskip("qiskit_qasm3_import")
    magnitude = 2**53 + 1
    source = tmp_path / "legacy_wide_si.qasm"
    source.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; '
        f"box[{magnitude}ns] {{ cx q[0], q[1]; }}",
        encoding="utf-8",
    )
    mapped = _load_qasm_circuit(source)
    architecture = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(mapped, architecture)
    (remote,) = program.remote_ops
    assert remote.control is not None
    legacy = replace(
        remote,
        control={**remote.control, "box_duration": {"value": magnitude, "unit": "ns"}},
    )
    restored = reassemble_distributed_program(
        mapped, program.local_circuits, [legacy], architecture
    )
    result = _constant_duration_value(restored.data[0].operation.duration)
    assert result is not None and result[0] == Fraction(magnitude, 10**9)

    changed = replace(
        remote,
        control={
            **remote.control,
            "box_duration": {"value": magnitude + 2, "unit": "ns"},
        },
    )
    with pytest.raises(ValueError, match="box duration"):
        reassemble_distributed_program(
            mapped, program.local_circuits, [changed], architecture
        )


@pytest.mark.parametrize("literal", [False, True])
def test_calibrated_delays_reject_counts_outside_signed_tick_range(
    literal: bool,
) -> None:
    from qiskit.circuit import Delay, Duration, Parameter
    from qiskit.circuit.classical import expr
    from qiskit.transpiler import Target, TranspilerError

    from quport.distributed import _route_keeping_order

    delay = (
        Delay(float(2**63), unit="s")
        if literal
        else Delay(expr.add(Duration.dt(2**63 - 1), Duration.dt(1)))
    )
    source = QuantumCircuit(1)
    source.append(delay, [0])
    target = Target(num_qubits=1, dt=1.0)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    with pytest.raises(
        TranspilerError, match="cannot be represented for native timing"
    ):
        _route_keeping_order(source, target=target, optimization_level=0)


@pytest.mark.parametrize(
    ("operand", "ticks"),
    [
        ("uint[3](2.5)", 20),
        ("uint[3](7.75)", 70),
        ("uint[3](0.5)", 0),
        ("uint[3](-0.5)", 0),
        ("float[64](bool(-2.5))", 10),
        ("(float[64](bool(2.5)) - 1.0)", 0),
    ],
)
def test_float_cast_durations_round_trip_with_their_typed_values(
    tmp_path: Path, operand: str, ticks: int
) -> None:
    from qiskit.circuit import Delay, Parameter
    from qiskit.transpiler import Target

    from quport.cli import _load_qasm_circuit
    from quport.distributed import _route_keeping_order, qasm3_text

    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "cast-duration.qasm"
    path.write_text(
        f"OPENQASM 3.1; qubit[2] q; delay[10dt * {operand}] q[0];",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(path)
    portable = qasm3_text(circuit)
    assert f"delay[{ticks}dt] q[0];" in portable
    path.write_text(portable, encoding="utf-8")

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    model = LatencyModel(oneq=20.0)
    target = Target(num_qubits=2, dt=1.0)
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    expected_makespan = model.oneq if ticks else 0.0
    for source in (circuit, _load_qasm_circuit(path)):
        for estimate in _all_estimators():
            assert estimate(source, arch, model).makespan == expected_makespan
        routed = _route_keeping_order(source, target=target, optimization_level=0)
        operation = routed.data[0].operation
        assert (operation.duration, operation.unit) == (ticks, "dt")


@pytest.mark.parametrize("cast", ["boolean", "unsigned"])
def test_float_timing_casts_track_rounded_and_exact_inputs_separately(
    cast: str,
) -> None:
    from fractions import Fraction

    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr, types

    from quport.schedule import _constant_duration_value, _is_zero_delay

    large = float(2**53)
    rounded_away = expr.sub(expr.add(large, 1.0), large)
    scalar = expr.cast(expr.sub(1.0, rounded_away), types.Float())
    numeric = expr.cast(scalar, types.Bool() if cast == "boolean" else types.Uint(2))
    duration = expr.mul(Duration.dt(10), expr.cast(numeric, types.Float()))
    assert _constant_duration_value(duration) == (Fraction(0), 10, "dt")
    assert not _is_zero_delay(Delay(duration))


def test_an_exact_zero_with_no_native_result_is_a_schedule_noop() -> None:
    from fractions import Fraction

    from qiskit.circuit import Delay, Duration
    from qiskit.circuit.classical import expr

    from quport.schedule import _constant_duration_value

    large = float(2**53)
    divisor = expr.sub(expr.add(large, 1.0), large)
    duration = expr.div(Duration.dt(0), divisor)
    assert _constant_duration_value(duration) == (0, None, "dt")
    assert _constant_duration_value(expr.add(duration, Duration.ns(3))) == (
        Fraction(3, 10**9),
        None,
        "s",
    )
    assert _constant_duration_value(expr.sub(Duration.ns(3), duration)) == (
        Fraction(3, 10**9),
        None,
        "s",
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    model = LatencyModel(oneq=20.0)
    circuit = QuantumCircuit(1)
    circuit.append(Delay(duration), [0])
    for estimate in _all_estimators():
        summary = estimate(circuit, arch, model)  # type: ignore[operator]
        assert summary.makespan == 0.0


@pytest.mark.parametrize("form", ["with_stretch", "inside_sum", "mixed_clocks"])
@pytest.mark.parametrize("rounded_nonzero", [False, True])
def test_exact_zero_divisor_validation_does_not_depend_on_its_numerator(
    form: str, rounded_nonzero: bool
) -> None:
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    from quport.schedule import _constant_duration_value, _ExactDurationZeroDivisor

    owner = QuantumCircuit(1)
    gap = owner.add_stretch("gap")
    zero: expr.Expr | float = 0.0
    if rounded_nonzero:
        large = float(2**53)
        lost = expr.sub(expr.add(large, 1.0), large)
        zero = expr.sub(1.0, lost)
        assert _constant_duration_value(zero) == (0, 1, None)
    if form == "with_stretch":
        duration = expr.div(expr.add(gap, Duration.ns(1)), zero)
    elif form == "inside_sum":
        duration = expr.add(Duration.ns(1), expr.div(gap, zero))
    else:
        duration = expr.div(expr.add(Duration.ns(1), Duration.dt(1)), zero)
    assert _constant_duration_value(duration) is None
    with pytest.raises(_ExactDurationZeroDivisor):
        _constant_duration_value(duration, validate=True)


def test_topology_estimator_rejects_boolean_comm_ports() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
    )
    object.__setattr__(cfg, "comm_qubits_per_qpu", True)

    with pytest.raises(ValueError, match="comm_qubits_per_qpu"):
        MultiQPUArchitecture(cfg)


def test_schedule_estimators_accept_int_subclasses_for_n_qpus() -> None:
    class FancyInt(int):
        pass

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    object.__setattr__(cfg, "n_qpus", FancyInt(2))
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    model = LatencyModel()
    for estimator in (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
    ):
        summary = estimator(qc, arch, model)
        assert summary.makespan > 0


def test_topology_estimator_penalizes_zero_link_capacity() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
        link_capacity=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 1
    assert summary.remote_rounds == 1
    assert summary.makespan >= UNSCHEDULABLE_PENALTY


def test_topology_estimator_scales_zero_link_capacity_penalty_for_many_ops() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=2,
        inter_topology="ring",
        link_capacity=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 5)
    qc.cx(1, 6)
    qc.cx(2, 7)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 3
    assert summary.remote_rounds == 3
    assert summary.makespan >= 3e9


def test_topology_estimator_rejects_invalid_async_overlap() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        async_overlap=0.5,
    )
    object.__setattr__(cfg, "async_overlap", float("nan"))
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    with pytest.raises(ValueError, match="async_overlap"):
        estimate_parallel_makespan_topology(qc, arch, LatencyModel())


def test_topology_estimator_rejects_boolean_async_overlap() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        async_overlap=0.5,
    )
    object.__setattr__(cfg, "async_overlap", True)
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    with pytest.raises(ValueError, match="async_overlap"):
        estimate_parallel_makespan_topology(qc, arch, LatencyModel())


def test_topology_estimator_rejects_non_boolean_async_classical() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        async_classical=True,
    )
    object.__setattr__(cfg, "async_classical", "yes")
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    with pytest.raises(ValueError, match="async_classical"):
        estimate_parallel_makespan_topology(qc, arch, LatencyModel())


def test_topology_estimator_ignores_switch_reconfig_delay_on_non_switch_topology() -> (
    None
):
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
        switch_reconfig_delay=0.0,
    )
    object.__setattr__(cfg, "switch_reconfig_delay", float("nan"))
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())
    assert summary.remote_ops == 1
    assert summary.remote_rounds == 1


def test_topology_estimator_ignores_switch_pair_budget_on_non_switch_topology() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
        switch_parallel_links=1,
    )
    object.__setattr__(cfg, "switch_parallel_links", float("nan"))
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())
    assert summary.remote_ops == 1
    assert summary.remote_rounds == 1


def test_layered_estimator_rejects_boolean_comm_ports() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    object.__setattr__(cfg, "comm_qubits_per_qpu", True)

    with pytest.raises(ValueError, match="comm_qubits_per_qpu"):
        MultiQPUArchitecture(cfg)


def test_layered_estimator_scales_penalty_when_ports_unavailable() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)
    qc.cx(1, 3)

    summary = estimate_parallel_makespan_layered(qc, arch, LatencyModel())

    assert summary.remote_ops == 2
    assert summary.makespan >= 2e9


def test_layered_estimator_penalty_does_not_hide_large_local_work() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    # Independent local and remote two-qubit operations can co-appear in one layer.
    qc.cx(1, 2)
    qc.cx(0, 3)

    model = LatencyModel(twoq=2e9)
    summary = estimate_parallel_makespan_layered(qc, arch, model)

    assert summary.remote_ops == 1
    assert summary.makespan >= 2e9


def test_topology_estimator_no_port_penalty_keeps_large_local_layer_time() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    # Local and remote op can occur in the same layer (disjoint qubits).
    qc.cx(1, 2)
    qc.cx(0, 3)

    model = LatencyModel(twoq=2e9)
    summary = estimate_parallel_makespan_topology(qc, arch, model)

    assert summary.remote_ops == 1
    assert summary.remote_rounds == 1
    assert summary.makespan >= 2e9


def test_topology_estimator_zero_link_penalty_keeps_large_local_layer_time() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
        link_capacity=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(1, 2)
    qc.cx(0, 4)

    model = LatencyModel(twoq=2e9)
    summary = estimate_parallel_makespan_topology(qc, arch, model)

    assert summary.remote_ops == 1
    assert summary.remote_rounds == 1
    assert summary.makespan >= 2e9


def test_schedule_estimators_ignore_zero_qubit_instructions() -> None:
    from qiskit.circuit import Instruction

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)
    qc.append(Instruction("global_note", 0, 0, []), [], [])

    model = LatencyModel()
    base = estimate_parallel_makespan(qc, arch, model)
    layered = estimate_parallel_makespan_layered(qc, arch, model)
    topo = estimate_parallel_makespan_topology(qc, arch, model)

    assert base.remote_ops == 1
    assert layered.remote_ops == 1
    assert topo.remote_ops == 1
    assert base.makespan > 0.0
    assert layered.makespan > 0.0
    assert topo.makespan > 0.0


def test_schedule_estimators_handle_zero_qubit_only_circuits() -> None:
    from qiskit.circuit import Instruction

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.append(Instruction("global_note", 0, 0, []), [], [])

    model = LatencyModel()
    base = estimate_parallel_makespan(qc, arch, model)
    layered = estimate_parallel_makespan_layered(qc, arch, model)
    topo = estimate_parallel_makespan_topology(qc, arch, model)

    assert base.remote_ops == 0
    assert layered.remote_ops == 0
    assert topo.remote_ops == 0
    assert base.makespan == 0.0
    assert layered.makespan == 0.0
    assert topo.makespan == 0.0


def test_schedule_estimators_accept_non_builtin_integral_qpu_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    monkeypatch.setattr(arch, "qpu_of_phys", lambda i: np.int64(i // 2))

    for estimator in (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
    ):
        summary = estimator(qc, arch, LatencyModel())
        assert summary.makespan > 0


@pytest.mark.parametrize(
    "mapping_value,error_pattern",
    [
        (2, r"out-of-range QPU"),
        (-1, r"out-of-range QPU"),
        (0.5, r"must return an integer"),
        (True, r"must return an integer"),
    ],
)
def test_schedule_estimators_reject_invalid_qpu_mapping_values(
    monkeypatch: pytest.MonkeyPatch,
    mapping_value: object,
    error_pattern: str,
) -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    monkeypatch.setattr(arch, "qpu_of_phys", lambda _i: mapping_value)

    for estimator in (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
    ):
        with pytest.raises(ValueError, match=error_pattern):
            estimator(qc, arch, LatencyModel())


def test_schedule_estimators_reject_wires_beyond_the_physical_device() -> None:
    class CustomOwnerArchitecture(MultiQPUArchitecture):
        def qpu_of_phys(self, physical: int) -> int:
            return 0 if physical >= self.n_phys else super().qpu_of_phys(physical)

    arch = CustomOwnerArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    qc = QuantumCircuit(arch.n_phys + 1)
    qc.x(arch.n_phys)

    for estimator in (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
        estimate_entanglement_schedule,
    ):
        with pytest.raises(ValueError, match="physical qubit index out of range"):
            estimator(qc, arch, LatencyModel())


def test_topology_estimator_treats_single_port_clos_as_ring_not_switch() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="clos",
        switch_parallel_links=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    summary = estimate_parallel_makespan_topology(qc, arch, LatencyModel())

    assert summary.remote_ops == 1
    assert summary.remote_rounds == 1
    assert summary.makespan < UNSCHEDULABLE_PENALTY


def test_topology_schedule_plan_exposes_round_trace() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=2,
        inter_topology="switch",
        link_capacity=2,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 4)
    qc.cx(1, 5)

    plan = estimate_topology_schedule_plan(qc, arch, LatencyModel())

    assert plan.summary.remote_ops == 2
    assert plan.summary.remote_rounds == 1
    assert len(plan.layers) == plan.summary.layers
    remote_layers = [layer for layer in plan.layers if layer.remote_ops]
    assert len(remote_layers) == 1
    round_trace = remote_layers[0].remote_rounds[0]
    assert round_trace.qpu_pairs == ((0, 1), (0, 1))
    assert round_trace.qpu_ports_used == (2, 2)
    assert round_trace.unschedulable_ops == 0


def test_topology_schedule_plan_records_unschedulable_rounds() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        inter_topology="switch",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 1)

    plan = estimate_topology_schedule_plan(qc, arch, LatencyModel())

    assert plan.summary.remote_ops == 1
    assert plan.summary.remote_rounds == 1
    remote_layers = [layer for layer in plan.layers if layer.remote_ops]
    assert remote_layers[0].remote_rounds[0].unschedulable_ops == 1
    assert remote_layers[0].remote_rounds[0].duration >= UNSCHEDULABLE_PENALTY


def test_topology_schedule_plan_summary_matches_public_summary_api() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.h(0)
    qc.cx(0, 3)
    qc.cx(1, 6)

    model = LatencyModel()
    plan = estimate_topology_schedule_plan(qc, arch, model)
    summary = estimate_parallel_makespan_topology(qc, arch, model)

    assert plan.summary == summary
    assert plan.summary.layers == len(plan.layers)
    assert sum(layer.remote_ops for layer in plan.layers) == summary.remote_ops
    assert (
        sum(len(layer.remote_rounds) for layer in plan.layers) == summary.remote_rounds
    )


def test_topology_schedule_plan_handles_circuits_without_dag_layers() -> None:
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=0,
        comm_qubits_per_qpu=0,
    )
    arch = MultiQPUArchitecture(cfg)
    qc = QuantumCircuit(0)

    plan = estimate_topology_schedule_plan(qc, arch, LatencyModel())

    assert plan.summary.makespan == 0.0
    assert plan.summary.layers == 0
    assert plan.summary.remote_ops == 0
    assert plan.summary.remote_rounds == 0
    assert plan.layers == ()


def test_topology_schedule_plan_records_multihop_link_utilization() -> None:
    from dataclasses import replace

    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    # Physical qubits 0 and 4 are on QPUs 0 and 2, which are two hops apart on
    # the ring.  The deterministic shortest path is 0 -> 1 -> 2.
    qc.cx(0, 4)

    model = LatencyModel()
    plan = estimate_topology_schedule_plan(qc, arch, model)

    round_trace = next(
        layer.remote_rounds[0] for layer in plan.layers if layer.remote_ops
    )
    assert round_trace.qpu_pairs == ((0, 2),)
    assert round_trace.qpu_ports_used == (1, 0, 1, 0)
    assert round_trace.link_utilization == (((0, 1), 1), ((1, 2), 1))

    (layer,) = plan.layers
    reordered_round = replace(
        round_trace, link_utilization=round_trace.link_utilization[::-1]
    )
    reordered = replace(
        plan, layers=(replace(layer, remote_rounds=(reordered_round,)),)
    )
    assert audit_topology_schedule_plan(reordered, arch, model, qc) == ()

    repeated_round = replace(
        round_trace,
        link_utilization=(
            *round_trace.link_utilization,
            round_trace.link_utilization[0],
        ),
    )
    repeated = replace(plan, layers=(replace(layer, remote_rounds=(repeated_round,)),))
    assert any(
        "pairs consume" in problem
        for problem in audit_topology_schedule_plan(repeated, arch, model, qc)
    )


def test_topology_schedule_plan_records_switch_reconfiguration_delay() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        switch_reconfig_delay=7.0,
    )
    arch = MultiQPUArchitecture(cfg)
    lat = LatencyModel(epr_gen=10.0, classical_rtt=4.0, remote_gate_overhead=3.0)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    plan = estimate_topology_schedule_plan(qc, arch, lat)

    remote_round = next(
        layer.remote_rounds[0] for layer in plan.layers if layer.remote_ops
    )
    # One hop: epr_gen + overlapped classical_rtt (50% by default) + overhead + reconfig.
    assert remote_round.duration == 10.0 + 2.0 + 3.0 + 7.0
    assert plan.summary.makespan == remote_round.duration


@pytest.mark.parametrize(
    "coefficient",
    ["epr_gen", "classical_rtt", "remote_gate_overhead", "switch_reconfig_delay"],
)
def test_schedule_clocks_keep_integral_remote_coefficients(coefficient: str) -> None:
    from dataclasses import replace

    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    large = 2**53 + 1
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        async_classical=False,
    )
    model = LatencyModel(
        oneq=1, twoq=0, epr_gen=0, classical_rtt=0, remote_gate_overhead=0
    )
    if coefficient == "switch_reconfig_delay":
        cfg = replace(cfg, switch_reconfig_delay=large)
        old_cfg = replace(cfg, switch_reconfig_delay=float(large))
        old_model = model
    else:
        model = replace(model, **{coefficient: large})
        old_model = replace(model, **{coefficient: float(large)})
        old_cfg = cfg
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.x(0)
    mapped.cx(0, arch.block)

    plan = estimate_topology_schedule_plan(mapped, arch, model)
    assert plan.summary.makespan == float(large + 1)
    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()
    old_plan = estimate_topology_schedule_plan(
        mapped, MultiQPUArchitecture(old_cfg), old_model
    )
    assert old_plan.summary.makespan == float(large)
    assert audit_topology_schedule_plan(old_plan, arch, model, mapped) == ()

    if coefficient != "switch_reconfig_delay":
        for estimate in (
            estimate_parallel_makespan,
            estimate_parallel_makespan_layered,
        ):
            assert estimate(mapped, arch, model).makespan == float(large + 1)
        summary = estimate_entanglement_schedule(mapped, arch, model)
        payments = 2 if coefficient == "classical_rtt" else 1
        assert summary.makespan == float(payments * large + 1)
        assert audit_entanglement_schedule(summary, mapped, arch, model) == ()


def test_topology_schedule_plan_records_zero_switch_pair_budget_penalties() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=2,
        inter_topology="switch",
        switch_parallel_links=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 4)
    qc.cx(1, 5)

    plan = estimate_topology_schedule_plan(qc, arch, LatencyModel())

    remote_layers = [layer for layer in plan.layers if layer.remote_ops]
    assert len(remote_layers) == 1
    assert remote_layers[0].remote_ops == 2
    assert [round_.unschedulable_ops for round_ in remote_layers[0].remote_rounds] == [
        1,
        1,
    ]
    assert plan.summary.remote_rounds == 2
    assert plan.summary.makespan >= 2 * UNSCHEDULABLE_PENALTY


def test_topology_schedule_plan_records_absolute_layer_and_round_times() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)
    latency = LatencyModel(
        oneq=1.0,
        twoq=10.0,
        epr_gen=100.0,
        classical_rtt=20.0,
        remote_gate_overhead=5.0,
    )

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.x(0)
    qc.cx(0, 3)
    qc.x(1)

    plan = estimate_topology_schedule_plan(qc, arch, latency)

    _assert_schedule_plan_timeline_is_consistent(plan)

    remote_layer = next(layer for layer in plan.layers if layer.remote_rounds)
    remote_round = remote_layer.remote_rounds[0]
    assert remote_round.start_time == remote_layer.start_time


def test_topology_schedule_plan_to_dict_is_json_ready_and_stable() -> None:
    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel()

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.x(0)
    qc.cx(0, 4)

    plan = estimate_topology_schedule_plan(qc, arch, model)
    payload = plan.to_dict()
    loaded = json.loads(json.dumps(payload, allow_nan=False))

    assert loaded == payload
    assert payload["summary"] == plan.summary.to_dict()
    remote_layer_payload = next(
        layer for layer in payload["layers"] if layer["remote_rounds"]
    )
    round_payload = remote_layer_payload["remote_rounds"][0]
    assert round_payload["qpu_pairs"] == [[0, 2]]
    assert round_payload["link_utilization"] == [
        {"edge": [0, 1], "count": 1},
        {"edge": [1, 2], "count": 1},
    ]
    assert round_payload["start_time"] == remote_layer_payload["start_time"]

    layers = []
    for layer in loaded["layers"]:
        rounds = []
        for rnd in layer["remote_rounds"]:
            links = [(link["edge"], link["count"]) for link in rnd["link_utilization"]]
            rounds.append(RemoteRoundTrace(**{**rnd, "link_utilization": links}))
        layers.append(LayerScheduleTrace(**{**layer, "remote_rounds": rounds}))
    rebuilt = TopologySchedulePlan(TopologyScheduleSummary(**loaded["summary"]), layers)
    assert audit_topology_schedule_plan(rebuilt, arch, model, qc) == ()
    assert rebuilt.to_dict() == payload


def test_schedule_audits_accept_integral_qpu_pair_endpoints() -> None:
    from dataclasses import replace

    import numpy as np

    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    def numpy_pair(pair: tuple[int, int]) -> tuple[np.int64, np.uint64]:
        src, dst = pair
        return np.int64(src), np.uint64(dst)

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel()
    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(0, arch.block)
    topology = estimate_topology_schedule_plan(circuit, arch, model)
    (layer,) = topology.layers
    (rnd,) = layer.remote_rounds
    restored_round = replace(
        rnd,
        qpu_pairs=tuple(map(numpy_pair, rnd.qpu_pairs)),
        link_utilization=tuple(
            (numpy_pair(edge), count) for edge, count in rnd.link_utilization
        ),
    )
    restored_topology = replace(
        topology, layers=(replace(layer, remote_rounds=(restored_round,)),)
    )
    assert restored_topology.to_dict() == topology.to_dict()
    assert audit_topology_schedule_plan(restored_topology, arch, model, circuit) == ()

    entanglement = estimate_entanglement_schedule(circuit, arch, model)
    restored_entanglement = replace(
        entanglement,
        link_busy_time=tuple(
            (numpy_pair(edge), busy) for edge, busy in entanglement.link_busy_time
        ),
    )
    assert restored_entanglement.to_dict() == entanglement.to_dict()
    assert (
        audit_entanglement_schedule(restored_entanglement, circuit, arch, model) == ()
    )


@pytest.mark.parametrize(
    "summary,match",
    [
        (
            TopologyScheduleSummary(
                makespan=float("nan"),
                layers=0,
                remote_ops=0,
                remote_rounds=0,
                peak_link_util=0,
                peak_qpu_ports_used=0,
            ),
            "summary.makespan must be finite",
        ),
        (
            TopologyScheduleSummary(
                makespan=0.0,
                layers=True,
                remote_ops=0,
                remote_rounds=0,
                peak_link_util=0,
                peak_qpu_ports_used=0,
            ),
            "summary.layers must be an integer, not boolean",
        ),
    ],
)
def test_topology_schedule_summary_to_dict_rejects_invalid_fields(
    summary: TopologyScheduleSummary, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        summary.to_dict()


@pytest.mark.parametrize(
    ("field", "description"),
    [("makespan", "finite non-negative number"), ("layers", "non-negative integer")],
)
def test_topology_schedule_rejects_durations_in_report_fields(
    field: str, description: str
) -> None:
    from dataclasses import replace

    import numpy as np

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    circuit = QuantumCircuit(1)
    circuit.x(0)
    latency = LatencyModel(oneq=1)
    plan = estimate_topology_schedule_plan(circuit, arch, latency)
    assert getattr(plan.summary, field) == 1
    assert audit_topology_schedule_plan(plan, arch, latency, circuit) == ()

    summary = replace(plan.summary, **{field: np.timedelta64(1, "ns")})
    claimed = replace(plan, summary=summary)
    with pytest.raises(ValueError, match=rf"summary\.{field} must be"):
        claimed.to_dict()
    problems = audit_topology_schedule_plan(claimed, arch, latency, circuit)
    assert any(
        problem.startswith(f"summary.{field} ") and problem.endswith(description)
        for problem in problems
    )


@pytest.mark.parametrize(
    "round_trace,match",
    [
        (
            RemoteRoundTrace(
                layer_index=0,
                round_index=0,
                qpu_pairs=((0, 0),),
                duration=0.0,
                qpu_ports_used=(0, 0),
                link_utilization=(),
            ),
            r"round.qpu_pairs\[0\] entries must be distinct",
        ),
        (
            RemoteRoundTrace(
                layer_index=0,
                round_index=0,
                qpu_pairs=((0, 1),),
                duration=0.0,
                qpu_ports_used=(0, -1),
                link_utilization=(),
            ),
            r"round.qpu_ports_used\[1\] must be non-negative",
        ),
        (
            RemoteRoundTrace(
                layer_index=0,
                round_index=0,
                qpu_pairs=((0, 1),),
                duration=0.0,
                qpu_ports_used=(0, 0),
                link_utilization=(((0, 1), True),),
            ),
            r"round.link_utilization\[0\].count must be an integer, not boolean",
        ),
    ],
)
def test_remote_round_trace_to_dict_rejects_invalid_fields(
    round_trace: RemoteRoundTrace, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        round_trace.to_dict()


def test_layer_schedule_trace_to_dict_rejects_invalid_round_payload() -> None:
    layer = LayerScheduleTrace(
        layer_index=0,
        local_duration=0.0,
        remote_ops=1,
        remote_rounds=(
            RemoteRoundTrace(
                layer_index=0,
                round_index=0,
                qpu_pairs=((0, 1),),
                duration=float("inf"),
                qpu_ports_used=(1, 1),
                link_utilization=(((0, 1), 1),),
            ),
        ),
        duration=0.0,
    )

    with pytest.raises(ValueError, match="round.duration must be finite"):
        layer.to_dict()


def test_topology_schedule_plan_times_unschedulable_no_port_rounds() -> None:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        inter_topology="switch",
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)
    qc.cx(1, 3)

    plan = estimate_topology_schedule_plan(qc, arch, LatencyModel())

    _assert_schedule_plan_timeline_is_consistent(plan)
    remote_layer = next(layer for layer in plan.layers if layer.remote_rounds)
    assert [round_.start_time for round_ in remote_layer.remote_rounds] == [
        remote_layer.start_time,
        remote_layer.start_time + UNSCHEDULABLE_PENALTY,
    ]
    assert all(round_.unschedulable_ops == 1 for round_ in remote_layer.remote_rounds)


def test_topology_schedule_plan_times_unreachable_rounds() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=0,
    )
    arch = MultiQPUArchitecture(cfg)

    qc = QuantumCircuit(cfg.total_physical_qubits())
    qc.cx(0, 2)

    plan = estimate_topology_schedule_plan(qc, arch, LatencyModel())

    _assert_schedule_plan_timeline_is_consistent(plan)
    remote_layer = next(layer for layer in plan.layers if layer.remote_rounds)
    assert len(remote_layer.remote_rounds) == 1
    assert remote_layer.remote_rounds[0].start_time == remote_layer.start_time
    assert remote_layer.remote_rounds[0].duration == UNSCHEDULABLE_PENALTY
    assert remote_layer.remote_rounds[0].unschedulable_ops == 1


def _single_layer_remote_plan(
    cfg: MultiQPUConfig, pairs: list[tuple[int, int]]
) -> TopologySchedulePlan:
    """Build a physical circuit whose cross-QPU gates all fall in one DAG layer."""
    arch = MultiQPUArchitecture(cfg)
    circuit = QuantumCircuit(arch.n_phys)
    for control, target in pairs:
        circuit.cx(control, target)
    return estimate_topology_schedule_plan(circuit, arch, LatencyModel())


@pytest.mark.parametrize(
    ("link_capacity", "expected_rounds"),
    [(1, 2), (2, 1)],
)
def test_link_capacity_limits_remote_ops_sharing_one_link(
    link_capacity: int, expected_rounds: int
) -> None:
    """Two remote ops crossing the same QPU link contend for that link's capacity."""
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=0,
        comm_qubits_per_qpu=2,
        inter_topology="switch",
        link_capacity=link_capacity,
        switch_parallel_links=1000,
    )

    # Disjoint qubit pairs, so both gates share a DAG layer; both cross QPU0<->QPU1.
    layer = _single_layer_remote_plan(cfg, [(0, 2), (1, 3)]).layers[0]

    assert layer.remote_ops == 2
    assert len(layer.remote_rounds) == expected_rounds
    for remote_round in layer.remote_rounds:
        for _edge, count in remote_round.link_utilization:
            assert count <= link_capacity


@pytest.mark.parametrize(
    ("switch_parallel_links", "expected_rounds"),
    [(1, 2), (2, 1)],
)
def test_switch_parallel_links_limits_distinct_pairs_per_round(
    switch_parallel_links: int, expected_rounds: int
) -> None:
    """A switch fabric can serve only `switch_parallel_links` QPU pairs per round."""
    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=0,
        comm_qubits_per_qpu=2,
        inter_topology="switch",
        link_capacity=4,
        switch_parallel_links=switch_parallel_links,
    )

    # QPU0<->QPU1 and QPU2<->QPU3: two distinct pairs, no shared link, ports to spare.
    layer = _single_layer_remote_plan(cfg, [(0, 2), (4, 6)]).layers[0]

    assert layer.remote_ops == 2
    assert len(layer.remote_rounds) == expected_rounds
    for remote_round in layer.remote_rounds:
        assert len(set(remote_round.qpu_pairs)) <= switch_parallel_links


def _three_qpu_arch() -> MultiQPUArchitecture:
    # Blocks of two: QPU0 = {0,1}, QPU1 = {2,3}, QPU2 = {4,5}.
    return MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=3,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            intra_topology="clique",
            inter_topology="switch",
        )
    )


def test_estimators_agree_on_remote_count_for_multi_qubit_cross_qpu_gates() -> None:
    """A 3-qubit gate spanning QPUs is one remote event in every view.

    ``split_into_qpus`` emits a single ``RemoteOp`` for such a gate, so the
    layered and topology estimators must not silently bill it as local work.
    """
    from quport.distributed import split_into_qpus

    arch = _three_qpu_arch()
    circuit = QuantumCircuit(arch.n_phys)
    circuit.ccx(0, 2, 4)  # spans QPU0, QPU1, QPU2
    circuit.ccx(0, 1, 2)  # spans QPU0 (twice) and QPU1
    latency = LatencyModel()

    expected = len(split_into_qpus(circuit, arch).remote_ops)
    assert expected == 2

    assert estimate_parallel_makespan(circuit, arch, latency).remote_ops == expected
    assert (
        estimate_parallel_makespan_layered(circuit, arch, latency).remote_ops
        == expected
    )
    plan = estimate_topology_schedule_plan(circuit, arch, latency)
    assert plan.summary.remote_ops == expected
    assert plan.summary.remote_rounds >= 1
    assert plan.layers[0].remote_rounds[0].qpu_pairs == ((0, 1),)
    assert audit_topology_schedule_plan(plan, arch, latency, circuit) == ()


@pytest.mark.parametrize("control_flow", [False, True])
def test_topology_penalizes_remote_composites_with_an_unreachable_operand(
    control_flow: bool,
) -> None:
    from qiskit.circuit import IfElseOp

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=4,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            inter_topology="degree_d",
            inter_degree=1,
        )
    )
    circuit = QuantumCircuit(arch.n_phys, 1)
    # QPUs 0 and 2 are connected. The third operand belongs to QPU 1,
    # which is in the other component with QPU 3.
    if control_flow:
        body = QuantumCircuit(3, 1)
        body.ccx(0, 1, 2)
        operation = IfElseOp((circuit.clbits[0], True), body)
        circuit.append(operation, [0, 4, 2], [0])
    else:
        circuit.ccx(0, 4, 2)

    latency = LatencyModel()
    plan = estimate_topology_schedule_plan(circuit, arch, latency)
    (layer,) = plan.layers
    (penalty,) = layer.remote_rounds
    assert plan.summary.remote_ops == 1
    assert plan.summary.makespan == UNSCHEDULABLE_PENALTY
    assert penalty.qpu_pairs == ((0, 1),)
    assert penalty.unschedulable_ops == 1
    assert penalty.qpu_ports_used == (0, 0, 0, 0)
    assert penalty.link_utilization == ()
    assert audit_topology_schedule_plan(plan, arch, latency) == ()
    assert audit_topology_schedule_plan(plan, arch, latency, circuit) == ()

    first_pair_only = QuantumCircuit(arch.n_phys)
    first_pair_only.cx(0, 4)
    legacy = estimate_topology_schedule_plan(first_pair_only, arch, latency)
    assert legacy.layers[0].remote_rounds[0].qpu_pairs == ((0, 2),)
    assert audit_topology_schedule_plan(legacy, arch, latency) == ()
    problems = audit_topology_schedule_plan(legacy, arch, latency, circuit)
    assert any("the circuit uses [(0, 1)]" in problem for problem in problems)
    assert estimate_parallel_makespan_layered(
        circuit, arch, latency
    ) == estimate_parallel_makespan_layered(first_pair_only, arch, latency)


def test_linear_makespan_waits_for_every_qpu_a_wide_remote_gate_touches() -> None:
    """A gate on three QPUs cannot start while any of its qubits is busy.

    The manifest names only two endpoints of a wide remote operation, and
    synchronising just those let the gate run while the third QPU was still
    working on the qubit it needs -- reporting a makespan shorter than that
    QPU's own work plus the gate.
    """
    arch = _three_qpu_arch()
    latency = LatencyModel()
    circuit = QuantumCircuit(arch.n_phys)
    for _ in range(1000):
        circuit.x(4)  # QPU2, the operand the manifest does not name
    circuit.ccx(0, 2, 4)

    summary = estimate_parallel_makespan(circuit, arch, latency)

    remote = latency.epr_gen + latency.classical_rtt + latency.remote_gate_overhead
    assert summary.remote_ops == 1
    assert summary.makespan == pytest.approx(1000 * latency.oneq + remote)


def test_multi_qubit_gate_inside_one_qpu_is_still_billed_as_local() -> None:
    """Operands sharing a QPU stay local and cost one local two-qubit slot."""
    from quport.distributed import split_into_qpus

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=3,
            comm_qubits_per_qpu=1,
            intra_topology="clique",
            inter_topology="switch",
        )
    )
    circuit = QuantumCircuit(arch.n_phys)
    circuit.ccx(0, 1, 2)  # entirely inside QPU0
    latency = LatencyModel()

    assert split_into_qpus(circuit, arch).remote_ops == []
    assert estimate_parallel_makespan_layered(circuit, arch, latency).remote_ops == 0

    summary = estimate_topology_schedule_plan(circuit, arch, latency).summary
    assert summary.remote_ops == 0
    assert summary.remote_rounds == 0
    assert summary.makespan == latency.twoq


def test_multi_qubit_barrier_across_qpus_is_never_a_remote_event() -> None:
    """Barriers are directives: they separate layers but cost nothing."""
    from quport.distributed import split_into_qpus

    arch = _three_qpu_arch()
    circuit = QuantumCircuit(arch.n_phys)
    circuit.barrier(0, 2, 4)
    latency = LatencyModel()

    assert split_into_qpus(circuit, arch).remote_ops == []
    assert estimate_parallel_makespan_layered(circuit, arch, latency).remote_ops == 0

    summary = estimate_topology_schedule_plan(circuit, arch, latency).summary
    assert summary.remote_ops == 0
    assert summary.makespan == 0.0


def _one_layer_plan(
    cfg: MultiQPUConfig, pairs: list[tuple[int, int]]
) -> TopologySchedulePlan:
    arch = MultiQPUArchitecture(cfg)
    circuit = QuantumCircuit(arch.n_phys)
    for control, target in pairs:
        circuit.cx(control, target)
    return estimate_topology_schedule_plan(circuit, arch, LatencyModel())


def test_comm_port_budget_serializes_remote_ops_sharing_a_qpu() -> None:
    """A QPU with one port cannot serve two remote ops in the same round.

    Both ops touch QPU 0 but use different links, and link capacity is ample, so
    only the port budget can force the second round.
    """
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        link_capacity=4,
        switch_parallel_links=1000,
    )

    layer = _one_layer_plan(cfg, [(0, 2), (1, 4)]).layers[0]

    assert layer.remote_ops == 2
    assert len(layer.remote_rounds) == 2
    assert {tuple(r.qpu_pairs) for r in layer.remote_rounds} == {((0, 1),), ((0, 2),)}
    for remote_round in layer.remote_rounds:
        assert max(remote_round.qpu_ports_used) <= 1


def test_remote_cost_scales_with_qpu_hop_count() -> None:
    """`d(a,b) * epr_gen` means each extra hop costs exactly one more `epr_gen`."""
    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )
    latency = LatencyModel()

    one_hop = _one_layer_plan(cfg, [(0, 2)]).summary.makespan  # QPU0 <-> QPU1
    two_hop = _one_layer_plan(cfg, [(0, 4)]).summary.makespan  # QPU0 <-> QPU2

    assert two_hop - one_hop == pytest.approx(latency.epr_gen)
    assert one_hop > latency.epr_gen


def test_layer_duration_overlaps_local_work_with_remote_rounds() -> None:
    """A layer takes `max(local, remote)`, not their sum."""
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
    )

    # Remote op between QPU0 and QPU1, plus an unrelated local 2Q gate on QPU2.
    layer = _one_layer_plan(cfg, [(0, 3), (6, 7)]).layers[0]

    rounds_time = sum(remote_round.duration for remote_round in layer.remote_rounds)
    assert layer.local_duration > 0.0
    assert rounds_time > 0.0
    assert layer.duration == pytest.approx(max(layer.local_duration, rounds_time))
    assert layer.duration < layer.local_duration + rounds_time


@pytest.mark.parametrize("async_overlap", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_classical_latency_hiding_scales_with_one_minus_overlap(
    async_overlap: float,
) -> None:
    """Effective RTT is `(1 - overlap) * classical_rtt`.

    At overlap 0.5 that is numerically identical to `overlap * classical_rtt`, so
    the default alone cannot distinguish the two forms.
    """
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        async_classical=True,
        async_overlap=async_overlap,
    )
    latency = LatencyModel()

    makespan = _one_layer_plan(cfg, [(0, 2)]).summary.makespan

    expected = (
        latency.epr_gen
        + latency.classical_rtt * (1.0 - async_overlap)
        + latency.remote_gate_overhead
    )
    assert makespan == pytest.approx(expected)


def test_unschedulable_layer_duration_also_overlaps_local_work() -> None:
    """The zero-capacity branch overlaps local work with penalty rounds too.

    With `link_capacity=0` every remote op becomes an unschedulable penalty
    round, but the layer still runs local gates alongside them, so its duration
    is the maximum rather than the sum.
    """
    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        link_capacity=0,
    )

    # Remote op across QPU0/QPU1 plus an unrelated local 2Q gate on QPU2.
    layer = _one_layer_plan(cfg, [(0, 3), (6, 7)]).layers[0]

    rounds_time = sum(remote_round.duration for remote_round in layer.remote_rounds)
    assert layer.local_duration > 0.0
    assert rounds_time == pytest.approx(UNSCHEDULABLE_PENALTY)
    assert all(r.unschedulable_ops == 1 for r in layer.remote_rounds)
    assert layer.duration == pytest.approx(max(layer.local_duration, rounds_time))
    assert layer.duration < layer.local_duration + rounds_time


def test_simple_estimator_synchronizes_both_qpus_at_a_remote_op() -> None:
    """A remote op is a rendezvous: both timelines advance from the later one.

    QPU0 runs five local gates, then a remote op, then QPU1 runs one more. Only
    a real sync makes QPU1 inherit QPU0's elapsed time before its final gate.
    """
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
    )
    arch = MultiQPUArchitecture(cfg)  # QPU0 = {0, 1}, QPU1 = {2, 3}
    latency = LatencyModel()

    circuit = QuantumCircuit(arch.n_phys)
    for _ in range(5):
        circuit.x(0)
    circuit.cx(0, 2)
    circuit.x(2)

    summary = estimate_parallel_makespan(circuit, arch, latency)

    remote_cost = latency.epr_gen + latency.classical_rtt + latency.remote_gate_overhead
    assert summary.remote_ops == 1
    assert summary.steps == 1
    assert summary.makespan == pytest.approx(
        5 * latency.oneq + remote_cost + latency.oneq
    )


def test_link_capacity_counts_both_traversal_directions_as_one_link() -> None:
    """An undirected link is one resource however it is traversed.

    The two remote ops cross QPU0<->QPU1 in opposite operand orders. Keying link
    usage by traversal direction instead of canonically would file them under
    separate links and let both through in a single round.
    """
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=0,
        comm_qubits_per_qpu=2,
        inter_topology="switch",
        link_capacity=1,
        switch_parallel_links=1000,
    )

    layer = _one_layer_plan(cfg, [(0, 2), (3, 1)]).layers[0]

    assert layer.remote_ops == 2
    assert len(layer.remote_rounds) == 2
    for remote_round in layer.remote_rounds:
        assert remote_round.link_utilization == (((0, 1), 1),)

    # A lone op whose operands run high-QPU-first must still report the link
    # canonically, otherwise consumers see (0, 1) and (1, 0) as separate links.
    reversed_only = _one_layer_plan(cfg, [(2, 0)]).layers[0]
    assert reversed_only.remote_rounds[0].link_utilization == (((0, 1), 1),)
    assert reversed_only.remote_rounds[0].qpu_pairs == ((0, 1),)


def test_round_packing_schedules_the_most_distant_pair_first() -> None:
    """Greedy packing is longest-first, so the costliest op leads the layer."""
    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
    )

    # Both ops need QPU0's single port: one is 1 hop, the other 2 hops.
    layer = _one_layer_plan(cfg, [(0, 2), (1, 4)]).layers[0]

    assert len(layer.remote_rounds) == 2
    assert layer.remote_rounds[0].qpu_pairs == ((0, 2),)  # the two-hop pair
    assert layer.remote_rounds[1].qpu_pairs == ((0, 1),)
    assert layer.remote_rounds[0].duration > layer.remote_rounds[1].duration


def test_peak_link_utilisation_counts_the_link_in_use() -> None:
    """`peak_link_util` reports usage after placement, so one op means one link."""
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
    )

    summary = _one_layer_plan(cfg, [(0, 2)]).summary

    assert summary.remote_ops == 1
    assert summary.peak_link_util == 1
    assert summary.peak_qpu_ports_used == 1


def test_layered_estimator_always_charges_at_least_one_remote_round() -> None:
    """Rounds are `ceil(degree / ports)`; flooring would make an op free.

    With two ports and a single remote op, a floored division yields zero rounds
    and the communication cost vanishes from the layer.
    """
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=2,
        inter_topology="switch",
    )
    arch = MultiQPUArchitecture(cfg)
    latency = LatencyModel()

    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(0, 3)

    summary = estimate_parallel_makespan_layered(circuit, arch, latency)

    assert summary.remote_ops == 1
    assert summary.makespan == pytest.approx(
        latency.epr_gen + latency.classical_rtt + latency.remote_gate_overhead
    )


def test_layered_estimator_runs_same_qpu_gates_in_a_layer_concurrently() -> None:
    """Within a DAG layer a QPU's local work is parallel, so durations max."""
    cfg = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=0,
        intra_topology="clique",
        inter_topology="switch",
    )
    arch = MultiQPUArchitecture(cfg)
    latency = LatencyModel()

    circuit = QuantumCircuit(arch.n_phys)
    for qubit in range(3):
        circuit.x(qubit)  # disjoint qubits: one DAG layer

    summary = estimate_parallel_makespan_layered(circuit, arch, latency)

    assert summary.steps == 1
    assert summary.makespan == pytest.approx(latency.oneq)


def _single_qpu_pair_arch() -> MultiQPUArchitecture:
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        intra_topology="clique",
        inter_topology="switch",
    )
    return MultiQPUArchitecture(cfg)


def test_linear_makespan_charges_local_two_qubit_gates_at_two_qubit_latency() -> None:
    """A same-QPU 2Q gate advances that QPU by `twoq` -- not `oneq`, and not a sync.

    `estimate_parallel_makespan` only reaches its two-qubit branch for gates that
    `split_into_qpus` left local: every cross-QPU pair is consumed by the remote-op
    path above it. Circuits built from the default basis on a partitioned layout
    happen to route every 2Q gate down one of those other paths, so without this
    test the branch never runs and a wrong latency term stays invisible.
    """
    arch = _single_qpu_pair_arch()
    latency = LatencyModel()
    block = arch.block_of_qpu(0)

    circuit = QuantumCircuit(arch.n_phys)
    for _ in range(3):
        circuit.cx(block.compute[0], block.compute[1])

    summary = estimate_parallel_makespan(circuit, arch, latency)

    assert summary.makespan == pytest.approx(3 * latency.twoq)
    assert summary.remote_ops == 0
    assert summary.steps == 0


def test_linear_makespan_charges_local_swaps_at_swap_latency() -> None:
    """A same-QPU SWAP costs `swap`, which is distinct from `twoq`."""
    arch = _single_qpu_pair_arch()
    latency = LatencyModel()
    block = arch.block_of_qpu(0)

    circuit = QuantumCircuit(arch.n_phys)
    circuit.swap(block.compute[0], block.compute[1])

    summary = estimate_parallel_makespan(circuit, arch, latency)

    assert latency.swap != latency.twoq
    assert summary.makespan == pytest.approx(latency.swap)
    assert summary.steps == 0


def test_linear_makespan_adds_local_gate_costs_along_one_timeline() -> None:
    """Local 1Q/2Q/SWAP gates on one QPU serialize; the makespan is their sum."""
    arch = _single_qpu_pair_arch()
    latency = LatencyModel()
    block = arch.block_of_qpu(0)

    circuit = QuantumCircuit(arch.n_phys)
    circuit.x(block.compute[0])
    circuit.cx(block.compute[0], block.compute[1])
    circuit.swap(block.compute[0], block.compute[1])

    summary = estimate_parallel_makespan(circuit, arch, latency)

    assert summary.makespan == pytest.approx(latency.oneq + latency.twoq + latency.swap)


def test_linear_makespan_syncs_both_timelines_only_on_remote_ops() -> None:
    """A local gate stays on its own timeline; the following remote op syncs both."""
    arch = _single_qpu_pair_arch()
    latency = LatencyModel()
    local_block = arch.block_of_qpu(0)
    remote_block = arch.block_of_qpu(1)
    remote_cost = latency.epr_gen + latency.classical_rtt + latency.remote_gate_overhead

    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(local_block.compute[0], local_block.compute[1])
    circuit.cx(local_block.compute[0], remote_block.compute[0])

    summary = estimate_parallel_makespan(circuit, arch, latency)

    assert summary.remote_ops == 1
    assert summary.steps == 1
    assert summary.makespan == pytest.approx(latency.twoq + remote_cost)


def test_layered_makespan_charges_local_swaps_at_swap_latency() -> None:
    """The layered estimator distinguishes SWAP from a generic 2Q gate too."""
    arch = _single_qpu_pair_arch()
    latency = LatencyModel()
    block = arch.block_of_qpu(0)

    swap_circuit = QuantumCircuit(arch.n_phys)
    swap_circuit.swap(block.compute[0], block.compute[1])
    twoq_circuit = QuantumCircuit(arch.n_phys)
    twoq_circuit.cx(block.compute[0], block.compute[1])

    assert estimate_parallel_makespan_layered(
        swap_circuit, arch, latency
    ).makespan == pytest.approx(latency.swap)
    assert estimate_parallel_makespan_layered(
        twoq_circuit, arch, latency
    ).makespan == pytest.approx(latency.twoq)


def test_topology_makespan_charges_local_swaps_at_swap_latency() -> None:
    """The topology-aware estimator keeps its own SWAP branch, so pin it separately.

    `_topology_schedule_plan` re-implements the per-layer local-duration walk rather
    than sharing the layered estimator's, so a wrong latency term in one is invisible
    to a test that only drives the other.
    """
    arch = _single_qpu_pair_arch()
    latency = LatencyModel()
    block = arch.block_of_qpu(0)

    swap_circuit = QuantumCircuit(arch.n_phys)
    swap_circuit.swap(block.compute[0], block.compute[1])
    twoq_circuit = QuantumCircuit(arch.n_phys)
    twoq_circuit.cx(block.compute[0], block.compute[1])

    swap_summary = estimate_parallel_makespan_topology(swap_circuit, arch, latency)
    twoq_summary = estimate_parallel_makespan_topology(twoq_circuit, arch, latency)

    assert swap_summary.makespan == pytest.approx(latency.swap)
    assert twoq_summary.makespan == pytest.approx(latency.twoq)
    assert swap_summary.remote_ops == 0


def test_estimators_ignore_operations_that_carry_no_qubits() -> None:
    """A zero-qubit op belongs to no QPU and must consume no time anywhere.

    The three estimators reach that conclusion by different routes, and the
    difference matters for what this test can claim. The linear estimator walks
    `circuit.data`, so it really does receive the op and skip it on its own
    `len == 0` guard. The layered and topology estimators walk `dag.layers()`,
    which groups nodes by the qubits they occupy and therefore omits qubit-less
    ops before any quport code runs -- their guards are unreachable today, and
    asserting they "ignore" the op would prove nothing about them.

    So pin the observable invariant for all three, and pin the DAG property the
    other two depend on. If a future Qiskit starts emitting qubit-less ops in
    layers, that second assertion fails and the guards become load-bearing.
    """
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.converters import circuit_to_dag

    arch = _single_qpu_pair_arch()
    latency = LatencyModel()
    block = arch.block_of_qpu(0)

    plain = QuantumCircuit(arch.n_phys)
    plain.cx(block.compute[0], block.compute[1])

    with_phase = QuantumCircuit(arch.n_phys)
    with_phase.append(GlobalPhaseGate(0.25), [], [])
    with_phase.cx(block.compute[0], block.compute[1])

    # the op is in the circuit and in the DAG ...
    assert [inst.operation.name for inst in with_phase.data] == ["global_phase", "cx"]
    dag = circuit_to_dag(with_phase)
    assert [node.op.name for node in dag.op_nodes() if not node.qargs] == [
        "global_phase"
    ]
    # ... but layers() drops it, which is why only the linear estimator sees it
    assert [
        node.op.name
        for layer in dag.layers()
        for node in layer["graph"].op_nodes()
        if not node.qargs
    ] == []

    for estimator in (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
    ):
        baseline = estimator(plain, arch, latency)
        with_zero_qubit_op = estimator(with_phase, arch, latency)
        assert with_zero_qubit_op.makespan == pytest.approx(baseline.makespan)
        assert with_zero_qubit_op.makespan == pytest.approx(latency.twoq)
        assert with_zero_qubit_op.remote_ops == baseline.remote_ops == 0


def test_zero_async_overlap_charges_the_full_classical_round_trip() -> None:
    """`async_overlap` hides part of the classical RTT; at 0.0 none of it is hidden."""
    overlapped_cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        async_overlap=1.0,
    )
    plain_cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        async_overlap=0.0,
    )
    latency = LatencyModel()

    def remote_makespan(cfg: MultiQPUConfig) -> float:
        arch = MultiQPUArchitecture(cfg)
        circuit = QuantumCircuit(arch.n_phys)
        circuit.cx(
            arch.block_of_qpu(0).compute[0],
            arch.block_of_qpu(1).compute[0],
        )
        return estimate_parallel_makespan_topology(circuit, arch, latency).makespan

    full_rtt = remote_makespan(plain_cfg)
    hidden_rtt = remote_makespan(overlapped_cfg)

    assert full_rtt == pytest.approx(
        latency.epr_gen + latency.classical_rtt + latency.remote_gate_overhead
    )
    assert hidden_rtt == pytest.approx(full_rtt - latency.classical_rtt)

    # `async_classical=False` skips the overlap arithmetic entirely: no part of
    # the round trip is hidden, whatever async_overlap says.
    synchronous_cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        async_classical=False,
        async_overlap=1.0,
    )
    assert remote_makespan(synchronous_cfg) == pytest.approx(full_rtt)


# ---------------------------------------------------------------------------
# Auditing a finished schedule plan
# ---------------------------------------------------------------------------


def _audited_case(**overrides):
    """A compiled plan with remote rounds, plus what it takes to audit it."""
    from quport.compiler import compile_distributed
    from quport.pipeline import random_benchmark_circuit

    settings = dict(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
        optimization_level=0,
    )
    settings.update(overrides)
    cfg = MultiQPUConfig(**settings)
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel()
    qc = random_benchmark_circuit(n_logical=9, depth=8, seed=0)
    res = compile_distributed(qc, cfg, model, seed=0, strategy="tpccap_sa")
    assert any(layer.remote_rounds for layer in res.schedule_plan.layers)
    return res, arch, model


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"inter_topology": "switch", "switch_reconfig_delay": 25.0},
        {"inter_topology": "mesh", "comm_qubits_per_qpu": 2, "link_capacity": 2},
        {"inter_topology": "clos", "n_qpus": 4, "comm_qubits_per_qpu": 2},
        {"inter_topology": "fat_tree", "n_qpus": 4, "compute_qubits_per_qpu": 4},
        {"async_classical": False},
    ],
    ids=["ring", "switch-reconfig", "mesh-2ports", "clos", "fat-tree", "sync-rtt"],
)
def test_estimator_output_survives_an_independent_re_derivation(overrides):
    """Every figure in the plan is rebuilt from the outside and must match."""
    from quport.schedule import audit_topology_schedule_plan

    res, arch, model = _audited_case(**overrides)

    assert (
        audit_topology_schedule_plan(
            res.schedule_plan, arch, model, res.physical_circuit
        )
        == ()
    )


def _first_round_layer(plan):
    return next(i for i, layer in enumerate(plan.layers) if layer.remote_rounds)


def _replace_layer(plan, index, **changes):
    import dataclasses

    layers = list(plan.layers)
    layers[index] = dataclasses.replace(layers[index], **changes)
    return dataclasses.replace(plan, layers=tuple(layers))


def _replace_first_round(plan, index, **changes):
    import dataclasses

    layer = plan.layers[index]
    rounds = list(layer.remote_rounds)
    rounds[0] = dataclasses.replace(rounds[0], **changes)
    return _replace_layer(plan, index, remote_rounds=tuple(rounds))


def test_audit_catches_a_plan_that_does_not_add_up():
    """An audit that never fails is not an audit.

    Each corruption is one a real bug could produce: a slipped interval, a
    miscounted aggregate, or a round claiming resources it did not use.
    """
    import dataclasses

    from quport.schedule import audit_topology_schedule_plan

    res, arch, model = _audited_case()
    plan = res.schedule_plan
    index = _first_round_layer(plan)
    layer = plan.layers[index]
    summary = plan.summary

    cases = {
        "starts at": _replace_layer(plan, index, start_time=layer.start_time + 1.0),
        "not max(local": _replace_layer(plan, index, duration=layer.duration + 5.0),
        "makespan": dataclasses.replace(
            plan, summary=dataclasses.replace(summary, makespan=summary.makespan + 1.0)
        ),
        "remote ops, the trace holds": dataclasses.replace(
            plan,
            summary=dataclasses.replace(summary, remote_ops=summary.remote_ops - 1),
        ),
        "rounds, the trace has": dataclasses.replace(
            plan,
            summary=dataclasses.replace(
                summary, remote_rounds=summary.remote_rounds + 3
            ),
        ),
        "budget is": _replace_first_round(
            plan,
            index,
            qpu_ports_used=tuple(99 for _ in layer.remote_rounds[0].qpu_ports_used),
        ),
        "pairs consume": _replace_first_round(plan, index, link_utilization=()),
        "peak_link_util": dataclasses.replace(
            plan,
            summary=dataclasses.replace(
                summary, peak_link_util=summary.peak_link_util + 7
            ),
        ),
        "peak_qpu_ports_used": dataclasses.replace(
            plan,
            summary=dataclasses.replace(
                summary, peak_qpu_ports_used=summary.peak_qpu_ports_used + 7
            ),
        ),
    }

    for expected, broken in cases.items():
        problems = audit_topology_schedule_plan(broken, arch, model)
        assert problems, f"audit missed: {expected}"
        assert any(
            expected in problem for problem in problems
        ), f"audit reported {problems} for {expected!r}"


def test_audit_catches_a_round_that_costs_nothing():
    from quport.schedule import audit_topology_schedule_plan

    res, arch, model = _audited_case()
    plan = res.schedule_plan
    index = _first_round_layer(plan)

    problems = audit_topology_schedule_plan(
        _replace_first_round(plan, index, duration=0.0), arch, model
    )
    assert problems


def test_audit_checks_the_plan_against_the_circuit_it_came_from():
    """Only the circuit can say whether the plan accounted for every remote op."""
    from qiskit import QuantumCircuit as QC

    from quport.schedule import audit_topology_schedule_plan

    res, arch, model = _audited_case()

    # Consistent with itself, but describing a different circuit.
    other = QC(res.physical_circuit.num_qubits)
    assert audit_topology_schedule_plan(res.schedule_plan, arch, model, other)
    assert (
        audit_topology_schedule_plan(res.schedule_plan, arch, model, other)[0].count(
            "spanning more than one QPU"
        )
        == 1
    )


def test_audit_checks_layer_pairs_and_local_work_against_the_circuit() -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0, twoq=2.0)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)
    mapped.h(6)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()

    other = QuantumCircuit(arch.n_phys)
    other.cx(0, 6)
    other.cx(3, 4)
    problems = audit_topology_schedule_plan(plan, arch, model, other)
    assert any("the circuit uses [(0, 2)]" in problem for problem in problems)
    assert any("the circuit's local gates take 2.0" in problem for problem in problems)


@pytest.mark.parametrize("duration", [0.0, 1.0, 2.0, 10.0, 30.0])
def test_topology_audit_checks_modeled_local_costs_without_a_circuit(
    duration: float,
) -> None:
    from dataclasses import replace

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    model = LatencyModel(oneq=1.0, twoq=10.0, swap=30.0)
    mapped = QuantumCircuit(2)
    mapped.x(0)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    (layer,) = plan.layers
    claimed = replace(
        plan,
        summary=replace(plan.summary, makespan=duration),
        layers=(
            replace(
                layer, local_duration=duration, duration=duration, end_time=duration
            ),
        ),
    )

    problems = audit_topology_schedule_plan(claimed, arch, model)
    if duration == 2.0:
        assert len(problems) == 1
        assert "outside the modeled local durations" in problems[0]
    else:
        assert problems == ()

    if duration == 1.0:
        assert audit_topology_schedule_plan(claimed, arch, model, mapped) == ()
    else:
        assert any(
            "the circuit's local gates take 1.0" in problem
            for problem in audit_topology_schedule_plan(claimed, arch, model, mapped)
        )


def test_topology_audit_counts_operands_across_rounds_in_one_layer() -> None:
    from dataclasses import replace

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel()
    mapped = QuantumCircuit(arch.n_phys)
    for _ in range(3):
        mapped.cx(0, 2)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    assert len(plan.layers) == 3
    assert audit_topology_schedule_plan(plan, arch, model) == ()

    # Keep each communication round and clock boundary intact. The pairs
    # cannot all belong to the same DAG layer on these two-wire QPUs.
    rounds = tuple(
        replace(layer.remote_rounds[0], layer_index=0, round_index=index)
        for index, layer in enumerate(plan.layers)
    )
    combined = replace(
        plan.layers[0],
        remote_ops=3,
        remote_rounds=rounds,
        duration=plan.summary.makespan,
        end_time=plan.summary.makespan,
    )
    forged = replace(plan, summary=replace(plan.summary, layers=1), layers=(combined,))
    problems = audit_topology_schedule_plan(forged, arch, model)
    assert problems == tuple(
        f"layer 0: QPU {qpu} needs at least 3 distinct physical operands, "
        "but its physical qubit capacity is 2"
        for qpu in (0, 1)
    )


@pytest.mark.parametrize("remote_ops", [1, 2])
def test_topology_audit_checks_wires_available_for_local_work(remote_ops: int) -> None:
    from dataclasses import replace

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0, swap=30.0)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    if remote_ops == 1:
        mapped.x(1)
    else:
        mapped.cx(1, 3)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    (layer,) = plan.layers
    assert layer.remote_ops == remote_ops
    assert audit_topology_schedule_plan(plan, arch, model) == ()

    # Remote work determines the layer end in both cases. A local SWAP
    # cannot use the one remaining wire, and a one-qubit gate needs one.
    local_cost, required = (model.swap, 2) if remote_ops == 1 else (model.oneq, 1)
    forged_layer = replace(layer, local_duration=local_cost)
    forged = replace(plan, layers=(forged_layer,))
    problems = audit_topology_schedule_plan(forged, arch, model)
    qubit_label = "qubit" if required == 1 else "qubits"
    assert problems == (
        f"layer 0: local duration {local_cost} requires a QPU with at least "
        f"{required} available {qubit_label}, but the largest remaining "
        f"capacity is {2 - remote_ops}",
    )


@pytest.mark.parametrize("remote_ops", [2, 3])
def test_topology_audit_checks_the_total_width_of_custom_mappings(
    remote_ops: int,
) -> None:
    from dataclasses import replace

    from quport.architecture import QPUBlock

    class InterleavedArchitecture(MultiQPUArchitecture):
        def qpu_of_phys(self, physical: int) -> int:
            return physical % 2

        def block_of_qpu(self, qpu_id: int) -> QPUBlock:
            return QPUBlock([qpu_id], [qpu_id + 2])

    arch = InterleavedArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel()
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 1)
    if remote_ops == 2:
        mapped.cx(2, 3)
    else:
        mapped.cx(0, 1)
        mapped.cx(0, 1)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    assert audit_topology_schedule_plan(plan, arch, model) == ()
    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()

    if remote_ops == 2:
        # The two remote operations already occupy all four wires.
        (layer,) = plan.layers
        forged = replace(plan, layers=(replace(layer, local_duration=model.oneq),))
        expected = (
            "layer 0: local duration 1.0 requires a QPU with at least 1 available "
            "qubit, but the device has 0 physical qubits remaining"
        )
    else:
        # Each round is valid, but their pairs cannot all fit in one layer.
        rounds = tuple(
            replace(layer.remote_rounds[0], layer_index=0, round_index=index)
            for index, layer in enumerate(plan.layers)
        )
        combined = replace(
            plan.layers[0],
            remote_ops=remote_ops,
            remote_rounds=rounds,
            duration=plan.summary.makespan,
            end_time=plan.summary.makespan,
        )
        forged = replace(
            plan, summary=replace(plan.summary, layers=1), layers=(combined,)
        )
        expected = (
            "layer 0: needs at least 6 distinct physical operands, "
            "but the device has 4 physical qubits"
        )
    assert audit_topology_schedule_plan(forged, arch, model) == (expected,)


def test_topology_audit_allows_the_capacity_of_a_nonuniform_mapping() -> None:
    from quport.architecture import QPUBlock

    class NonuniformArchitecture(MultiQPUArchitecture):
        def qpu_of_phys(self, physical: int) -> int:
            return int(physical > 0)

        def block_of_qpu(self, qpu_id: int) -> QPUBlock:
            if qpu_id == 0:
                return QPUBlock([], [0])
            return QPUBlock([1, 2], [3])

    arch = NonuniformArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel()
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 1)
    mapped.swap(2, 3)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    (layer,) = plan.layers
    assert (layer.remote_ops, layer.local_duration) == (1, model.swap)
    assert audit_topology_schedule_plan(plan, arch, model) == ()


def test_topology_audit_detects_a_shift_late_on_the_timeline() -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    model = LatencyModel(oneq=1e9)
    mapped = QuantumCircuit(1)
    mapped.h(0)
    mapped.h(0)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    forged = _replace_layer(plan, 1, start_time=plan.layers[1].start_time + 0.25)

    problems = audit_topology_schedule_plan(forged, arch, model)
    assert any("layer 1: starts at" in problem for problem in problems)


def test_topology_audit_detects_a_missing_small_nonzero_duration() -> None:
    from dataclasses import replace

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    model = LatencyModel(oneq=5e-13)
    mapped = QuantumCircuit(1)
    mapped.h(0)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    forged = replace(plan, summary=replace(plan.summary, makespan=0.0))

    problems = audit_topology_schedule_plan(forged, arch, model)
    assert any("summary: makespan" in problem for problem in problems)


def test_topology_audit_replays_all_small_durations_before_rounding() -> None:
    from dataclasses import replace

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(
        oneq=1e16, epr_gen=1.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    for _ in range(3):
        mapped.cx(0, 2)
    plan = estimate_topology_schedule_plan(mapped, arch, model)

    assert tuple(layer.end_time for layer in plan.layers) == (
        1e16,
        1e16,
        1e16 + 2,
        1e16 + 4,
    )
    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()

    # An older plan rounded each layer before starting the next, losing all
    # three remote durations at this timestamp.
    legacy_layers = (
        plan.layers[0],
        *(
            replace(
                layer,
                start_time=1e16,
                end_time=1e16,
                remote_rounds=(
                    replace(layer.remote_rounds[0], start_time=1e16, end_time=1e16),
                ),
            )
            for layer in plan.layers[1:]
        ),
    )
    legacy = replace(
        plan, layers=legacy_layers, summary=replace(plan.summary, makespan=1e16)
    )
    assert audit_topology_schedule_plan(legacy, arch, model, mapped) == ()

    # This plan advances one timestamp, but omits the last advance. It matches
    # neither rounding sequence even though all intervals still join.
    last = plan.layers[-1]
    forged = _replace_layer(
        plan,
        len(plan.layers) - 1,
        end_time=last.start_time,
        remote_rounds=(replace(last.remote_rounds[0], end_time=last.start_time),),
    )
    forged = replace(forged, summary=replace(plan.summary, makespan=last.start_time))
    problems = audit_topology_schedule_plan(forged, arch, model, mapped)
    assert any("layer 3 round 0: ends at" in problem for problem in problems)


@pytest.mark.parametrize("index", [False, 0.0])
def test_topology_audit_rejects_non_integer_link_endpoints(index: object) -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel()
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    plan = estimate_topology_schedule_plan(mapped, arch, model)

    rebuilt = _replace_first_round(plan, 0, link_utilization=(([0, 1], 1),))
    assert audit_topology_schedule_plan(rebuilt, arch, model, mapped) == ()

    forged = _replace_first_round(plan, 0, link_utilization=(((index, 1), 1),))
    problems = audit_topology_schedule_plan(forged, arch, model, mapped)
    assert any(
        "must contain two integer QPU indices" in problem for problem in problems
    )


@pytest.mark.parametrize("latency", [1e-12, 1e-300, ulp(0.0)])
def test_topology_audit_detects_an_erased_remote_duration(latency: float) -> None:
    from dataclasses import replace

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(epr_gen=latency, classical_rtt=0.0, remote_gate_overhead=0.0)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    assert audit_topology_schedule_plan(plan, arch, model) == ()

    round_trace = plan.layers[0].remote_rounds[0]
    forged = _replace_layer(
        plan,
        0,
        duration=0.0,
        end_time=0.0,
        remote_rounds=(replace(round_trace, duration=0.0, end_time=0.0),),
    )
    forged = replace(forged, summary=replace(plan.summary, makespan=0.0))
    problems = audit_topology_schedule_plan(forged, arch, model)
    assert any("its slowest operation takes" in problem for problem in problems)


@pytest.mark.parametrize("round_count", [2, 3])
def test_fractional_topology_round_boundaries(round_count: int) -> None:
    from dataclasses import replace
    from math import inf, nextafter

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=3, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(
        oneq=0.01, epr_gen=0.03, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    left, right = (arch.block_of_qpu(qpu).compute[:round_count] for qpu in range(2))
    for qubit in left + right:
        mapped.x(qubit)
    for a, b in zip(left, right):
        mapped.cx(a, b)

    plan = estimate_topology_schedule_plan(mapped, arch, model)
    layer = plan.layers[1]
    rounds = layer.remote_rounds
    assert len(rounds) == round_count
    assert all(a.end_time == b.start_time for a, b in zip(rounds, rounds[1:]))
    assert rounds[-1].end_time == layer.end_time
    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()

    legacy_rounds = tuple(
        replace(rnd, end_time=rnd.start_time + rnd.duration) for rnd in rounds
    )
    assert legacy_rounds[1].end_time > rounds[1].end_time
    legacy_plan = _replace_layer(plan, 1, remote_rounds=legacy_rounds)
    assert audit_topology_schedule_plan(legacy_plan, arch, model, mapped) == ()

    shifted_start = replace(rounds[1], start_time=nextafter(rounds[1].start_time, inf))
    forged = _replace_layer(
        plan, 1, remote_rounds=(rounds[0], shifted_start, *rounds[2:])
    )
    problems = audit_topology_schedule_plan(forged, arch, model, mapped)
    assert any("round 1: starts at" in problem for problem in problems)

    overhang = replace(
        rounds[-1],
        end_time=nextafter(max(rounds[-1].end_time, legacy_rounds[-1].end_time), inf),
    )
    forged = _replace_layer(plan, 1, remote_rounds=(*rounds[:-1], overhang))
    problems = audit_topology_schedule_plan(forged, arch, model, mapped)
    assert any("after the layer ends" in problem for problem in problems)

    forged = _replace_layer(plan, 1, end_time=nextafter(layer.end_time, inf))
    problems = audit_topology_schedule_plan(forged, arch, model, mapped)
    assert any("but the trace ends at" in problem for problem in problems)


def test_topology_audit_reports_malformed_nested_fields() -> None:
    from dataclasses import replace

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=0.0)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    assert audit_topology_schedule_plan(plan, arch, model) == ()

    cases = (
        ("plan must be a TopologySchedulePlan", None),
        ("plan.summary must be a TopologyScheduleSummary", replace(plan, summary=None)),
        ("plan.layers must be a sequence", replace(plan, layers=None)),
        ("layer 0: expected a LayerScheduleTrace", replace(plan, layers=(None,))),
        (
            "layer 0: remote_rounds must be a sequence",
            _replace_layer(plan, 0, remote_rounds=None),
        ),
        (
            "layer 0 round 0: expected a RemoteRoundTrace",
            _replace_layer(plan, 0, remote_rounds=(None,)),
        ),
        (
            "summary.remote_ops is True",
            replace(plan, summary=replace(plan.summary, remote_ops=True)),
        ),
        ("layer 0.start_time is '0'", _replace_layer(plan, 0, start_time="0")),
        (
            "layer 0 round 0.duration is False",
            _replace_first_round(plan, 0, duration=False),
        ),
        (
            "layer 0 round 0.qpu_ports_used[0] is True",
            _replace_first_round(plan, 0, qpu_ports_used=(True, True)),
        ),
        (
            "layer 0 round 0.link_utilization[(0, 1)].count is True",
            _replace_first_round(plan, 0, link_utilization=(((0, 1), True),)),
        ),
        (
            "each remote operation must name two QPUs",
            _replace_first_round(plan, 0, qpu_pairs=(None,)),
        ),
        (
            "each link utilization needs an edge and count",
            _replace_first_round(plan, 0, link_utilization=(((0, 1),),)),
        ),
    )
    for description, forged in cases:
        assert any(
            description in problem
            for problem in audit_topology_schedule_plan(forged, arch, model)
        )

    rebuilt = replace(
        plan,
        layers=[
            replace(layer, remote_rounds=list(layer.remote_rounds))
            for layer in plan.layers
        ],
    )
    assert audit_topology_schedule_plan(rebuilt, arch, model) == ()


def test_audit_accepts_a_plan_with_no_remote_operations():
    from quport.schedule import audit_topology_schedule_plan

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=4, comm_qubits_per_qpu=1, optimization_level=0
    )
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel()

    circuit = QuantumCircuit(cfg.total_physical_qubits())
    circuit.h(0)
    circuit.cx(0, 1)

    plan = estimate_topology_schedule_plan(circuit, arch, model)
    assert plan.summary.remote_ops == 0
    assert audit_topology_schedule_plan(plan, arch, model, circuit) == ()


def test_audit_accepts_unschedulable_penalty_rounds():
    """Zero comm ports makes every remote op a penalty round; that is still sound."""
    from quport.schedule import audit_topology_schedule_plan

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0, optimization_level=0
    )
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel()

    circuit = QuantumCircuit(cfg.total_physical_qubits())
    circuit.cx(0, 2)

    plan = estimate_topology_schedule_plan(circuit, arch, model)
    assert plan.summary.remote_ops == 1
    assert any(
        rnd.unschedulable_ops for layer in plan.layers for rnd in layer.remote_rounds
    )
    assert audit_topology_schedule_plan(plan, arch, model, circuit) == ()


def test_a_round_reports_only_the_links_its_operations_use() -> None:
    """Probing a link for capacity must not enter it in the round's usage.

    Testing whether an operation fits reads the load on every link of its path.
    Reading through a ``defaultdict`` would insert each probed link at zero, and
    those phantom entries reach ``link_utilization`` -- which is meant to say
    what the round's *placed* operations consume, and which
    :func:`~quport.schedule.audit_topology_schedule_plan` re-derives from those
    operations alone.
    """
    from quport.schedule import audit_topology_schedule_plan

    # A ring long enough that paths overlap and capacity is genuinely contested,
    # which is what makes an operation get deferred after its links are probed.
    cfg = MultiQPUConfig(
        n_qpus=12,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=2,
        inter_topology="ring",
        link_capacity=1,
    )
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel()

    mapped = QuantumCircuit(arch.n_phys)
    block = arch.block
    for offset in range(6):
        mapped.cx(offset * block, ((offset + 6) % 12) * block)

    plan = estimate_topology_schedule_plan(mapped, arch, model)

    deferred = [
        rnd
        for layer in plan.layers
        for rnd in layer.remote_rounds
        if not rnd.unschedulable_ops
    ]
    assert deferred, "the fixture must produce real rounds"
    for rnd in deferred:
        assert all(count > 0 for _edge, count in rnd.link_utilization), (
            f"round {rnd.round_index} reports an unused link: "
            f"{[edge for edge, count in rnd.link_utilization if count == 0]}"
        )

    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()


def test_a_pair_routes_the_same_way_whichever_operand_leads() -> None:
    """An undirected pair's route cannot depend on the orientation it arrives in.

    A BFS next-hop table need not be reversal-symmetric: on a circulant graph
    ``path_edges(sp, a, b)`` and ``path_edges(sp, b, a)`` name different links of
    the same length. Routing whichever orientation happened to appear first
    would make an operation's links depend on incidental gate order, and put the
    trace at odds with every other reader of the same pair.
    """
    from quport.network import path_edges
    from quport.schedule import audit_topology_schedule_plan

    cfg = MultiQPUConfig(
        n_qpus=50,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=2,
        inter_topology="degree_d",
        inter_degree=4,
    )
    arch = MultiQPUArchitecture(cfg)
    shortest = arch.qpu_shortest_paths()

    asymmetric = [
        (a, b)
        for a in range(cfg.n_qpus)
        for b in range(a + 1, cfg.n_qpus)
        if set(path_edges(shortest, a, b)) != set(path_edges(shortest, b, a))
    ]
    assert asymmetric, "the fixture must have direction-dependent shortest paths"

    # Drive one such pair from the high-numbered operand, the orientation that
    # used to decide the cached route.
    high, low = asymmetric[0][1], asymmetric[0][0]
    block = arch.block
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(high * block, low * block)
    mapped.cx(low * block, high * block)

    model = LatencyModel()
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()

    routed = {
        edge
        for layer in plan.layers
        for rnd in layer.remote_rounds
        for edge, _count in rnd.link_utilization
    }
    assert routed == set(path_edges(shortest, low, high))


@pytest.mark.parametrize("inter", ["ring", "degree_d", "fat_tree", "clos"])
def test_schedule_plans_stay_consistent_at_interconnect_scale(inter: str) -> None:
    """The audits must hold at the scale the model is documented for.

    ``quport.network`` describes this model as built for ``n_qpus ~ O(10..100)``,
    but a few QPUs are enough for every other test here -- and two faults in the
    round packer were invisible below about twenty-five, where every path is one
    hop and no operation is ever deferred. Long paths that overlap and contend
    are what exercise the packer's bookkeeping, so one case per topology holds
    that region.
    """
    from quport.compiler import compile_distributed
    from quport.pipeline import random_benchmark_circuit
    from quport.schedule import (
        audit_entanglement_schedule,
        audit_topology_schedule_plan,
    )

    cfg = MultiQPUConfig(
        n_qpus=50,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        inter_topology=inter,  # type: ignore[arg-type]
        inter_degree=3,
        link_capacity=1,
    )
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel()
    result = compile_distributed(
        random_benchmark_circuit(40, 8, 0),
        cfg,
        latency=model,
        seed=0,
        strategy="tpccap",
    )

    assert result.schedule.remote_ops > 0, "the fixture must cross QPUs"
    assert result.schedule.remote_rounds > 0

    assert (
        audit_topology_schedule_plan(
            result.schedule_plan, arch, model, result.physical_circuit
        )
        == ()
    )
    assert (
        audit_entanglement_schedule(
            result.entanglement_schedule,
            result.physical_circuit,
            arch,
            model,
            plan=result.aggregation,
        )
        == ()
    )


def _feedforward_circuit(
    arch: MultiQPUArchitecture, conditioned: str
) -> QuantumCircuit:
    """QPU 1 works, measures, and QPU 0 acts on the result and keeps working.

    QPU 0 holds qubits 0-2 and QPU 1 holds 3-5. The measurement and the
    conditional share no qubit, only the classical bit.
    """
    from qiskit import ClassicalRegister, QuantumRegister

    creg = ClassicalRegister(1, "c")
    circuit = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), creg)
    for _ in range(50):
        circuit.x(3)
    circuit.measure(3, 0)
    with circuit.if_test((creg, 1)):
        if conditioned == "local":
            circuit.x(0)
        else:
            circuit.cx(0, 4)
    for _ in range(50):
        circuit.x(0)
    return circuit


@pytest.mark.parametrize("conditioned", ["local", "remote"])
def test_list_schedulers_wait_for_the_measurement_feedforward_reads(
    conditioned: str,
) -> None:
    """A conditional cannot start before the measurement that decides it.

    The two list schedulers track qubit and QPU timelines, which this
    dependency does not touch: without following the classical bit they let
    QPU 0 start its conditional at time zero and finish long before QPU 1 has
    measured anything.
    """
    from quport.schedule import estimate_entanglement_schedule

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    # Cheap entanglement, so the remote case's own protocol time cannot hide
    # the 50-gate wait for the measurement.
    model = LatencyModel(epr_gen=1.0, classical_rtt=1.0, remote_gate_overhead=1.0)
    circuit = _feedforward_circuit(arch, conditioned)

    # QPU 1's 50 gates and the measurement, then the conditional, then QPU 0's
    # 50 gates: no schedule can be shorter than that chain.
    chain = 51 * model.oneq + 50 * model.oneq
    assert estimate_parallel_makespan(circuit, arch, model).makespan >= chain
    assert estimate_entanglement_schedule(circuit, arch, model).makespan >= chain
    # The DAG-layer estimators see the classical wire already; all four agree
    # on the dependency now.
    assert estimate_parallel_makespan_layered(circuit, arch, model).makespan >= chain
    assert estimate_parallel_makespan_topology(circuit, arch, model).makespan >= chain


def test_linear_makespan_synchronises_the_qpus_a_barrier_spans() -> None:
    """A barrier costs nothing but orders the work on every QPU it touches.

    Here it holds QPU0's gate back until QPU1's has run. Skipping barriers
    outright let the linear estimator overlap the two and report a makespan
    shorter than that chain.
    """
    arch = _three_qpu_arch()
    latency = LatencyModel()
    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(2, 3)  # QPU1
    circuit.barrier(0, 2)
    circuit.cx(0, 1)  # QPU0, after the barrier

    summary = estimate_parallel_makespan(circuit, arch, latency)

    assert summary.makespan == pytest.approx(2 * latency.twoq)


def test_zero_operand_barrier_synchronizes_the_dag_estimators() -> None:
    from qiskit.circuit import Barrier

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0)
    mapped = QuantumCircuit(arch.n_phys)
    for _ in range(3):
        mapped.x(0)
    mapped.append(Barrier(0), [], [])
    mapped.x(arch.block_of_qpu(1).compute[0])
    full_width = mapped.copy()
    full_width.data[3] = full_width.data[3].replace(
        operation=Barrier(full_width.num_qubits), qubits=tuple(full_width.qubits)
    )

    assert estimate_parallel_makespan_layered(mapped, arch, model).makespan == 4.0
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    assert plan.summary.makespan == 4.0
    assert plan == estimate_topology_schedule_plan(full_width, arch, model)
    assert audit_topology_schedule_plan(plan, arch, model, mapped) == ()
    assert not mapped.data[3].qubits


def _critical_path_floor(
    circuit: QuantumCircuit, arch: MultiQPUArchitecture, latency: LatencyModel
) -> float:
    """Longest dependency chain counting local gate time only.

    Qubit wires, classical wires and barriers all order operations in the DAG.
    Remote operations are counted as free, so the result bounds every
    estimator from below whatever it charges for communication.
    """
    from qiskit.converters import circuit_to_dag

    dag = circuit_to_dag(circuit)
    index = {qubit: position for position, qubit in enumerate(circuit.qubits)}
    finish: dict[object, float] = {}
    for node in dag.topological_op_nodes():
        start = max((finish[pred] for pred in dag.op_predecessors(node)), default=0.0)
        qpus = {arch.qpu_of_phys(index[qubit]) for qubit in node.qargs}
        if getattr(node.op, "_directive", False) or len(qpus) > 1:
            duration = 0.0
        elif len(node.qargs) == 1:
            duration = latency.oneq
        elif node.op.name == "swap":
            duration = latency.swap
        else:
            duration = latency.twoq
        finish[node] = start + duration
    return max(finish.values(), default=0.0)


@pytest.mark.parametrize("seed", range(24))
def test_no_estimator_beats_the_circuit_critical_path(seed: int) -> None:
    """Every makespan estimate is at least the circuit's own dependency chain.

    Each estimator models communication differently, but none may let an
    operation start before the qubits, classical bits and barriers it depends
    on allow. The circuits are built as chains -- a long run of gates on one
    qubit, a hand-off to a qubit elsewhere, a long run there -- with every
    kind of hand-off: feedforward through a classical bit, a barrier, a
    three-qubit gate, and a plain two-qubit gate. A hand-off an estimator
    ignores lets the second run overlap the first and shows up as a makespan
    below the chain.
    """
    import random

    from qiskit import ClassicalRegister, QuantumRegister

    from quport.schedule import estimate_entanglement_schedule

    rng = random.Random(seed)
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=rng.randint(2, 4),
            compute_qubits_per_qpu=rng.randint(1, 3),
            comm_qubits_per_qpu=rng.randint(1, 3),
            inter_topology=rng.choice(["switch", "ring", "degree_d"]),
        )
    )
    latency = LatencyModel(epr_gen=rng.choice([0.0, 1.0, 200.0]))
    n = arch.n_phys
    creg = ClassicalRegister(1, "c")
    circuit = QuantumCircuit(QuantumRegister(n, "q"), creg)

    current = rng.randrange(n)
    for _ in range(rng.randint(2, 6)):
        for _ in range(rng.randint(10, 60)):
            circuit.x(current)
        others = [
            qubit
            for qubit in range(n)
            if arch.qpu_of_phys(qubit) != arch.qpu_of_phys(current)
        ]
        target = rng.choice(others)
        link = rng.choice(["feedforward", "barrier", "wide", "remote"])
        if link == "feedforward":
            circuit.measure(current, 0)
            with circuit.if_test((creg[0], 1)):
                circuit.x(target)
        elif link == "barrier":
            circuit.barrier(current, target)
        elif link == "wide" and n >= 3:
            third = rng.choice([q for q in range(n) if q not in (current, target)])
            operands = [third, target, current]
            rng.shuffle(operands)
            circuit.ccx(*operands)
        else:
            circuit.cx(current, target)
        # Unrelated local traffic, so the chain is not the only work. It stays
        # inside one QPU: a remote gate would synchronise QPUs as a side effect
        # and could mask a hand-off the estimator ignores.
        for _ in range(rng.randint(0, 5)):
            a = rng.randrange(n)
            peers = [
                q
                for q in range(n)
                if q != a and arch.qpu_of_phys(q) == arch.qpu_of_phys(a)
            ]
            if peers:
                circuit.cz(a, rng.choice(peers))
        current = target

    floor = _critical_path_floor(circuit, arch, latency)
    for estimator in (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
        estimate_entanglement_schedule,
    ):
        makespan = estimator(circuit, arch, latency).makespan
        assert makespan >= floor - 1e-9, estimator.__name__


def test_audit_catches_a_round_that_places_nothing():
    """A real round is closed only once it holds an operation."""
    from quport.schedule import audit_topology_schedule_plan

    res, arch, model = _audited_case()
    plan = res.schedule_plan
    index = _first_round_layer(plan)
    first = plan.layers[index].remote_rounds[0]

    empty = _replace_first_round(
        plan,
        index,
        qpu_pairs=(),
        qpu_ports_used=tuple(0 for _ in first.qpu_ports_used),
        link_utilization=(),
    )
    problems = audit_topology_schedule_plan(empty, arch, model)
    assert any("places no operation" in problem for problem in problems)


@pytest.mark.parametrize("pair", [(0, 7), (-1, 1), (True, 2), ("x", 2)])
def test_audit_reports_pairs_outside_the_architecture_instead_of_crashing(pair):
    """A negative index would wrap; a large one raised IndexError."""
    from quport.schedule import audit_topology_schedule_plan

    res, arch, model = _audited_case()
    plan = res.schedule_plan
    index = _first_round_layer(plan)

    broken = _replace_first_round(plan, index, qpu_pairs=(pair,))
    problems = audit_topology_schedule_plan(broken, arch, model, res.physical_circuit)
    assert any("outside the 3-QPU architecture" in problem for problem in problems)


def test_nested_remote_boxes_keep_classical_timing_dependencies() -> None:
    from sys import getrecursionlimit, setrecursionlimit

    from qiskit.circuit import BoxOp

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(
        oneq=5.0, twoq=7.0, epr_gen=3.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    body = QuantumCircuit(2, 2)
    body.cx(0, 1)
    body.measure(1, 0)
    depth = 150
    for _ in range(depth):
        enclosed = QuantumCircuit(2, 2)
        enclosed.append(BoxOp(body), [0, 1], [1, 0], copy=False)
        body = enclosed

    circuit = QuantumCircuit(arch.n_phys, 2)
    circuit.h(0)
    circuit.append(BoxOp(body), [0, 2], [1, 0], copy=False)
    # The even number of inner swaps leaves the measurement on formal bit 0.
    # The outer box maps that bit to c[1], read on a third QPU.
    with circuit.if_test((circuit.clbits[1], 1)):
        circuit.x(4)

    previous_limit = getrecursionlimit()
    try:
        setrecursionlimit(depth)
        assert estimate_parallel_makespan(circuit, arch, model).makespan == 13.0
        assert estimate_parallel_makespan_layered(circuit, arch, model).makespan == 13.0
        trace = estimate_topology_schedule_plan(circuit, arch, model)
        assert trace.summary.makespan == 13.0 and trace.summary.remote_ops == 1
        assert audit_topology_schedule_plan(trace, arch, model, circuit) == ()
        summary = estimate_entanglement_schedule(circuit, arch, model)
        assert summary.makespan == 17.0 and summary.epr_pairs == 2
        assert audit_entanglement_schedule(summary, circuit, arch, model) == ()
    finally:
        setrecursionlimit(previous_limit)


@pytest.mark.parametrize("condition_kind", ["bit", "constant_index", "computed_index"])
def test_deep_feedback_preserves_only_its_classical_dependencies(
    condition_kind: str,
) -> None:
    from sys import getrecursionlimit, setrecursionlimit

    from qiskit.circuit.classical import expr, types

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=3.0)
    circuit = QuantumCircuit(arch.n_phys, 2)
    circuit.x(0)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.h(2)
    circuit.measure(2, 1)
    depth = 150
    condition: expr.Expr
    if condition_kind == "computed_index":
        address: expr.Expr = expr.lift(1, types.Uint(2))
        for _ in range(depth):
            address = expr.bit_not(address)
        condition = expr.index(circuit.cregs[0], address)
    else:
        condition = (
            expr.index(circuit.cregs[0], 1)
            if condition_kind == "constant_index"
            else expr.lift(circuit.clbits[1])
        )
        for _ in range(depth):
            condition = expr.logic_not(condition)
    with circuit.if_test(condition):
        circuit.x(4)
    circuit.h(4)

    # Feedback waits for c[1] to be written at time 6. The unrelated write to
    # c[0] ends at time 9 and must not delay the two operations on QPU 2.
    previous_limit = getrecursionlimit()
    try:
        setrecursionlimit(depth)
        assert estimate_parallel_makespan(circuit, arch, model).makespan == 12.0
        assert estimate_parallel_makespan_layered(circuit, arch, model).makespan == 12.0
        trace = estimate_topology_schedule_plan(circuit, arch, model)
        assert trace.summary.makespan == 12.0
        assert audit_topology_schedule_plan(trace, arch, model, circuit) == ()
        summary = estimate_entanglement_schedule(circuit, arch, model)
        assert summary.makespan == 12.0
        assert audit_entanglement_schedule(summary, circuit, arch, model) == ()
    finally:
        setrecursionlimit(previous_limit)


@pytest.mark.parametrize("inside_box", [False, True])
@pytest.mark.parametrize(("iterations", "expected"), [(0, 6.0), (1, 12.0)])
def test_classical_loop_dependencies_require_an_iteration(
    inside_box: bool, iterations: int, expected: float
) -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0)
    circuit = QuantumCircuit(arch.n_phys, 2)
    for _ in range(5):
        circuit.x(0)
    circuit.measure(0, 0)

    # The loop can carry the measurement from c[0] to c[1] only if it runs.
    target = arch.block_of_qpu(1).compute[0]
    if inside_box:
        with circuit.box():
            circuit.x(target)
            with circuit.for_loop(range(iterations)):
                circuit.store(circuit.clbits[1], circuit.clbits[0])
    else:
        with circuit.for_loop(range(iterations)):
            circuit.store(circuit.clbits[1], circuit.clbits[0])
    with circuit.if_test((circuit.clbits[1], 1)):
        circuit.x(target)
    for _ in range(4 if inside_box else 5):
        circuit.x(target)

    assert estimate_parallel_makespan(circuit, arch, model).makespan == expected
    assert estimate_parallel_makespan_layered(circuit, arch, model).makespan == expected
    trace = estimate_topology_schedule_plan(circuit, arch, model)
    assert trace.summary.makespan == expected
    assert audit_topology_schedule_plan(trace, arch, model, circuit) == ()
    summary = estimate_entanglement_schedule(circuit, arch, model)
    assert summary.makespan == expected
    assert audit_entanglement_schedule(summary, circuit, arch, model) == ()


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize(("measure_first", "expected"), [(False, 2.0), (True, 4.0)])
def test_loop_exit_limits_classical_timing_dependencies(
    jump: str, conditional: bool, measure_first: bool, expected: float
) -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=2.0)
    circuit = QuantumCircuit(arch.n_phys, 2)
    with circuit.for_loop(range(2)):
        circuit.x(0)
        with (
            circuit.if_test((circuit.clbits[1], True)) if conditional else nullcontext()
        ):
            if measure_first:
                circuit.measure(0, 0)
            getattr(circuit, jump)()
            if not measure_first:
                circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.x(arch.block_of_qpu(1).compute[0])

    assert estimate_parallel_makespan(circuit, arch, model).makespan == expected
    assert estimate_parallel_makespan_layered(circuit, arch, model).makespan == expected
    plan = estimate_topology_schedule_plan(circuit, arch, model)
    assert plan.summary.makespan == expected
    assert audit_topology_schedule_plan(plan, arch, model, circuit) == ()
    summary = estimate_entanglement_schedule(circuit, arch, model)
    assert summary.makespan == expected
    assert audit_entanglement_schedule(summary, circuit, arch, model) == ()


@pytest.mark.parametrize(
    ("branch", "exhaustive", "expected"),
    [
        ("if", True, 3.0),
        ("if", False, 5.0),
        ("switch_default", True, 3.0),
        ("switch_cases", True, 3.0),
        ("switch_cases", False, 5.0),
        ("nested_if", True, 3.0),
        ("nested_if", False, 5.0),
        ("nested_loop", True, 5.0),
    ],
)
def test_schedule_skips_loop_tails_only_after_an_exhaustive_exit(
    branch: str, exhaustive: bool, expected: float
) -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=2.0, twoq=3.0)
    circuit = QuantumCircuit(arch.n_phys, 3)
    with circuit.for_loop(range(2)):
        circuit.cx(0, 1)
        if branch in ("switch_default", "switch_cases"):
            with circuit.switch(circuit.clbits[1]) as case:
                with case(1):
                    circuit.break_loop()
                if exhaustive:
                    with case(case.DEFAULT if branch == "switch_default" else 0):
                        circuit.continue_loop()
        elif branch == "nested_loop":
            with circuit.for_loop(range(1)):
                circuit.break_loop()
        else:
            with circuit.if_test((circuit.clbits[1], True)) as otherwise:
                circuit.break_loop()
            if exhaustive or branch == "nested_if":
                with otherwise:
                    if branch == "nested_if":
                        with circuit.if_test((circuit.clbits[2], True)) as inner_else:
                            circuit.continue_loop()
                        if exhaustive:
                            with inner_else:
                                circuit.break_loop()
                    else:
                        circuit.continue_loop()
        circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.x(arch.block_of_qpu(1).compute[0])

    assert estimate_parallel_makespan(circuit, arch, model).makespan == expected
    assert estimate_parallel_makespan_layered(circuit, arch, model).makespan == expected
    plan = estimate_topology_schedule_plan(circuit, arch, model)
    assert plan.summary.makespan == expected
    assert audit_topology_schedule_plan(plan, arch, model, circuit) == ()
    summary = estimate_entanglement_schedule(circuit, arch, model)
    assert summary.makespan == expected
    assert audit_entanglement_schedule(summary, circuit, arch, model) == ()


@pytest.mark.parametrize(
    ("literal", "reads_in_true_arm", "expected"),
    [
        (True, False, 6.0),
        (False, False, 12.0),
        (True, True, 12.0),
        (False, True, 6.0),
        (None, False, 12.0),
    ],
)
@pytest.mark.parametrize("kind", ["if", "switch"])
@pytest.mark.parametrize("selector_kind", ["literal", "computed", "indexed"])
def test_constant_branch_classical_dependencies_come_from_the_selected_arm(
    literal: bool | None,
    reads_in_true_arm: bool,
    expected: float,
    kind: str,
    selector_kind: str,
) -> None:
    from qiskit.circuit.classical import expr, types

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0)
    circuit = QuantumCircuit(arch.n_phys, 2)
    for _ in range(5):
        circuit.x(0)
    circuit.measure(0, 0)

    target = arch.block_of_qpu(1).compute[0]
    if selector_kind == "indexed":
        word, offset = (
            (circuit.cregs[0], 1)
            if literal is None
            else (expr.Value(42 + int(literal), types.Uint(8)), 0)
        )
        condition = expr.index(word, offset)
    else:
        condition = expr.lift(circuit.clbits[1] if literal is None else literal)
    if selector_kind == "computed":
        condition = expr.logic_not(expr.logic_not(condition))

    def arm(is_true: bool) -> None:
        if reads_in_true_arm == is_true:
            circuit.store(circuit.clbits[1], circuit.clbits[0])
        circuit.x(target)

    if kind == "if":
        with circuit.if_test(condition) as otherwise:
            arm(True)
        with otherwise:
            arm(False)
    else:
        with circuit.switch(condition) as case:
            with case(1):
                arm(True)
            with case(case.DEFAULT):
                arm(False)
    for _ in range(5):
        circuit.x(target)

    assert estimate_parallel_makespan(circuit, arch, model).makespan == expected
    assert estimate_parallel_makespan_layered(circuit, arch, model).makespan == expected
    trace = estimate_topology_schedule_plan(circuit, arch, model)
    assert trace.summary.makespan == expected
    assert audit_topology_schedule_plan(trace, arch, model, circuit) == ()
    summary = estimate_entanglement_schedule(circuit, arch, model)
    assert summary.makespan == expected
    assert audit_entanglement_schedule(summary, circuit, arch, model) == ()


@pytest.mark.parametrize(("literal", "expected"), [(False, 6.0), (None, 12.0)])
def test_zero_iteration_while_has_no_classical_timing_dependencies(
    literal: bool | None, expected: float
) -> None:
    from qiskit.circuit.classical import expr

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0)
    circuit = QuantumCircuit(arch.n_phys, 2)
    for _ in range(5):
        circuit.x(0)
    circuit.measure(0, 0)

    target = arch.block_of_qpu(1).compute[0]
    predicate = expr.lift(circuit.clbits[1] if literal is None else literal)
    with circuit.box():
        circuit.x(target)
        with circuit.while_loop(predicate):
            circuit.store(circuit.clbits[1], circuit.clbits[0])
            circuit.break_loop()
    for _ in range(5):
        circuit.x(target)

    assert estimate_parallel_makespan(circuit, arch, model).makespan == expected
    assert estimate_parallel_makespan_layered(circuit, arch, model).makespan == expected
    topology = estimate_topology_schedule_plan(circuit, arch, model)
    assert topology.summary.makespan == expected
    assert audit_topology_schedule_plan(topology, arch, model, circuit) == ()
    entanglement = estimate_entanglement_schedule(circuit, arch, model)
    assert entanglement.makespan == expected
    assert audit_entanglement_schedule(entanglement, circuit, arch, model) == ()


def _feedforward_through(kind: str, arch: MultiQPUArchitecture) -> QuantumCircuit:
    """QPU 0 measures at t = 50..51; QPU 1 conditions on the result."""
    from qiskit import ClassicalRegister, QuantumRegister

    bits = ClassicalRegister(2, "c")
    qc = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), bits)
    for _ in range(50):
        qc.x(0)
    qc.measure(0, bits[0])
    condition: object
    if kind == "direct":
        condition = (bits[0], 1)
    elif kind == "store clbit":
        qc.store(bits[1], bits[0])
        condition = (bits[1], 1)
    elif kind == "store var":
        flag = qc.add_var("flag", False)
        qc.store(flag, bits[0])
        condition = flag
    else:  # a block acting on classical data only
        with qc.if_test((bits[0], 1)):
            qc.store(bits[1], True)
        condition = (bits[1], 1)
    with qc.if_test(condition):  # type: ignore[arg-type]
        qc.x(arch.cfg.compute_qubits_per_qpu + arch.cfg.comm_qubits_per_qpu)
    return qc


@pytest.mark.parametrize(
    "kind", ["direct", "store clbit", "store var", "qubit-less if"]
)
def test_list_estimators_follow_data_through_classical_stores(kind: str) -> None:
    """A copied bit or variable carries the measurement's timing with it.

    Skipping a store dropped the dependency, so the conditional on QPU 1 ran
    at t = 0, before the measurement it reads; the DAG-based estimators, which
    follow Qiskit's variable wires, never did.
    """
    from quport.schedule import estimate_entanglement_schedule

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=3, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0)
    qc = _feedforward_through(kind, arch)

    assert estimate_parallel_makespan(qc, arch, model).makespan == 52.0
    assert estimate_entanglement_schedule(qc, arch, model).makespan == 52.0
    assert estimate_parallel_makespan_layered(qc, arch, model).makespan == 52.0


@pytest.mark.parametrize("control_flow", ["if", "switch"])
@pytest.mark.parametrize("use_register", [False, True])
def test_list_estimators_follow_conditions_outside_classical_arguments(
    control_flow: str, use_register: bool
) -> None:
    from qiskit.circuit import IfElseOp, SwitchCaseOp

    from quport.schedule import estimate_entanglement_schedule

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0)
    qc = QuantumCircuit(arch.n_phys, 2)
    for _ in range(50):
        qc.x(0)
    qc.measure(0, 0)
    body = QuantumCircuit(1)
    body.x(0)
    condition = qc.cregs[0] if use_register else qc.clbits[0]
    if control_flow == "if":
        operation = IfElseOp((condition, 1), body)
    else:
        operation = SwitchCaseOp(condition, [(1, body)])
    qc.append(operation, [arch.block_of_qpu(1).compute[0]], [])
    assert not qc.data[-1].clbits

    assert estimate_parallel_makespan(qc, arch, model).makespan == 52.0
    assert estimate_entanglement_schedule(qc, arch, model).makespan == 52.0


@pytest.mark.parametrize(
    ("body_access", "expected"),
    [
        ("none", 6.0),
        ("switch", 6.0),
        ("box_independent", 6.0),
        ("box_dependent", 12.0),
        ("float_literal", 6.0),
        ("float_integer_literal", 6.0),
        ("float_fraction", 12.0),
        ("nested_read", 12.0),
        ("store", 12.0),
        ("else_measure", 12.0),
        ("dynamic_index", 12.0),
        ("captured_var", 12.0),
    ],
)
def test_indexed_control_schedules_the_bits_it_accesses(
    body_access: str, expected: float
) -> None:
    from dataclasses import replace

    from qiskit.circuit.classical import expr, types

    from quport.schedule import (
        audit_entanglement_schedule,
        audit_topology_schedule_plan,
        estimate_entanglement_schedule,
        estimate_topology_schedule_plan,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0)
    qc = QuantumCircuit(arch.n_phys, 2)
    target = arch.block_of_qpu(1).compute[0]
    bits = qc.cregs[0]
    for _ in range(5):
        qc.x(0)
    qc.measure(0, bits[1])
    flag = None
    if body_access == "captured_var":
        flag = qc.add_var("flag", False)
        qc.store(flag, bits[1])
    if body_access == "dynamic_index":
        index = qc.add_var("index", expr.lift(0, types.Uint(1)))
    elif body_access.startswith("float_"):
        value = {
            "float_literal": 0.0,
            "float_integer_literal": 0,
            "float_fraction": 0.5,
        }[body_access]
        index = expr.cast(expr.Value(value, types.Float()), types.Uint(1))
    else:
        index = 0
    selector = expr.index(bits, index)
    if body_access == "switch":
        with qc.switch(selector) as case:
            with case(1):
                qc.x(target)
    elif body_access in {"box_independent", "box_dependent"}:
        with qc.box():
            qc.store(expr.index(bits, int(body_access == "box_dependent")), True)
            qc.x(target)
    else:
        with qc.if_test(selector) as otherwise:
            qc.x(target)
            if body_access == "nested_read":
                with qc.if_test((bits[1], 1)):
                    qc.x(target)
            elif body_access == "store":
                qc.store(expr.index(bits, 1), True)
            elif flag is not None:
                with qc.if_test(flag):
                    qc.x(target)
        if body_access == "else_measure":
            with otherwise:
                qc.measure(target, bits[1])
    assert set(qc.data[-1].clbits) == set(bits)
    for _ in range(5):
        qc.x(target)

    assert estimate_parallel_makespan(qc, arch, model).makespan == expected
    assert estimate_parallel_makespan_layered(qc, arch, model).makespan == expected
    topology = estimate_topology_schedule_plan(qc, arch, model)
    assert topology.summary.makespan == expected
    assert audit_topology_schedule_plan(topology, arch, model, qc) == ()
    entanglement = estimate_entanglement_schedule(qc, arch, model)
    assert entanglement.makespan == expected
    assert audit_entanglement_schedule(entanglement, qc, arch, model) == ()
    if expected == 12.0:
        forged = replace(entanglement, makespan=6.0)
        problems = audit_entanglement_schedule(forged, qc, arch, model)
        assert any("gate dependency chain" in problem for problem in problems)


def test_indexed_control_maps_body_bits_by_operand_position() -> None:
    from qiskit.circuit import IfElseOp
    from qiskit.circuit.classical import expr

    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0)
    qc = QuantumCircuit(arch.n_phys, 2)
    bits = qc.cregs[0]
    target = arch.block_of_qpu(1).compute[0]
    for _ in range(5):
        qc.x(0)
    qc.measure(0, bits[1])

    body = QuantumCircuit(1, 2)
    body.measure(0, body.clbits[0])
    # The first body bit is bound to the outer circuit's second bit.
    qc.append(IfElseOp(expr.index(bits, 0), body), [target], [bits[1], bits[0]])
    for _ in range(5):
        qc.x(target)

    assert estimate_parallel_makespan(qc, arch, model).makespan == 12.0
    assert estimate_parallel_makespan_layered(qc, arch, model).makespan == 12.0
    assert estimate_parallel_makespan_topology(qc, arch, model).makespan == 12.0
    summary = estimate_entanglement_schedule(qc, arch, model)
    assert summary.makespan == 12.0
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()


@pytest.mark.parametrize(
    ("read", "expected", "expected_layered"),
    [("none", 6.0, 6.0), ("ready", 6.0, 7.0), ("delayed", 12.0, 12.0)],
)
@pytest.mark.parametrize("capture_stretch", [False, True])
def test_box_waits_only_for_captured_variables_it_uses(
    read: str, expected: float, expected_layered: float, capture_stretch: bool
) -> None:
    from qiskit.circuit import BoxOp

    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0)
    circuit = QuantumCircuit(arch.n_phys, 1)
    ready = circuit.add_var("ready", True)
    delayed = circuit.add_var("delayed", False)
    for _ in range(5):
        circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(delayed, circuit.clbits[0])

    stretches = [circuit.add_stretch("duration")] if capture_stretch else []
    body = QuantumCircuit(1, captures=[ready, delayed, *stretches])
    if read == "none":
        body.x(0)
    else:
        with body.if_test(ready if read == "ready" else delayed):
            body.x(0)
    for stretch in stretches:
        body.delay(stretch, 0)
    circuit.append(BoxOp(body), [arch.block])
    assert set(body.iter_captured_vars()) == {ready, delayed}
    for _ in range(5):
        circuit.x(arch.block)

    assert estimate_parallel_makespan(circuit, arch, model).makespan == expected
    # The ready variable's initial Store occupies a DAG layer alongside an X.
    layered = estimate_parallel_makespan_layered(circuit, arch, model)
    assert layered.makespan == expected_layered
    topology = estimate_topology_schedule_plan(circuit, arch, model)
    assert topology.summary.makespan == expected_layered
    assert audit_topology_schedule_plan(topology, arch, model, circuit) == ()
    entanglement = estimate_entanglement_schedule(circuit, arch, model)
    assert entanglement.makespan == expected
    assert audit_entanglement_schedule(entanglement, circuit, arch, model) == ()


@pytest.mark.parametrize("custom_store", [False, True])
def test_indexed_store_does_not_wait_for_an_unrelated_register_bit(
    custom_store: bool,
) -> None:
    from qiskit.circuit import Store
    from qiskit.circuit.classical import expr

    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    class UnchangedStore(Store):
        __slots__ = ()

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    model = LatencyModel(oneq=1.0)
    qc = QuantumCircuit(arch.n_phys, 3)
    bits = qc.cregs[0]
    target = arch.block_of_qpu(1).compute[0]
    for _ in range(5):
        qc.x(0)
    qc.measure(0, bits[1])
    target_bit = expr.index(bits, 0)
    if custom_store:
        qc.append(UnchangedStore(target_bit, expr.lift(True)), [], [])
    else:
        qc.store(target_bit, True)
    qc.store(bits[2], expr.index(bits, 0))
    with qc.if_test((bits[2], 1)):
        qc.x(target)
    for _ in range(5):
        qc.x(target)

    assert estimate_parallel_makespan(qc, arch, model).makespan == 6.0
    assert estimate_parallel_makespan_layered(qc, arch, model).makespan == 8.0
    assert estimate_parallel_makespan_topology(qc, arch, model).makespan == 8.0
    summary = estimate_entanglement_schedule(qc, arch, model)
    assert summary.makespan == 6.0
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()


def test_audit_range_checks_penalty_rounds_too() -> None:
    import dataclasses

    from quport.schedule import TopologySchedulePlan, audit_topology_schedule_plan

    model = LatencyModel()
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    qc = QuantumCircuit(2)
    qc.cx(0, 1)  # no comm ports: one penalty round
    plan = estimate_topology_schedule_plan(qc, arch, model)
    assert audit_topology_schedule_plan(plan, arch, model, qc) == ()

    penalty = plan.layers[0].remote_rounds[0]
    assert penalty.unschedulable_ops == 1
    forged = TopologySchedulePlan(
        plan.summary,
        (
            dataclasses.replace(
                plan.layers[0],
                remote_rounds=(dataclasses.replace(penalty, qpu_pairs=((7, 99),)),),
            ),
        ),
    )
    problems = audit_topology_schedule_plan(forged, arch, model, qc)
    assert any("outside the 2-QPU architecture" in problem for problem in problems)


def test_audit_refuses_a_real_round_over_an_unreachable_or_self_pair() -> None:
    """Only a penalty round can stand for an operation no route serves."""
    import dataclasses

    from quport.schedule import (
        LayerScheduleTrace,
        RemoteRoundTrace,
        TopologySchedulePlan,
        audit_topology_schedule_plan,
    )

    model = LatencyModel()
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            inter_topology="degree_d",
            inter_degree=0,
        )
    )
    qc = QuantumCircuit(4)
    qc.cx(0, 2)
    plan = estimate_topology_schedule_plan(qc, arch, model)
    assert plan.layers[0].remote_rounds[0].unschedulable_ops == 1

    def single_round(pair: tuple[int, int], ports: tuple[int, int], duration: float):
        rnd = RemoteRoundTrace(0, 0, (pair,), duration, ports, (), 0, 0.0, duration)
        return TopologySchedulePlan(
            dataclasses.replace(
                plan.summary, makespan=duration, peak_qpu_ports_used=max(ports)
            ),
            (LayerScheduleTrace(0, 0.0, 1, (rnd,), duration, 0.0, duration),),
        )

    distance = arch.qpu_shortest_paths().dist[0][1]
    duration = (
        distance * model.epr_gen
        + model.classical_rtt * 0.5
        + model.remote_gate_overhead
    )
    problems = audit_topology_schedule_plan(
        single_round((0, 1), (1, 1), duration), arch, model, qc
    )
    assert any("unreachable QPUs" in problem for problem in problems)

    connected = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=2)
    )
    plan = estimate_topology_schedule_plan(QuantumCircuit(6), connected, model)
    problems = audit_topology_schedule_plan(
        single_round((1, 1), (0, 2), model.classical_rtt * 0.5), connected, model
    )
    assert any("name one QPU twice" in problem for problem in problems)


def _all_estimators() -> tuple[object, ...]:
    from quport.schedule import estimate_entanglement_schedule

    return (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
        estimate_entanglement_schedule,
    )


def _named(name: str, body: QuantumCircuit) -> object:
    gate = body.to_gate()
    gate.name = name
    return gate


def test_a_gate_named_store_is_scheduled_as_a_gate() -> None:
    """The list estimators took it for a classical store and read its target."""
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    flip = QuantumCircuit(1)
    flip.x(0)
    spans = {}
    for name in ("mystore", "store"):
        qc = QuantumCircuit(arch.n_phys)
        qc.h(0)
        qc.cx(0, 1)
        try:
            qc.append(_named(name, flip), [1])
        except IndexError:
            if name != "store":
                raise
            pytest.skip("this Qiskit release reserves the name 'store'")
        spans[name] = [
            estimate(qc, arch, LatencyModel()).makespan  # type: ignore[operator]
            for estimate in _all_estimators()
        ]
    assert spans["store"] == spans["mystore"]


def test_a_zero_qubit_gate_named_barrier_is_scheduled_as_a_gate() -> None:
    """Taken for a barrier by name, it fell through to code indexing its qubits."""
    import math

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    spans = {}
    for name in ("phase", "barrier"):
        qc = QuantumCircuit(arch.n_phys)
        qc.h(0)
        qc.append(_named(name, QuantumCircuit(0, global_phase=math.pi)), [])
        qc.cx(0, 2)
        spans[name] = [
            estimate(qc, arch, LatencyModel()).makespan  # type: ignore[operator]
            for estimate in _all_estimators()
        ]
    assert spans["barrier"] == spans["phase"]


def test_only_qiskits_swap_is_charged_swap_latency() -> None:
    """A custom ``swap`` that is one CX cost three times a CX in every estimator."""
    from qiskit.circuit.library import CXGate, SwapGate

    class AuthoredSwap(SwapGate):
        def __array__(self, dtype=None, copy=None):
            return CXGate().__array__(dtype=dtype, copy=copy)

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    one_cx = QuantumCircuit(2)
    one_cx.cx(0, 1)
    model = LatencyModel()
    authored_swap = AuthoredSwap().to_mutable()
    authored_swap.name = "authored_swap"
    for gate, expected in (
        (_named("swap", one_cx), model.twoq),
        (authored_swap, model.twoq),
        (None, model.swap),
    ):
        qc = QuantumCircuit(2)
        if gate is None:
            qc.swap(0, 1)
        else:
            qc.append(gate, [0, 1])
        for estimate in _all_estimators():
            assert estimate(qc, arch, model).makespan == expected  # type: ignore[operator]


@pytest.mark.parametrize("estimate", _all_estimators())
def test_schedule_rejects_makespan_overflow(estimate: object) -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.h(0)

    with pytest.raises(ValueError, match="schedule makespan must be finite"):
        estimate(qc, arch, LatencyModel(oneq=1e308))  # type: ignore[operator]


def test_remote_schedulers_keep_small_latency_components() -> None:
    from quport.schedule import estimate_entanglement_schedule

    large = 2.0**53
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            async_classical=False,
        )
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 2)
    model = LatencyModel(
        twoq=0.0, epr_gen=large, classical_rtt=1.0, remote_gate_overhead=1.0
    )
    assert estimate_parallel_makespan(qc, arch, model).makespan == large + 2.0
    assert estimate_parallel_makespan_layered(qc, arch, model).makespan == large + 2.0
    trace = estimate_topology_schedule_plan(qc, arch, model)
    assert trace.summary.makespan == large + 2.0
    assert audit_topology_schedule_plan(trace, arch, model) == ()
    assert estimate_entanglement_schedule(qc, arch, model).makespan == large + 4.0


def test_topology_cost_keeps_small_switch_reconfiguration() -> None:
    large = 2.0**53
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            inter_topology="switch",
            async_classical=False,
            switch_reconfig_delay=1.0,
        )
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 2)
    model = LatencyModel(epr_gen=large, classical_rtt=1.0, remote_gate_overhead=0.0)
    plan = estimate_topology_schedule_plan(qc, arch, model)
    assert plan.layers[0].remote_rounds[0].duration == large + 2.0
    assert audit_topology_schedule_plan(plan, arch, model) == ()


def test_topology_clock_keeps_small_reconfigurations_across_layers() -> None:
    large = 2.0**53
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            inter_topology="switch",
            switch_reconfig_delay=1.0,
        )
    )
    qc = QuantumCircuit(arch.n_phys)
    a, b = (arch.block_of_qpu(qpu).compute[0] for qpu in range(2))
    qc.h(a)
    for _ in range(4):
        qc.cx(a, b)
    model = LatencyModel(
        oneq=large, epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )

    plan = estimate_topology_schedule_plan(qc, arch, model)
    assert plan.summary.makespan == large + 4.0
    assert [layer.end_time for layer in plan.layers] == [
        large,
        large,
        large + 2.0,
        large + 4.0,
        large + 4.0,
    ]
    assert all(layer.duration == 1.0 for layer in plan.layers[1:])


def test_topology_round_clock_keeps_unrounded_switch_reconfigurations() -> None:
    large = 2.0**53
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=5,
            comm_qubits_per_qpu=1,
            inter_topology="switch",
            switch_reconfig_delay=1.0,
        )
    )
    qc = QuantumCircuit(arch.n_phys)
    left, right = (arch.block_of_qpu(qpu).compute for qpu in range(2))
    for a, b in zip(left, right, strict=True):
        qc.cx(a, b)
    model = LatencyModel(epr_gen=large, classical_rtt=0.0, remote_gate_overhead=0.0)

    plan = estimate_topology_schedule_plan(qc, arch, model)
    (layer,) = plan.layers
    assert len(layer.remote_rounds) == 5
    assert all(rnd.duration == large for rnd in layer.remote_rounds)
    assert all(
        a.end_time == b.start_time
        for a, b in zip(layer.remote_rounds[:-1], layer.remote_rounds[1:], strict=True)
    )
    assert layer.remote_rounds[-1].end_time == layer.end_time == 5 * large + 8.0
    assert plan.summary.makespan == layer.duration == layer.end_time


def test_topology_hop_scaling_does_not_round_before_adding_classical_latency() -> None:
    from sys import float_info

    hops = 11
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2 * hops,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            inter_topology="ring",
            async_classical=False,
        )
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(arch.block_of_qpu(0).compute[0], arch.block_of_qpu(hops).compute[0])
    maximum = float_info.max
    model = LatencyModel(
        epr_gen=maximum / hops,
        classical_rtt=ulp(maximum) / 2.0,
        remote_gate_overhead=0.0,
    )

    # Hop scaling rounds the EPR term up to max. Adding another half ULP
    # then overflows, although rounding the complete latency gives max.
    plan = estimate_topology_schedule_plan(qc, arch, model)
    (rnd,) = plan.layers[0].remote_rounds
    assert rnd.duration == plan.summary.makespan == maximum


def test_layered_schedule_keeps_small_serial_layers() -> None:
    large = 2.0**53
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(0, 1)

    # Overflow in unused remote components must not make a local schedule fail.
    model = LatencyModel(oneq=large, twoq=1.0, epr_gen=1e308, classical_rtt=1e308)
    assert estimate_parallel_makespan_layered(qc, arch, model).makespan == large + 2.0
    assert estimate_parallel_makespan(qc, arch, model).remote_ops == 0


def test_audit_rejects_a_penalty_round_naming_only_one_qpu() -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 1)
    model = LatencyModel()
    plan = estimate_topology_schedule_plan(qc, arch, model)
    bad_plan = _replace_first_round(plan, 0, qpu_pairs=((1, 1),))

    problems = audit_topology_schedule_plan(bad_plan, arch, model)
    assert any("name one QPU twice" in problem for problem in problems)


def test_audit_refuses_a_round_over_the_switch_pair_budget() -> None:
    """Two distinct pairs merged into one round on a 1-pair switch passed."""
    import dataclasses

    from quport.schedule import audit_topology_schedule_plan

    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
        switch_parallel_links=1,
    )
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 2)  # QPUs 0-1
    qc.cx(4, 6)  # QPUs 2-3, same layer
    plan = estimate_topology_schedule_plan(qc, arch, model)
    assert audit_topology_schedule_plan(plan, arch, model, mapped=qc) == ()

    layer = plan.layers[0]
    first, second = layer.remote_rounds
    merged = dataclasses.replace(
        first,
        qpu_pairs=first.qpu_pairs + second.qpu_pairs,
        qpu_ports_used=tuple(
            a + b for a, b in zip(first.qpu_ports_used, second.qpu_ports_used)
        ),
        link_utilization=tuple(
            sorted(first.link_utilization + second.link_utilization)
        ),
    )
    tampered = dataclasses.replace(
        plan,
        layers=(
            dataclasses.replace(
                layer,
                remote_rounds=(merged,),
                duration=merged.duration,
                end_time=layer.start_time + merged.duration,
            ),
        ),
        summary=dataclasses.replace(
            plan.summary, makespan=merged.duration, remote_rounds=1
        ),
    )

    problems = audit_topology_schedule_plan(tampered, arch, model, mapped=qc)
    assert any("switch budget is 1" in problem for problem in problems)


def test_audit_refuses_a_penalty_round_for_a_servable_operation() -> None:
    """A penalty round stands only for what no port, link or route can serve;
    turning a servable cx into one took the makespan from 260 to 1e9 unnoticed."""
    import dataclasses

    from quport.schedule import UNSCHEDULABLE_PENALTY, audit_topology_schedule_plan

    model = LatencyModel()
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            inter_topology="ring",
        )
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 2)
    plan = estimate_topology_schedule_plan(qc, arch, model)
    layer = plan.layers[0]
    (served,) = layer.remote_rounds
    penalty = dataclasses.replace(
        served,
        duration=UNSCHEDULABLE_PENALTY,
        unschedulable_ops=1,
        qpu_ports_used=(0, 0),
        link_utilization=(),
        end_time=served.start_time + UNSCHEDULABLE_PENALTY,
    )
    tampered = dataclasses.replace(
        plan,
        layers=(
            dataclasses.replace(
                layer,
                remote_rounds=(penalty,),
                duration=UNSCHEDULABLE_PENALTY,
                end_time=layer.start_time + UNSCHEDULABLE_PENALTY,
            ),
        ),
        summary=dataclasses.replace(
            plan.summary,
            makespan=UNSCHEDULABLE_PENALTY,
            peak_link_util=0,
            peak_qpu_ports_used=0,
        ),
    )

    problems = audit_topology_schedule_plan(tampered, arch, model, mapped=qc)
    assert any("are there to serve" in problem for problem in problems)


def test_audit_refuses_a_penalty_round_that_claims_resources() -> None:
    import dataclasses

    from quport.schedule import audit_topology_schedule_plan

    model = LatencyModel()
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 1)
    plan = estimate_topology_schedule_plan(qc, arch, model)
    assert audit_topology_schedule_plan(plan, arch, model, mapped=qc) == ()
    layer = plan.layers[0]
    (penalty,) = layer.remote_rounds
    claiming = dataclasses.replace(penalty, link_utilization=(((0, 1), 0),))
    tampered = dataclasses.replace(
        plan, layers=(dataclasses.replace(layer, remote_rounds=(claiming,)),)
    )

    problems = audit_topology_schedule_plan(tampered, arch, model, mapped=qc)
    assert any("places nothing" in problem for problem in problems)


def test_validate_network_limits_reports_a_bad_port_count_as_a_value_error() -> None:
    from quport.schedule import validate_network_limits

    with pytest.raises(ValueError, match="comm_qubits_per_qpu"):
        validate_network_limits(
            MultiQPUConfig(inter_topology="clos", comm_qubits_per_qpu="2")  # type: ignore[arg-type]
        )


def test_audit_refuses_a_penalty_round_folding_several_operations() -> None:
    """The estimator charges one penalty round per operation it cannot place.
    Folding a servable operation into an unservable one's penalty round, or
    two unservable ones into one, understated the makespan and passed."""
    import dataclasses

    from quport.schedule import (
        audit_topology_schedule_plan,
        estimate_topology_schedule_plan,
    )

    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=1,
    )
    arch = MultiQPUArchitecture(cfg)
    lat = LatencyModel()
    sp = arch.qpu_shortest_paths()
    assert sp.dist[0][2] < UNREACHABLE_DISTANCE <= sp.dist[0][1]
    first = [arch.block_of_qpu(qpu).compute[0] for qpu in range(4)]
    port = [arch.block_of_qpu(qpu).comm[0] for qpu in range(4)]

    for partners in ((2, 1), (1, 3)):
        mapped = QuantumCircuit(arch.n_phys)
        mapped.cx(first[0], first[partners[0]])
        mapped.cx(port[0], first[partners[1]])
        plan = estimate_topology_schedule_plan(mapped, arch, lat)
        assert audit_topology_schedule_plan(plan, arch, lat, mapped) == ()

        layer = plan.layers[0]
        penalty = next(rnd for rnd in layer.remote_rounds if rnd.unschedulable_ops)
        folded = dataclasses.replace(
            penalty,
            round_index=0,
            qpu_pairs=tuple(rnd.qpu_pairs[0] for rnd in layer.remote_rounds),
            unschedulable_ops=len(layer.remote_rounds),
        )
        tampered = dataclasses.replace(
            plan,
            layers=(
                dataclasses.replace(
                    layer,
                    remote_rounds=(folded,),
                    duration=folded.duration,
                    end_time=layer.start_time + folded.duration,
                ),
            ),
            summary=dataclasses.replace(
                plan.summary,
                makespan=folded.duration,
                remote_rounds=1,
                peak_link_util=0,
                peak_qpu_ports_used=0,
            ),
        )

        problems = audit_topology_schedule_plan(tampered, arch, lat, mapped)
        assert any("stands for exactly one" in problem for problem in problems)


@pytest.mark.parametrize("dtype_name", ["int64", "uint64"])
def test_audit_does_not_overflow_when_tallying_invalid_penalties(
    dtype_name: str,
) -> None:
    from dataclasses import replace

    import numpy as np

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=2,
            comm_qubits_per_qpu=1,
            inter_topology="degree_d",
            inter_degree=0,
        )
    )
    model = LatencyModel()
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, arch.block)
    mapped.cx(1, arch.block + 1)
    plan = estimate_topology_schedule_plan(mapped, arch, model)
    (layer,) = plan.layers
    dtype = np.dtype(dtype_name)
    count = dtype.type(np.iinfo(dtype).max)
    rounds = tuple(replace(rnd, unschedulable_ops=count) for rnd in layer.remote_rounds)
    total = int(count) * len(rounds)
    tampered = replace(
        plan,
        summary=replace(plan.summary, remote_ops=total),
        layers=(replace(layer, remote_ops=total, remote_rounds=rounds),),
    )

    problems = audit_topology_schedule_plan(tampered, arch, model)
    assert len(problems) == 2
    assert all("stands for exactly one" in problem for problem in problems)
