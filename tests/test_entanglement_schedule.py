# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
from math import ulp

import pytest

pytest.importorskip("qiskit")

from qiskit import QuantumCircuit

from quport.aggregation import aggregate_remote_operations
from quport.architecture import MultiQPUArchitecture
from quport.config import LatencyModel, MultiQPUConfig
from quport.pipeline import random_benchmark_circuit
from quport.schedule import estimate_entanglement_schedule

UNBOUNDED_PORTS = 1_000_000


def _arch(**overrides: object) -> MultiQPUArchitecture:
    settings: dict[str, object] = {
        "n_qpus": 2,
        "compute_qubits_per_qpu": 3,
        "comm_qubits_per_qpu": 1,
        "intra_topology": "clique",
        "inter_topology": "switch",
    }
    settings.update(overrides)
    return MultiQPUArchitecture(MultiQPUConfig(**settings))  # type: ignore[arg-type]


def test_timings_match_the_protocol_by_hand() -> None:
    """One cat block, two gates, default latencies -- every term checked.

    With ``async_overlap=0.5`` the effective classical round trip is 10. The
    block therefore runs: distribute (200) + entangler classical message (10) +
    protocol overhead (50) = 260 before the first gate; two local two-qubit
    gates at 10 each; then a disentangler message of 10.
    """
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)
    qc.cx(0, 5)

    summary = estimate_entanglement_schedule(qc, arch, LatencyModel())

    assert summary.blocks == 1
    assert summary.epr_pairs == 1
    assert summary.remote_gates == 2
    assert summary.unschedulable_gates == 0
    assert summary.makespan == pytest.approx(260.0 + 10.0 + 10.0 + 10.0)
    assert summary.entanglement_time == pytest.approx(200.0)
    assert summary.link_busy_time == (((0, 1), 200.0),)
    assert summary.peak_ports_in_use == (1, 1)
    assert summary.port_busy_time == pytest.approx((260.0, 290.0))
    assert summary.qpu_busy_time == pytest.approx((0.0, 20.0))


def test_qpu_busy_time_keeps_small_parallel_gate_durations() -> None:
    from quport.schedule import audit_entanglement_schedule

    large = 2.0**53
    arch = _arch(n_qpus=1, compute_qubits_per_qpu=3, comm_qubits_per_qpu=0)
    model = LatencyModel(oneq=large, twoq=1.0)
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(1, 2)
    qc.cx(1, 2)

    summary = estimate_entanglement_schedule(qc, arch, model)
    assert summary.makespan == large
    assert summary.qpu_busy_time == (large + 2.0,)
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()


def test_gate_clocks_preserve_integral_durations_until_report_rounding() -> None:
    from dataclasses import replace

    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
    )

    large = 2**53 + 1
    arch = _arch(n_qpus=1, compute_qubits_per_qpu=3, comm_qubits_per_qpu=0)
    model = LatencyModel(oneq=large, twoq=1)
    parallel = QuantumCircuit(3)
    parallel.h(0)
    parallel.cx(1, 2)

    summary = estimate_entanglement_schedule(parallel, arch, model)
    assert summary.makespan == float(large)
    assert summary.qpu_busy_time == (float(large + 1),)
    assert audit_entanglement_schedule(summary, parallel, arch, model) == ()
    legacy = replace(summary, qpu_busy_time=(float(large),))
    assert audit_entanglement_schedule(legacy, parallel, arch, model) == ()

    serial = QuantumCircuit(3)
    serial.h(0)
    serial.cx(0, 1)
    for estimate in (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_entanglement_schedule,
    ):
        assert estimate(serial, arch, model).makespan == float(large + 1)


def test_aggregation_beats_one_transaction_per_gate() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)
    qc.cx(0, 5)

    aggregated = estimate_entanglement_schedule(qc, arch, LatencyModel())
    per_gate = estimate_entanglement_schedule(
        qc,
        arch,
        LatencyModel(),
        plan=aggregate_remote_operations(qc, arch, max_block_gates=1),
    )

    assert per_gate.epr_pairs == 2
    assert aggregated.epr_pairs == 1
    assert aggregated.makespan < per_gate.makespan


def test_epr_success_probability_scales_distribution_time() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)

    deterministic = estimate_entanglement_schedule(qc, arch, LatencyModel())
    heralded = estimate_entanglement_schedule(
        qc, arch, LatencyModel(epr_success_prob=0.25)
    )

    assert heralded.entanglement_time == pytest.approx(
        deterministic.entanglement_time * 4.0
    )
    assert heralded.makespan == pytest.approx(
        deterministic.makespan + 3.0 * deterministic.entanglement_time
    )


def test_expected_distribution_keeps_integral_epr_latency() -> None:
    from dataclasses import replace
    from fractions import Fraction

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(async_classical=False)
    model = LatencyModel(
        twoq=0,
        epr_gen=2**53 + 1,
        epr_success_prob=0.7,
        classical_rtt=0,
        remote_gate_overhead=0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, arch.block)

    expected = float(Fraction(model.epr_gen) / Fraction(model.epr_success_prob))
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert expected == model.expected_epr_time()
    assert summary.makespan == summary.entanglement_time == expected
    assert summary.link_busy_time == (((0, 1), expected),)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    old_model = replace(model, epr_gen=float(model.epr_gen))
    historical = estimate_entanglement_schedule(mapped, arch, old_model)
    assert historical.entanglement_time < expected
    assert audit_entanglement_schedule(historical, mapped, arch, model) == ()


def test_entanglement_rounds_expected_distribution_after_accumulating() -> None:
    from dataclasses import replace
    from fractions import Fraction

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(async_classical=False)
    model = LatencyModel(
        oneq=0.0,
        twoq=0.0,
        epr_gen=1.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
        epr_success_prob=0.9,
    )
    qc = QuantumCircuit(arch.n_phys)
    for _ in range(3):
        qc.cx(0, arch.block_of_qpu(1).compute[0])
        qc.h(0)

    expected = float(3 / Fraction(model.epr_success_prob))
    summary = estimate_entanglement_schedule(qc, arch, model)
    assert summary.makespan == summary.entanglement_time == expected
    assert summary.port_busy_time == (expected, expected)
    assert summary.link_busy_time == (((0, 1), expected),)
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()

    legacy_time = 3 * model.expected_epr_time()
    assert legacy_time != expected
    legacy = replace(
        summary,
        makespan=legacy_time,
        entanglement_time=legacy_time,
        port_busy_time=(legacy_time, legacy_time),
        link_busy_time=(((0, 1), legacy_time),),
    )
    assert audit_entanglement_schedule(legacy, qc, arch, model) == ()


def test_entanglement_keeps_finite_setup_with_probabilistic_distribution() -> None:
    from sys import float_info

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(async_classical=False)
    model = LatencyModel(
        twoq=0.0,
        epr_gen=float.fromhex("0x1.9999999999998p+1021"),
        classical_rtt=0.0,
        remote_gate_overhead=float.fromhex("0x1.8p+971"),
        epr_success_prob=0.2,
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, arch.block_of_qpu(1).compute[0])

    summary = estimate_entanglement_schedule(qc, arch, model)
    assert summary.makespan == float_info.max
    assert summary.port_busy_time == (float_info.max, float_info.max)
    assert summary.entanglement_time == model.expected_epr_time()
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()


def test_entanglement_uses_a_custom_distribution_model() -> None:
    from quport.schedule import audit_entanglement_schedule

    class CustomLatency(LatencyModel):
        def expected_epr_time(self, hops: int = 1) -> float:
            return 13.0 if hops == 2 else 3.0

    arch = _arch(n_qpus=4, inter_topology="ring", async_classical=False)
    model = CustomLatency(
        epr_gen=1.0,
        epr_success_prob=0.9,
        twoq=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, arch.block_of_qpu(2).compute[0])

    summary = estimate_entanglement_schedule(qc, arch, model)
    assert summary.makespan == 13.0
    assert summary.entanglement_time == 26.0
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()


def test_custom_distribution_keeps_integral_time_until_reporting() -> None:
    from quport.schedule import audit_entanglement_schedule

    class IntegerDistribution(LatencyModel):
        def expected_epr_time(self, hops: int = 1) -> int:
            return hops * (2**53 + 1)

    class RoundedDistribution(LatencyModel):
        def expected_epr_time(self, hops: int = 1) -> float:
            return float(hops * (2**53 + 1))

    arch = _arch(async_classical=False)
    settings = dict(twoq=1, classical_rtt=0, remote_gate_overhead=0)
    model = IntegerDistribution(**settings)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, arch.block)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == float(2**53 + 2)
    assert summary.port_busy_time == (float(2**53), float(2**53 + 2))
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    historical = estimate_entanglement_schedule(
        mapped, arch, RoundedDistribution(**settings)
    )
    assert historical.makespan == float(2**53)
    assert audit_entanglement_schedule(historical, mapped, arch, model) == ()


@pytest.mark.parametrize("positive_first", [True, False])
@pytest.mark.parametrize("comm_ports", [1, 2], ids=["shared-port", "separate-ports"])
def test_zero_duration_distribution_overlaps_busy_resources(
    positive_first: bool, comm_ports: int
) -> None:
    from quport.schedule import audit_entanglement_schedule

    class CustomLatency(LatencyModel):
        def expected_epr_time(self, hops: int = 1) -> float:
            return 100.0 if hops == 1 else 0.0

    arch = _arch(
        n_qpus=4, inter_topology="ring", comm_qubits_per_qpu=comm_ports, link_capacity=1
    )
    model = CustomLatency(
        oneq=20.0, twoq=1.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    qc = QuantumCircuit(arch.n_phys)
    long_root, short_root, _ = arch.block_of_qpu(0).compute
    near = arch.block_of_qpu(1).compute[0]
    far = arch.block_of_qpu(2).compute[0]
    gates = [(long_root, near), (short_root, far)]
    if not positive_first:
        gates.reverse()
    for root, target in gates:
        qc.cx(root, target)
    qc.x(far)

    summary = estimate_entanglement_schedule(qc, arch, model)
    # Both paths use 0--1 and QPU 0's port pool. The two-hop transfer has no
    # link or source-port occupancy. Its CX and following X finish at t=21,
    # while the one-hop block finishes at t=101.
    assert summary.makespan == 101.0
    assert summary.link_busy_time == (((0, 1), 100.0), ((1, 2), 0.0))
    assert summary.port_busy_time == (100.0, 101.0, 1.0, 0.0)
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()


@pytest.mark.parametrize("protocol", ["cat", "teleport"])
@pytest.mark.parametrize("positive_first", [False, True])
@pytest.mark.parametrize("target_waits", [False, True])
def test_instant_remote_gate_uses_no_host_interval(
    protocol: str, positive_first: bool, target_waits: bool
) -> None:
    from quport.schedule import audit_entanglement_schedule

    class CustomLatency(LatencyModel):
        def expected_epr_time(self, hops: int = 1) -> float:
            return self.epr_gen if hops == 1 else 0.0

    arch = _arch(n_qpus=4, inter_topology="ring", link_capacity=1)
    epr_gen = 30.0 if target_waits else 100.0
    model = CustomLatency(
        oneq=20.0,
        twoq=0.0,
        swap=0.0,
        epr_gen=epr_gen,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    first_source = arch.block_of_qpu(0).compute[0]
    first_target, second_target, _ = arch.block_of_qpu(1).compute
    second_source = arch.block_of_qpu(3).compute[0]
    if target_waits:
        mapped.x(second_target)

    positive = (mapped.cx, (first_source, first_target))
    instant = (
        (mapped.cx, (second_source, second_target))
        if protocol == "cat"
        else (mapped.swap, (second_target, second_source))
    )
    operations = (positive, instant) if positive_first else (instant, positive)
    for append, operands in operations:
        append(*operands)
    mapped.x(second_source if target_waits else second_target)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    # A late target delays the operation on its source qubit by 20 ticks.
    assert summary.makespan == (40.0 if target_waits else 100.0)
    assert summary.port_busy_time == (epr_gen, epr_gen, 0.0, 0.0)
    assert summary.peak_ports_in_use == (1, 1, 0, 0)
    assert summary.link_busy_time == (((0, 1), epr_gen), ((0, 3), 0.0))
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()


def test_widening_upstream_ports_preserves_an_instant_host_protocol() -> None:
    from quport.schedule import audit_entanglement_schedule

    class CustomLatency(LatencyModel):
        def expected_epr_time(self, hops: int = 1) -> float:
            return {1: 10.0, 2: 100.0, 3: 0.0}[hops]

    arch = _arch(
        n_qpus=6, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2, inter_topology="ring"
    )
    model = CustomLatency(
        oneq=20.0, twoq=0.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    occupied_target, instant_target = arch.block_of_qpu(0).compute
    occupied_source, prep_source = arch.block_of_qpu(2).compute
    other_target, instant_source = arch.block_of_qpu(3).compute
    other_source = arch.block_of_qpu(4).compute[0]
    mapped.x(instant_target)
    mapped.cx(occupied_source, occupied_target)
    mapped.cx(other_source, other_target)
    mapped.cx(prep_source, instant_source)
    mapped.cx(instant_source, instant_target)
    mapped.x(instant_target)

    narrow = [1, 2, 2, 1, 2, 2]
    wide = [1, 2, 2, 2, 2, 2]
    plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=narrow)
    # The source is ready at 20 with one upstream port and at 10 with two.
    # The gate still runs at 20, when its target is ready.
    for ports in (narrow, wide):
        summary = estimate_entanglement_schedule(
            mapped, arch, model, plan=plan, ports_per_qpu=ports
        )
        assert summary.makespan == 100.0
        assert (
            audit_entanglement_schedule(
                summary, mapped, arch, model, plan=plan, ports_per_qpu=ports
            )
            == ()
        )


@pytest.mark.parametrize("instant_first", [False, True])
@pytest.mark.parametrize("late_input", [False, True])
def test_instant_teleport_can_share_a_gate_with_a_positive_transfer(
    instant_first: bool, late_input: bool
) -> None:
    from quport.schedule import audit_entanglement_schedule

    class CustomLatency(LatencyModel):
        def expected_epr_time(self, hops: int = 1) -> float:
            return {1: 10.0, 2: 100.0, 3: 0.0}[hops]

    arch = _arch(
        n_qpus=6,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=2,
        inter_topology="ring",
        link_capacity=2,
    )
    model = CustomLatency(
        oneq=50.0, twoq=0.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    occupied_target, wide_target = arch.block_of_qpu(0).compute
    positive = arch.block_of_qpu(1).compute[0]
    occupied_source = arch.block_of_qpu(2).compute[0]
    instant = arch.block_of_qpu(3).compute[0]
    if late_input:
        mapped.x(instant)
    mapped.cx(occupied_source, occupied_target)
    order = (instant, positive) if instant_first else (positive, instant)
    wide_index = len(mapped.data)
    mapped.ccx(wide_target, *order)
    mapped.x(positive)

    plan = aggregate_remote_operations(mapped, arch)
    members = plan.blocks_by_gate_index()[wide_index]
    assert [
        (block.root_phys, block.remote_qpu, block.protocol) for block in members
    ] == [(root, 0, "teleport") for root in order]
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    # The positive member occupies the other host port throughout its round
    # trip. A late instant member still delays the gate and that return.
    assert summary.makespan == (110.0 if late_input else 100.0)
    assert summary.port_busy_time == (
        160.0 if late_input else 120.0,
        20.0,
        100.0,
        0.0,
        0.0,
        0.0,
    )
    assert summary.peak_ports_in_use == (2, 1, 1, 0, 0, 0)
    assert summary.epr_pairs == 5
    assert summary.link_busy_time == (((0, 1), 120.0), ((1, 2), 100.0), ((2, 3), 0.0))
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()

    with pytest.raises(ValueError, match="exceeds the schedule's comm-port budget"):
        estimate_entanglement_schedule(
            mapped, arch, model, plan=plan, ports_per_qpu=(1, 2, 2, 2, 2, 2)
        )


def test_entanglement_keeps_finite_setup_with_partly_hidden_messages() -> None:
    from sys import float_info

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(async_classical=True, async_overlap=2.0**-54)
    model = LatencyModel(
        twoq=0.0,
        epr_gen=0.0,
        classical_rtt=float_info.max / 2,
        remote_gate_overhead=2.0**970,
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, arch.block_of_qpu(1).compute[0])

    summary = estimate_entanglement_schedule(qc, arch, model)
    assert summary.makespan == summary.port_busy_time[1] == float_info.max
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()


@pytest.mark.parametrize(("overlap", "busy"), [(0.5, ulp(0.0)), (0.75, 0.0)])
def test_entanglement_counts_ports_whose_busy_time_rounds_to_zero(
    overlap: float, busy: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(async_classical=True, async_overlap=overlap)
    model = LatencyModel(
        twoq=0.0,
        epr_gen=0.0,
        classical_rtt=ulp(0.0),
        remote_gate_overhead=0.0,
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, arch.block_of_qpu(1).compute[0])

    summary = estimate_entanglement_schedule(qc, arch, model)
    assert summary.makespan == busy
    assert summary.port_busy_time == (0.0, busy)
    assert summary.peak_ports_in_use == (1, 1)
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()
    forged = replace(summary, peak_ports_in_use=(0, 1))
    problems = audit_entanglement_schedule(forged, qc, arch, model)
    assert any("QPU 0 reports no occupied ports" in problem for problem in problems)


@pytest.mark.parametrize("probability", [0.0, -0.5, 1.5])
def test_invalid_success_probability_is_rejected(probability: float) -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)

    with pytest.raises(ValueError, match="epr_success_prob"):
        estimate_entanglement_schedule(
            qc, arch, LatencyModel(epr_success_prob=probability)
        )


def test_distance_scales_entanglement_cost_on_a_ring() -> None:
    arch = _arch(n_qpus=4, inter_topology="ring")
    near = QuantumCircuit(arch.n_phys)
    near.cx(0, 4)  # QPU 0 -> QPU 1, one hop
    far = QuantumCircuit(arch.n_phys)
    far.cx(0, 8)  # QPU 0 -> QPU 2, two hops on a 4-QPU ring

    near_summary = estimate_entanglement_schedule(near, arch, LatencyModel())
    far_summary = estimate_entanglement_schedule(far, arch, LatencyModel())

    assert far_summary.makespan == pytest.approx(near_summary.makespan + 200.0)
    # Two hops occupy two links for the full distribution window.
    assert far_summary.entanglement_time == pytest.approx(800.0)
    assert len(far_summary.link_busy_time) == 2


def test_scarce_ports_serialise_independent_roots() -> None:
    arch = _arch(comm_qubits_per_qpu=1)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)
    qc.cx(1, 5)

    scarce = estimate_entanglement_schedule(qc, arch, LatencyModel())
    roomy = estimate_entanglement_schedule(
        qc, arch, LatencyModel(), ports_per_qpu=UNBOUNDED_PORTS
    )

    assert scarce.peak_ports_in_use[1] == 1
    assert roomy.peak_ports_in_use[1] == 2
    assert roomy.makespan < scarce.makespan


def test_link_capacity_serialises_concurrent_entanglement() -> None:
    narrow = _arch(comm_qubits_per_qpu=2, link_capacity=1)
    wide = _arch(comm_qubits_per_qpu=2, link_capacity=2)
    # With two comm ports per QPU the block size is five, so QPU 1 starts at
    # physical qubit 5.
    qc = QuantumCircuit(narrow.n_phys)
    qc.cx(0, 5)
    qc.cx(1, 6)

    narrow_summary = estimate_entanglement_schedule(qc, narrow, LatencyModel())
    wide_summary = estimate_entanglement_schedule(qc, wide, LatencyModel())

    assert narrow_summary.blocks == wide_summary.blocks == 2
    # A single channel forces the second distribution to wait for the first.
    assert narrow_summary.makespan == pytest.approx(480.0)
    assert wide_summary.makespan == pytest.approx(280.0)
    assert narrow_summary.entanglement_time == wide_summary.entanglement_time


@pytest.mark.parametrize("mixed_hops", [False, True])
def test_audit_bounds_makespan_for_indivisible_link_windows(mixed_hops: bool) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=4 if mixed_hops else 2,
        inter_topology="ring" if mixed_hops else "switch",
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=4,
        link_capacity=2,
    )
    model = LatencyModel(
        twoq=0.0,
        epr_gen=50.0 if mixed_hops else 100.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots = arch.block_of_qpu(0).compute
    target_qpu = 2 if mixed_hops else 1
    for root, target in zip(roots[:3], arch.block_of_qpu(target_qpu).compute):
        mapped.cx(root, target)
    if mixed_hops:
        mapped.cx(roots[3], arch.block_of_qpu(1).compute[0])

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 200.0
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    # Three transfers each need a full 100 time units on the same channel
    # throughout their window. The raw two-channel utilization bound passes
    # even with a fourth, shorter transfer on the first edge.
    forged = replace(summary, makespan=175.0 if mixed_hops else 150.0)
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any(
        "link (0, 1) needs at least 200.0 for its indivisible transfers" in problem
        for problem in problems
    )


@pytest.mark.parametrize(
    ("gates", "makespan", "minimum"),
    [
        (("cx", "cx"), 245.0, 245.0),
        (("swap", "swap"), 480.0, 410.0),
        (("cx", "swap"), 345.0, 310.0),
    ],
)
def test_audit_requires_work_after_the_last_transfer_on_a_link(
    gates: tuple[str, str], makespan: float, minimum: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=2, comm_qubits_per_qpu=2, async_classical=False)
    model = LatencyModel(
        twoq=20.0,
        swap=20.0,
        epr_gen=100.0,
        classical_rtt=10.0,
        remote_gate_overhead=5.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    left, right = (block.compute for block in arch.all_blocks())
    for gate, first, second in zip(gates, left, right, strict=True):
        getattr(mapped, gate)(first, second)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    # All transfer windows fit by this time, but the operation using the last
    # window must still do at least some gate or classical work before release.
    claim = replace(summary, makespan=summary.entanglement_time)
    assert audit_entanglement_schedule(claim, mapped, arch, model) == (
        f"makespan is {claim.makespan}, but link (0, 1) needs at least {minimum} "
        "including the work after its last transfer",
    )


def test_audit_allows_legacy_rounding_after_the_last_transfer() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=10, comm_qubits_per_qpu=10)
    model = LatencyModel(
        twoq=0.05, epr_gen=0.1, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, targets = (block.compute for block in arch.all_blocks())
    link_end = last_finish = source_busy = host_busy = 0.0
    for root, target in zip(roots, targets, strict=True):
        mapped.cx(root, target)
        start = link_end
        link_end += model.epr_gen
        last_finish = link_end + model.twoq
        source_busy += link_end - start
        host_busy += last_finish - start

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert last_finish < summary.makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    legacy = replace(
        summary,
        makespan=last_finish,
        entanglement_time=link_end,
        port_busy_time=(source_busy, host_busy),
        link_busy_time=(((0, 1), link_end),),
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize("prepare_both", [False, True])
@pytest.mark.parametrize(
    ("gates", "makespan", "minimum"),
    [
        (("cx", "cx"), 245.0, 245.0),
        (("swap", "swap"), 480.0, 410.0),
        (("cx", "swap"), 345.0, 310.0),
    ],
)
def test_audit_requires_work_before_the_first_transfer_on_a_link(
    prepare_both: bool, gates: tuple[str, str], makespan: float, minimum: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=2, comm_qubits_per_qpu=2, async_classical=False)
    model = LatencyModel(
        oneq=40.0,
        twoq=20.0,
        swap=20.0,
        epr_gen=100.0,
        classical_rtt=10.0,
        remote_gate_overhead=5.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    left, right = (block.compute for block in arch.all_blocks())
    for index, (gate, first, second) in enumerate(zip(gates, left, right, strict=True)):
        if prepare_both or index == 1:
            # CX starts from its control and SWAP teleports its second operand.
            mapped.x(first if gate == "cx" else second)
        getattr(mapped, gate)(first, second)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    before = model.oneq if prepare_both else 0.0
    assert summary.makespan == makespan + before
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    claim = replace(summary, makespan=minimum)
    problems = audit_entanglement_schedule(claim, mapped, arch, model)
    if prepare_both:
        assert problems == (
            f"makespan is {minimum}, but link (0, 1) needs at least {minimum + before} "
            "including the work needed before its first transfer",
        )
    else:
        assert problems == ()


def test_audit_allows_legacy_rounding_before_the_first_transfer() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=0.1, twoq=0.025, epr_gen=0.025, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, targets = (block.compute for block in arch.all_blocks())
    link_end = last_finish = source_busy = host_busy = 0.0
    for root, target in zip(roots, targets, strict=True):
        ready = 0.0
        for _ in range(10):
            mapped.x(root)
            ready += model.oneq
        mapped.cx(root, target)
        start = max(ready, link_end)
        link_end = start + model.epr_gen
        last_finish = link_end + model.twoq
        source_busy += link_end - start
        host_busy += last_finish - start

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert last_finish < summary.makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    legacy = replace(
        summary, makespan=last_finish, port_busy_time=(source_busy, host_busy)
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize("channels", [1, 2, 3])
def test_audit_requires_link_time_for_late_transfers(channels: int) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    shared_link_gates = channels + 2
    width = shared_link_gates + channels
    arch = _arch(
        n_qpus=3,
        compute_qubits_per_qpu=width,
        comm_qubits_per_qpu=width,
        link_capacity=channels,
    )
    model = LatencyModel(
        oneq=400.0, twoq=5.0, epr_gen=100.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, targets, other_targets = (block.compute for block in arch.all_blocks())
    # Exercise enough source ports on another link that the contested link is
    # the only resource limiting the late transfers.
    for root, target in zip(
        roots[shared_link_gates:], other_targets[:channels], strict=True
    ):
        mapped.cx(root, target)
    for index, (root, target) in enumerate(
        zip(roots[:shared_link_gates], targets[:shared_link_gates], strict=True)
    ):
        if index:
            mapped.x(root)
        mapped.cx(root, target)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 605.0
    assert summary.peak_ports_in_use[0] == channels + 1
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    # The first transfer can finish early. The rest each need a 100-unit
    # window from t=400, so at least one channel serves two before the last gate.
    claim = replace(summary, makespan=505.0)
    assert audit_entanglement_schedule(claim, mapped, arch, model) == (
        "makespan is 505.0, but link (0, 1) needs until at least 605.0 "
        "for transfers starting no earlier than 400.0",
    )


def test_audit_checks_total_link_work_for_late_transfers_of_different_lengths() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=11,
        inter_topology="ring",
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=4,
        link_capacity=2,
    )
    model = LatencyModel(
        oneq=400.0,
        twoq=20.0,
        epr_gen=100.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    targets = arch.block_of_qpu(0).compute
    for index, (qpu, target) in enumerate(zip((1, 5, 5, 1), targets, strict=True)):
        root = arch.block_of_qpu(qpu).compute[index]
        if index:
            mapped.x(root)
        mapped.cx(root, target)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 1020.0
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    # The 1,100 units of late transfer work on (0, 1) need at least 550 units
    # on two channels, even before accounting for indivisible unequal windows.
    claim = replace(summary, makespan=920.0)
    problems = audit_entanglement_schedule(claim, mapped, arch, model)
    assert problems == (
        "makespan is 920.0, but link (0, 1) needs until at least 970.0 "
        "for transfers starting no earlier than 400.0",
    )


def test_audit_allows_legacy_rounding_with_late_transfers() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(comm_qubits_per_qpu=3)
    model = LatencyModel(
        oneq=0.1, twoq=0.025, epr_gen=0.025, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, targets = (block.compute for block in arch.all_blocks())
    link_end = last_finish = source_busy = host_busy = 0.0
    for index, (root, target) in enumerate(zip(roots, targets, strict=True)):
        ready = 0.0
        if index:
            for _ in range(10):
                mapped.x(root)
                ready += model.oneq
        mapped.cx(root, target)
        start = max(ready, link_end)
        link_end = start + model.epr_gen
        last_finish = link_end + model.twoq
        source_busy += link_end - start
        host_busy += last_finish - start

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert last_finish < summary.makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    legacy = replace(
        summary, makespan=last_finish, port_busy_time=(source_busy, host_busy)
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("preparation", "ports"), [("delay", 1), ("delay", 2), ("loop", 3)]
)
@pytest.mark.parametrize(("direction", "minimum"), [("host", 610.0), ("source", 605.0)])
def test_audit_requires_port_time_for_late_holds(
    preparation: str, ports: int, direction: str, minimum: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    width = ports + 2
    arch = _arch(
        n_qpus=width + 1, compute_qubits_per_qpu=width, comm_qubits_per_qpu=ports
    )
    model = LatencyModel(
        oneq=400.0, twoq=5.0, epr_gen=100.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    shared, *peers = (block.compute for block in arch.all_blocks())
    for index, (local, (peer, *_)) in enumerate(zip(shared, peers, strict=True)):
        root, target = (peer, local) if direction == "host" else (local, peer)
        if index:
            if preparation == "delay":
                mapped.delay(2, root)
            else:
                with mapped.for_loop(range(1)):
                    mapped.barrier(root)
                    mapped.x(root)
        mapped.cx(root, target)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == minimum
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    # All links are distinct. The late transfers have to wait for one of the
    # common host or source ports even though their links are already free.
    claim = replace(summary, makespan=505.0)
    assert audit_entanglement_schedule(claim, mapped, arch, model) == (
        f"makespan is 505.0, but QPU 0 needs until at least {minimum} "
        "for port holds starting no earlier than 400.0",
    )


def test_audit_allows_legacy_rounding_with_late_port_holds() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4)
    model = LatencyModel(
        oneq=0.1, twoq=0.025, epr_gen=0.025, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, *targets = (block.compute for block in arch.all_blocks())
    port_end = last_finish = source_busy = 0.0
    host_busy = []
    for index, (root, (target, *_)) in enumerate(zip(roots, targets, strict=True)):
        ready = 0.0
        if index:
            for _ in range(10):
                mapped.x(root)
                ready += model.oneq
        mapped.cx(root, target)
        start = max(ready, port_end)
        port_end = start + model.epr_gen
        last_finish = port_end + model.twoq
        source_busy += port_end - start
        host_busy.append(last_finish - start)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert last_finish < summary.makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    legacy = replace(
        summary, makespan=last_finish, port_busy_time=(source_busy, *host_busy)
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("shared_link", "ports", "prepare_first", "makespan", "minimum"),
    [
        (True, 2, True, 765.0, 630.0),
        (False, 1, True, 775.0, 640.0),
        (False, 2, True, 530.0, 530.0),
        (True, 2, False, 530.0, 530.0),
    ],
)
def test_audit_accounts_for_late_teleport_returns(
    shared_link: bool, ports: int, prepare_first: bool, makespan: float, minimum: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=2 if shared_link else 3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=ports,
        async_classical=False,
    )
    model = LatencyModel(
        oneq=400.0,
        swap=20.0,
        epr_gen=100.0,
        classical_rtt=10.0,
        remote_gate_overhead=5.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, *peers = (block.compute for block in arch.all_blocks())
    hosts = peers[0] if shared_link else tuple(peer[0] for peer in peers)
    for index, host in enumerate(hosts):
        if prepare_first or index:
            mapped.delay(2, host)
    for root, host in zip(roots, hosts, strict=True):
        mapped.swap(host, root)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    # The sources can send immediately, but returns must wait for their own
    # host operand and SWAP. Independent links only help when there is a port.
    claim = replace(summary, makespan=530.0)
    problems = audit_entanglement_schedule(claim, mapped, arch, model)
    if minimum == 530.0:
        assert problems == ()
    else:
        resource = "link (0, 1)" if shared_link else "QPU 0"
        windows = "transfers" if shared_link else "port holds"
        assert problems == (
            f"makespan is 530.0, but {resource} needs until at least {minimum} "
            f"for {windows} starting no earlier than 420.0",
        )


def test_audit_allows_legacy_rounding_when_teleport_returns_contend() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=0.1, swap=0.025, epr_gen=0.025, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, hosts = (block.compute for block in arch.all_blocks())
    ready = 0.0
    for _ in range(10):
        for host in hosts:
            mapped.x(host)
        ready += model.oneq
    for root, host in zip(roots, hosts, strict=True):
        mapped.swap(host, root)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    # Both sends can occur before the prepared host gates, then the two
    # returns can occupy the link in turn. Replay it on the old float clock.
    receive_start = ready + model.swap
    first_return = receive_start + model.epr_gen
    second_return = first_return + model.epr_gen
    source_busy = (
        2 * model.epr_gen
        + (first_return - receive_start)
        + (second_return - first_return)
    )
    host_busy = first_return + (second_return - model.epr_gen)
    assert second_return < 1.075
    legacy = replace(
        summary,
        makespan=second_return,
        peak_ports_in_use=(1, 2),
        port_busy_time=(source_busy, host_busy),
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("protocol", "single_channel", "two_channels", "claimed", "tail"),
    [
        ("cat", 170, 140, 155, 110),
        ("teleport", 220, 190, 200, 100),
        ("mixed", 190, 160, 180, 100),
    ],
)
@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
@pytest.mark.parametrize("channels", [1, 2])
def test_audit_bounds_shared_link_transfers_with_root_deadlines(
    protocol: str,
    single_channel: int,
    two_channels: int,
    claimed: int,
    tail: int,
    unit: float,
    channels: int,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=8, inter_topology="ring", async_classical=False, link_capacity=channels
    )
    model = LatencyModel(
        oneq=100 * unit,
        twoq=10 * unit,
        swap=0.0,
        epr_gen=10 * unit,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    for qpu in range(3):
        root = arch.block_of_qpu(qpu).compute[0]
        host = arch.block_of_qpu(qpu + 3).compute[0]
        if protocol == "teleport" or (protocol == "mixed" and qpu == 1):
            mapped.swap(host, root)
        else:
            mapped.cx(root, host)
        if qpu < 2:
            mapped.x(root)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert (
        summary.makespan == (single_channel if channels == 1 else two_channels) * unit
    )
    assert dict(summary.link_busy_time)[2, 3] == 30 * summary.epr_pairs * unit
    assert max(summary.peak_ports_in_use) == 1
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if channels == 1:
        # Each send or return takes 30 on the shared link, although endpoint
        # ports are independent. The first two roots both need work after release.
        forged = replace(summary, makespan=claimed * unit)
        problems = audit_entanglement_schedule(forged, mapped, arch, model)
        assert (
            f"makespan is {claimed * unit}, but link (2, 3) needs at least "
            f"{single_channel * unit} for transfers followed by {tail * unit} or more of work"
        ) in problems


@pytest.mark.parametrize(
    ("protocol", "produced", "minimum"),
    [("cat", 200, 200), ("teleport", 280, 280), ("mixed", 230, 220)],
)
@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
@pytest.mark.parametrize("connected", [False, True])
def test_transfer_deadlines_follow_work_through_scoped_barriers(
    protocol: str, produced: int, minimum: int, unit: float, connected: bool
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=8, inter_topology="ring", async_classical=False, link_capacity=1
    )
    model = LatencyModel(
        oneq=100 * unit,
        twoq=10 * unit,
        swap=0.0,
        epr_gen=10 * unit,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots = [arch.block_of_qpu(qpu).compute[0] for qpu in range(3)]
    for qpu, root in enumerate(roots):
        host = arch.block_of_qpu(qpu + 3).compute[0]
        if protocol == "teleport" or (protocol == "mixed" and qpu == 1):
            mapped.swap(host, root)
        else:
            mapped.cx(root, host)
    middle, finish, other = arch.block_of_qpu(6).compute
    mapped.barrier(*roots, middle)
    mapped.x(middle)
    mapped.barrier(middle if connected else other, finish)
    mapped.x(finish)

    # No remote host is in either barrier. The two local gates serialize
    # only if the middle wire carries the dependency into the second one.
    extra = 100 if connected else 0
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == (produced + extra) * unit
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    assert (
        audit_entanglement_schedule(
            replace(summary, makespan=(minimum + extra) * unit), mapped, arch, model
        )
        == ()
    )

    claim = (minimum + extra - 10) * unit
    forged = replace(summary, makespan=claim)
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert (
        f"makespan is {claim}, but link (2, 3) needs at least "
        f"{(minimum + extra) * unit} including the work after its last transfer"
    ) in problems


@pytest.mark.parametrize(
    ("protocol", "with_tail", "without_tail"),
    [("cat", 170, 100), ("teleport", 220, 180), ("mixed", 190, 130)],
)
@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
@pytest.mark.parametrize("local_path", ["cx", "zero_swap", "disconnected"])
def test_transfer_deadlines_follow_work_through_local_gates(
    protocol: str,
    with_tail: int,
    without_tail: int,
    unit: float,
    local_path: str,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=8, inter_topology="ring", async_classical=False)
    model = LatencyModel(
        oneq=100 * unit,
        twoq=10 * unit,
        swap=0.0,
        epr_gen=10 * unit,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    for qpu in range(3):
        root, target, other = arch.block_of_qpu(qpu).compute
        host = arch.block_of_qpu(qpu + 3).compute[0]
        if protocol == "teleport" or (protocol == "mixed" and qpu == 1):
            mapped.swap(host, root)
        else:
            mapped.cx(root, host)
        if qpu < 2:
            if local_path == "zero_swap":
                mapped.swap(root, target)
            else:
                mapped.cx(root, target)
            mapped.x(other if local_path == "disconnected" else target)

    # Any two of these roots can use disjoint endpoint ports, but the ring's
    # common link must serialize their transfers before dependent work starts.
    minimum = with_tail + (10 if local_path == "cx" else 0)
    expected = without_tail if local_path == "disconnected" else minimum
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == expected * unit
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if local_path != "disconnected":
        forged = replace(summary, makespan=(minimum - 10) * unit)
        assert any(
            f"link (2, 3) needs at least {minimum * unit}" in problem
            for problem in audit_entanglement_schedule(forged, mapped, arch, model)
        )


@pytest.mark.parametrize(
    ("protocol", "with_feedforward", "without_feedforward"),
    [("cat", 270, 170), ("teleport", 320, 220), ("mixed", 290, 190)],
)
@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
@pytest.mark.parametrize("condition", ["measurement", "store", "independent"])
def test_transfer_deadlines_follow_classical_feedforward(
    protocol: str,
    with_feedforward: int,
    without_feedforward: int,
    unit: float,
    condition: str,
) -> None:
    from dataclasses import replace

    from qiskit.circuit.classical import expr

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=8, inter_topology="ring", async_classical=False)
    model = LatencyModel(
        oneq=100 * unit,
        twoq=10 * unit,
        swap=0.0,
        epr_gen=10 * unit,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys, 4)
    conditioned = arch.block_of_qpu(6).compute
    for qpu in range(3):
        root = arch.block_of_qpu(qpu).compute[0]
        host = arch.block_of_qpu(qpu + 3).compute[0]
        if protocol == "teleport" or (protocol == "mixed" and qpu == 1):
            mapped.swap(host, root)
        else:
            mapped.cx(root, host)
        if qpu < 2:
            measured, copied = mapped.clbits[qpu], mapped.clbits[qpu + 2]
            mapped.measure(root, measured)
            if condition == "store":
                mapped.store(copied, expr.lift(measured))
            test_bit = measured if condition == "measurement" else copied
            with mapped.if_test((test_bit, 1)):
                mapped.x(conditioned[qpu])

    # Transfers share one ring link. A root's measurement and its dependent
    # condition must both complete after release, even on different QPUs.
    expected = without_feedforward if condition == "independent" else with_feedforward
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == expected * unit
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if condition != "independent":
        forged = replace(summary, makespan=(with_feedforward - 10) * unit)
        assert any(
            f"link (2, 3) needs at least {with_feedforward * unit}" in problem
            for problem in audit_entanglement_schedule(forged, mapped, arch, model)
        )


@pytest.mark.parametrize(
    ("ports", "short_followup"), [(1, False), (2, False), (3, False), (1, True)]
)
def test_audit_requires_time_after_outward_source_holds(
    ports: int, short_followup: bool
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    width = ports + 1 + short_followup
    arch = _arch(
        n_qpus=width + 1,
        compute_qubits_per_qpu=width,
        comm_qubits_per_qpu=ports,
        async_classical=False,
    )
    model = LatencyModel(
        twoq=5.0,
        swap=400.0,
        epr_gen=50.0,
        classical_rtt=0.0,
        remote_gate_overhead=150.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, *hosts = (block.compute for block in arch.all_blocks())
    for root, host in zip(roots[: ports + 1], hosts[: ports + 1], strict=True):
        mapped.swap(host[0], root)
    if short_followup:
        mapped.cx(roots[-1], hosts[-1][0])

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    claim = replace(summary, makespan=700.0)
    # The sends share the source ports despite using separate links. The
    # last outbound teleport needs a SWAP and return after its setup hold.
    assert audit_entanglement_schedule(claim, mapped, arch, model) == (
        "makespan is 700.0, but QPU 0 needs at least 850.0 for port holds "
        "followed by 450.0 or more of work",
    )

    # Send each batch before doing its returns. An optional short gate uses
    # the port between the last send and the first return.
    feasible = replace(
        summary,
        makespan=850.0,
        peak_ports_in_use=(ports, *summary.peak_ports_in_use[1:]),
    )
    assert audit_entanglement_schedule(feasible, mapped, arch, model) == ()


def test_audit_allows_the_short_followup_after_the_last_source_hold() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, compute_qubits_per_qpu=2)
    model = LatencyModel(
        twoq=5.0,
        swap=400.0,
        epr_gen=50.0,
        classical_rtt=0.0,
        remote_gate_overhead=150.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    (first, second), (swap_host, _), (cx_host, _) = (
        block.compute for block in arch.all_blocks()
    )
    mapped.swap(swap_host, first)
    mapped.cx(second, cx_host)
    summary = estimate_entanglement_schedule(mapped, arch, model)

    # Send the teleported operand first. The cat setup and gate can finish
    # while the SWAP runs, leaving the port free for its return.
    feasible = replace(summary, makespan=650.0)
    assert audit_entanglement_schedule(feasible, mapped, arch, model) == ()


def test_audit_allows_legacy_rounding_before_a_teleport_source_deadline() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, compute_qubits_per_qpu=2)
    model = LatencyModel(
        swap=0.3, epr_gen=0.1, classical_rtt=0.0, remote_gate_overhead=0.1
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, *hosts = (block.compute for block in arch.all_blocks())
    for root, host in zip(roots, hosts, strict=True):
        mapped.swap(host[0], root)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    # Both outbound holds finish before the first return. Earlier clocks
    # rounded these event times as they added each operation.
    setup = model.epr_gen + model.remote_gate_overhead
    returns = (setup + model.swap, 2 * setup + model.swap)
    ends = tuple(start + model.epr_gen for start in returns)
    assert ends[-1] < 0.8
    source_busy = 2 * setup + sum(
        end - start for start, end in zip(returns, ends, strict=True)
    )
    legacy = replace(
        summary,
        makespan=ends[-1],
        port_busy_time=(source_busy, ends[0], ends[1] - setup),
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("case", "makespan", "claim"),
    [
        ("host", 100.0, 95.0),
        ("mixed", 100.0, 95.0),
        ("overhead", 105.0, 100.0),
        ("split-preparation", 100.0, 95.0),
        ("preceding-transfer", 120.0, 115.0),
        ("multihop", 200.0, 195.0),
        ("fractional", 1.0, 0.95),
        ("one-root", 90.0, None),
        ("prepare-hosts", 80.0, None),
        ("prepare-before-cut", 100.0, None),
    ],
)
def test_audit_counts_root_preparation_before_link_work_in_scoped_intervals(
    case: str, makespan: float, claim: float | None
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    multihop = case == "multihop"
    arch = _arch(
        n_qpus=9 if multihop else 5,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=2,
        link_capacity=1,
        inter_topology="ring" if multihop else "switch",
    )
    compute = [block.compute for block in arch.all_blocks()]
    if multihop:
        roots = [compute[qpu][0] for qpu in (0, 3, 6)]
        hosts = [compute[qpu][0] for qpu in (4, 7, 1)]
        worker = compute[8][0]
    else:
        roots, hosts, (worker, spare), earlier_roots, earlier_hosts = compute
    epr = 0.1 if case == "fractional" else 10.0
    model = LatencyModel(
        oneq=epr,
        twoq=0.0,
        epr_gen=epr,
        classical_rtt=0.0,
        remote_gate_overhead=epr / 2 if case == "overhead" else 0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)

    def prepare(wires: list[int], operations: int) -> None:
        for wire in wires:
            for _ in range(operations):
                mapped.h(wire)

    if case == "preceding-transfer":
        for root, target in zip(earlier_roots, earlier_hosts, strict=True):
            mapped.cx(root, target)
        mapped.barrier(*earlier_roots, *roots)

    if case == "split-preparation":
        prepare(roots, 2)
        mapped.barrier(*roots, spare)
        prepare(roots, 2)
    elif case == "prepare-hosts":
        prepare(hosts, 4)
    else:
        prepare(roots[:1] if case == "one-root" else roots, 4)
    if case == "prepare-before-cut":
        mapped.barrier(*roots, spare)

    pairs = list(zip(roots, hosts, strict=True))
    for root, host in reversed(pairs) if case == "one-root" else pairs:
        mapped.cx(root, host)
    if case == "mixed":
        mapped.barrier(roots[0], hosts[1], worker)
    else:
        mapped.barrier(*hosts, worker)
    prepare([worker], 4)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if case == "preceding-transfer":
        assert summary.link_busy_time == (((0, 1), 20.0), ((3, 4), 20.0))
    if multihop:
        # The three four-hop routes conflict on different links. No single
        # link can establish their full 120 ticks of serialized transfers.
        assert max(dict(summary.link_busy_time).values()) == 80.0
        assert summary.entanglement_time == 480.0
    if claim is not None:
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but local work and link transfers ordered "
            f"by barriers need at least {makespan}",
        )
    if case == "fractional":
        accumulated = 0.0
        for _ in range(10):
            accumulated += epr
        legacy = replace(summary, makespan=accumulated)
        assert legacy.makespan == 0.9999999999999999 < summary.makespan
        assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize("barrier", ["full", "empty", "scoped"])
@pytest.mark.parametrize(
    ("gate", "phase_time", "claim", "link_floor"),
    [("cx", 25.0, 30.0, 40.0), ("swap", 50.0, 50.0, 80.0)],
)
def test_audit_adds_channel_work_between_global_barriers(
    barrier: str, gate: str, phase_time: float, claim: float, link_floor: float
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    model = LatencyModel(
        twoq=5.0, swap=5.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    apply_gate = getattr(mapped, gate)
    first_source, first_host, second_source, second_host = (
        block.compute for block in arch.all_blocks()
    )
    for root, target in zip(first_source, first_host, strict=True):
        apply_gate(root, target)
    if barrier == "empty":
        mapped.append(Barrier(0), [])
    elif barrier == "full":
        mapped.barrier()
    else:
        mapped.barrier(*first_source, *first_host)
    for root, target in zip(second_source, second_host, strict=True):
        apply_gate(root, target)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == phase_time * (1 if barrier == "scoped" else 2)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if barrier != "scoped":
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but link transfers in phases separated by "
            f"global barriers need at least {link_floor}",
        )


@pytest.mark.parametrize(
    ("gate", "scope", "makespan", "claim", "floor"),
    [
        ("cx", "roots", 42.0, 35.0, 40.0),
        ("swap", "roots", 84.0, 75.0, 80.0),
        ("cx", "partial", 32.0, None, None),
        ("cx", "hosts", 22.0, None, None),
        ("cx", "none", 21.0, None, None),
    ],
)
def test_audit_adds_channel_work_across_scoped_transfer_roots(
    gate: str, scope: str, makespan: float, claim: float | None, floor: float | None
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    model = LatencyModel(
        twoq=1.0, swap=1.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    first_roots, first_hosts, second_roots, second_hosts = (
        block.compute for block in arch.all_blocks()
    )
    mapped = QuantumCircuit(arch.n_phys)

    def transfer(roots: list[int], hosts: list[int]) -> None:
        for root, host in zip(roots, hosts, strict=True):
            if gate == "swap":
                mapped.swap(host, root)
            else:
                mapped.cx(root, host)

    transfer(first_roots, first_hosts)
    if scope == "roots":
        mapped.barrier(*first_roots, *second_roots)
    elif scope == "partial":
        mapped.barrier(first_roots[0], *second_roots)
    elif scope == "hosts":
        mapped.barrier(*first_hosts, *second_hosts)
    transfer(second_roots, second_hosts)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if claim is not None:
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but link transfers in phases separated by "
            f"barriers over their roots need at least {floor}",
        )


@pytest.mark.parametrize(
    ("scope", "makespan", "claim", "floor"),
    [
        ("chain", 63.0, 55.0, 60.0),
        ("bridge", 42.0, 35.0, 40.0),
        ("partial", 53.0, None, None),
        ("hosts", 23.0, None, None),
        ("none", 21.0, None, None),
        ("fractional", 0.6000000000000001, 0.55, 0.6000000000000001),
    ],
)
def test_audit_follows_link_work_across_different_barrier_scopes(
    scope: str, makespan: float, claim: float | None, floor: float | None
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=6, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    fractional = scope == "fractional"
    model = LatencyModel(
        twoq=0.0 if fractional else 1.0,
        epr_gen=0.1 if fractional else 10.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    first_roots, first_hosts, middle_roots, middle_hosts, last_roots, last_hosts = (
        block.compute for block in arch.all_blocks()
    )
    mapped = QuantumCircuit(arch.n_phys)

    def transfer(roots: list[int], hosts: list[int]) -> None:
        for root, host in zip(roots, hosts, strict=True):
            mapped.cx(root, host)

    transfer(first_roots, first_hosts)
    if scope == "bridge":
        # No transfer uses this wire, but the first barrier still needs
        # to finish before the second synchronizes it.
        mapped.barrier(*first_roots, middle_roots[0])
        mapped.barrier(middle_roots[0], *last_roots)
    else:
        if scope == "hosts":
            mapped.barrier(*first_hosts, *middle_hosts)
        elif scope != "none":
            mapped.barrier(*first_roots, *middle_roots)
        transfer(middle_roots, middle_hosts)
        if scope == "hosts":
            mapped.barrier(*middle_hosts, *last_hosts)
        elif scope == "partial":
            mapped.barrier(middle_roots[0], *last_roots)
        elif scope != "none":
            mapped.barrier(*middle_roots, *last_roots)
    transfer(last_roots, last_hosts)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if claim is not None:
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but link transfers in phases separated by "
            f"barriers over their roots need at least {floor}",
        )
    if fractional:
        accumulated = 0.0
        for _ in range(6):
            accumulated += 0.1
        legacy = replace(summary, makespan=accumulated)
        assert legacy.makespan == 0.6 < summary.makespan
        assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("barriers", "distribution", "makespan", "claim"),
    [
        (("roots", "full"), 10.0, 63.0, 55.0),
        (("full", "roots"), 10.0, 63.0, 55.0),
        (("roots", "used"), 10.0, 63.0, 55.0),
        (("roots", "empty"), 10.0, 63.0, 55.0),
        (("partial", "full"), 10.0, 53.0, None),
        (("hosts", "full"), 10.0, 43.0, None),
        (("none", "full"), 10.0, 42.0, None),
        (("roots", "full"), 0.1, 0.6000000000000001, 0.55),
    ],
)
def test_audit_composes_scoped_and_global_link_phases(
    barriers: tuple[str, str],
    distribution: float,
    makespan: float,
    claim: float | None,
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=6, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2, link_capacity=1
    )
    model = LatencyModel(
        twoq=0.0 if distribution < 1.0 else 1.0,
        epr_gen=distribution,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    compute = [block.compute for block in arch.all_blocks()]
    mapped = QuantumCircuit(arch.n_phys)
    for stage in range(3):
        roots, hosts = compute[2 * stage : 2 * stage + 2]
        for root, host in zip(roots, hosts, strict=True):
            mapped.cx(root, host)
        if stage == len(barriers):
            break
        scope = barriers[stage]
        next_roots, next_hosts = compute[2 * stage + 2 : 2 * stage + 4]
        if scope == "roots":
            mapped.barrier(*roots, *next_roots)
        elif scope == "partial":
            mapped.barrier(roots[0], *next_roots)
        elif scope == "hosts":
            mapped.barrier(*hosts, *next_hosts)
        elif scope == "used":
            mapped.barrier(*(wire for wires in compute for wire in wires))
        elif scope == "full":
            mapped.barrier()
        elif scope == "empty":
            mapped.append(Barrier(0), [])

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if claim is not None:
        # Two single-channel transfers on each distinct link must fit in its
        # own stage. Both kinds of barrier separate these stages.
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but link transfers in phases separated by "
            f"barriers over their roots need at least {6 * distribution}",
        )
    if distribution == 0.1:
        accumulated = 0.0
        for _ in range(6):
            accumulated += distribution
        legacy = replace(summary, makespan=accumulated)
        assert legacy.makespan == 0.6 < summary.makespan
        assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("case", "duration", "makespan", "claim"),
    [
        ("scoped", 10.0, 80.0, 70.0),
        ("full-first", 10.0, 80.0, 70.0),
        ("full-last", 10.0, 80.0, 70.0),
        ("empty-last", 10.0, 80.0, 70.0),
        ("local-bridge", 10.0, 80.0, 70.0),
        ("delay", 10.0, 80.0, 70.0),
        ("scoped", 0.1, 0.8, 0.7),
        ("partial", 10.0, 70.0, None),
        ("host-only", 10.0, 60.0, None),
        ("disconnected", 10.0, 40.0, None),
        ("parallel", 10.0, 60.0, None),
    ],
)
def test_audit_composes_local_work_and_link_intervals_ordered_by_scoped_barriers(
    case: str,
    duration: float,
    makespan: float,
    claim: float | None,
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=5, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2, link_capacity=1
    )
    model = LatencyModel(
        oneq=duration,
        twoq=0.0,
        epr_gen=duration,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    first_roots, first_hosts, last_roots, last_hosts, (local, spare) = (
        block.compute for block in arch.all_blocks()
    )
    mapped = QuantumCircuit(arch.n_phys)

    def local_work(wire: int, count: int) -> None:
        for _ in range(count):
            if case == "delay":
                mapped.delay(10, wire)
            else:
                mapped.h(wire)

    for root, host in zip(first_roots, first_hosts, strict=True):
        mapped.cx(root, host)
    if case == "parallel":
        local_work(local, 4)
    if case == "full-first":
        mapped.barrier()
    elif case == "partial":
        mapped.barrier(first_roots[0], local)
    else:
        mapped.barrier(*first_roots, local)

    if case in ("local-bridge", "disconnected"):
        local_work(local, 2)
        if case == "local-bridge":
            mapped.barrier(local, spare)
        local_work(spare, 2)
        mapped.barrier(spare, *last_roots)
    else:
        if case != "parallel":
            local_work(local, 4)
        if case == "full-last":
            mapped.barrier()
        elif case == "empty-last":
            mapped.append(Barrier(0), [])
        elif case == "host-only":
            mapped.barrier(local, *last_hosts)
        else:
            mapped.barrier(local, *last_roots)
    for root, host in zip(last_roots, last_hosts, strict=True):
        mapped.cx(root, host)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if claim is not None:
        # Two setups on each single-channel link and four local instructions
        # all occupy successive intervals of the same barrier chain.
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but local work and link transfers ordered "
            f"by barriers need at least {8 * duration}",
        )
    if duration == 0.1:
        accumulated = 0.0
        for _ in range(8):
            accumulated += duration
        legacy = replace(summary, makespan=accumulated)
        assert legacy.makespan == 0.7999999999999999 < summary.makespan
        assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("join", "cut", "duration", "makespan", "claim"),
    [
        ("cx", "scoped", 10.0, 80.0, 70.0),
        ("swap", "scoped", 10.0, 83.0, 75.0),
        ("cx", "full-first", 10.0, 80.0, 70.0),
        ("cx", "full-last", 10.0, 80.0, 70.0),
        ("cx", "empty-first", 10.0, 80.0, 70.0),
        ("cx", "scoped", 0.1, 0.8, 0.7),
        ("measure", "scoped", 10.0, 90.0, 80.0),
        ("store", "scoped", 10.0, 90.0, 80.0),
        ("cx", "partial", 10.0, 70.0, None),
        ("early", "scoped", 10.0, 60.0, None),
        ("late", "scoped", 10.0, 60.0, None),
        ("missing", "scoped", 10.0, 40.0, None),
        ("unrelated", "scoped", 10.0, 50.0, None),
    ],
)
def test_audit_follows_local_dependencies_between_scoped_link_intervals(
    join: str,
    cut: str,
    duration: float,
    makespan: float,
    claim: float | None,
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=5, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2, link_capacity=1
    )
    model = LatencyModel(
        oneq=duration,
        twoq=0.0,
        swap=3.0,
        epr_gen=duration,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    first_roots, first_hosts, last_roots, last_hosts, (left, right) = (
        block.compute for block in arch.all_blocks()
    )
    mapped = QuantumCircuit(arch.n_phys, 2)
    for root, host in zip(first_roots, first_hosts, strict=True):
        mapped.cx(root, host)
    if cut == "full-first":
        mapped.barrier()
    elif cut == "empty-first":
        mapped.append(Barrier(0), [])
    elif cut == "partial":
        mapped.barrier(first_roots[0], left)
    else:
        mapped.barrier(*first_roots, left)

    if join == "early":
        mapped.cx(left, right)
    for _ in range(2):
        mapped.h(left)
    if join == "cx":
        mapped.cx(left, right)
    elif join == "swap":
        mapped.swap(left, right)
    elif join in ("measure", "store", "unrelated"):
        mapped.measure(left, 0)
        if join == "store":
            mapped.store(mapped.clbits[1], mapped.clbits[0])
    for _ in range(2):
        if join in ("measure", "store", "unrelated"):
            bit = 0 if join == "measure" else 1
            with mapped.if_test((mapped.clbits[bit], True)):
                mapped.h(right)
        else:
            mapped.h(right)
    if join == "late":
        mapped.cx(left, right)

    if cut == "full-last":
        mapped.barrier()
    else:
        mapped.barrier(right, *last_roots)
    for root, host in zip(last_roots, last_hosts, strict=True):
        mapped.cx(root, host)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if claim is not None:
        # Each link has two transfers. The join serializes the four local
        # gates between them and adds its own duration for SWAP or measurement.
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but local work and link transfers ordered "
            f"by barriers need at least {makespan}",
        )
    if duration == 0.1:
        accumulated = 0.0
        for _ in range(8):
            accumulated += duration
        legacy = replace(summary, makespan=accumulated)
        assert legacy.makespan == 0.7999999999999999 < summary.makespan
        assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("scope", "distribution", "makespan", "claim"),
    [
        ("host-after", 10.0, 60.0, 55.0),
        ("host-bridge", 10.0, 60.0, 55.0),
        ("mixed", 10.0, 60.0, 55.0),
        ("successive", 10.0, 60.0, None),
        ("later-host-use", 10.0, 60.0, 55.0),
        ("host-before", 10.0, 40.0, None),
        ("partial", 10.0, 50.0, None),
        ("same-cut", 10.0, 60.0, None),
        ("teleport", 10.0, 50.0, None),
        ("host-after", 0.1, 0.6000000000000001, 0.55),
    ],
)
def test_audit_follows_outward_transfers_to_scoped_host_barriers(
    scope: str, distribution: float, makespan: float, claim: float | None
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3, compute_qubits_per_qpu=3, comm_qubits_per_qpu=2, link_capacity=1
    )
    model = LatencyModel(
        oneq=distribution,
        twoq=0.0,
        swap=0.0,
        epr_gen=distribution,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    (first, second, _), (first_host, second_host, third_host), (local, spare, _) = (
        block.compute for block in arch.all_blocks()
    )
    mapped = QuantumCircuit(arch.n_phys)

    def append_local_work() -> None:
        for _ in range(4):
            mapped.h(local)

    if scope == "host-before":
        append_local_work()
        mapped.barrier(first_host, second_host, local)
    if scope == "teleport":
        mapped.swap(first_host, first)
    else:
        mapped.cx(first, first_host)
        mapped.cx(second, second_host)

    if scope == "host-bridge":
        mapped.barrier(first_host, second_host, spare)
        mapped.barrier(spare, local)
    elif scope == "mixed":
        mapped.barrier(first, second_host, local)
    elif scope == "successive":
        mapped.barrier(first, second, spare)
        mapped.barrier(first_host, second_host, spare, local)
    elif scope == "later-host-use":
        mapped.cx(first, third_host)
        mapped.barrier(second_host, third_host, local)
    elif scope == "partial":
        mapped.barrier(first_host, local)
    elif scope == "same-cut":
        mapped.h(spare)
        mapped.barrier(first, second, first_host, second_host, local)
    elif scope != "host-before":
        mapped.barrier(first_host, second_host, local)
    if scope != "host-before":
        append_local_work()

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if claim is not None:
        # Both outward transfers must finish before the local work. A barrier
        # on a host operand before its gate does let preparation overlap.
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but local work and link transfers ordered "
            f"by barriers need at least {makespan}",
        )
    if distribution == 0.1:
        accumulated = 0.0
        for _ in range(6):
            accumulated += distribution
        legacy = replace(summary, makespan=accumulated)
        assert legacy.makespan == 0.6 < summary.makespan
        assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("case", "makespan", "claim"),
    [
        ("gate", 65.0, 62.0),
        ("overhead", 65.0, 62.0),
        ("classical", 65.0, 62.0),
        ("mixed", 65.0, 62.0),
        ("later-host-use", 65.0, 62.0),
        ("fractional", 0.65, 0.62),
        ("before", 45.0, None),
        ("partial", 55.0, None),
        ("teleport", 55.0, None),
        ("different-tails", 60.0, None),
        ("same-cut", 65.0, None),
    ],
)
def test_audit_leaves_time_between_link_transfers_and_scoped_barriers(
    case: str, makespan: float, claim: float | None
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=2,
        link_capacity=1,
        async_classical=False,
    )
    epr = 0.1 if case == "fractional" else 10.0
    model = LatencyModel(
        oneq=epr,
        twoq=0.0 if case in ("overhead", "classical") else epr / 2,
        swap=0.0 if case == "different-tails" else epr / 2,
        epr_gen=epr,
        classical_rtt=epr / 2 if case == "classical" else 0.0,
        remote_gate_overhead=epr / 2 if case == "overhead" else 0.0,
    )
    (first, second, _), (first_host, second_host, third_host), (local, spare, _) = (
        block.compute for block in arch.all_blocks()
    )
    mapped = QuantumCircuit(arch.n_phys)

    def append_local_work() -> None:
        for _ in range(4):
            mapped.h(local)

    if case == "before":
        append_local_work()
        mapped.barrier(first_host, second_host, local)
    if case == "teleport":
        mapped.swap(first_host, first)
    else:
        mapped.cx(first, first_host)
        if case == "different-tails":
            mapped.swap(second_host, second)
        else:
            mapped.cx(second, second_host)

    if case == "partial":
        mapped.barrier(first_host, local)
    elif case == "mixed":
        mapped.barrier(first, second_host, local)
    elif case == "later-host-use":
        mapped.cx(first, third_host)
        mapped.barrier(second_host, third_host, local)
    elif case == "same-cut":
        mapped.h(spare)
        mapped.barrier(first, second, first_host, second_host, local)
    elif case != "before":
        mapped.barrier(first_host, second_host, local)
    if case != "before":
        append_local_work()

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if claim is not None:
        # The last transfer's remaining setup and gate work precede the
        # barrier, even while earlier transfers' tails can overlap.
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but local work and link transfers ordered "
            f"by barriers need at least {makespan}",
        )
    if case == "fractional":
        previous = 0.0
        for value in (epr, epr, model.twoq, epr, epr, epr, epr):
            previous += value
        legacy = replace(summary, makespan=previous)
        assert legacy.makespan == 0.6499999999999999 < summary.makespan
        assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("epr", "success", "classical", "overhead", "width_rounds_down"),
    [(0.07, 0.9, 0.25, 0.09, True), (0.1, 0.7, 0.1, 0.09, False)],
)
def test_audit_preserves_legacy_rounding_of_scoped_transfer_tails(
    epr: float,
    success: float,
    classical: float,
    overhead: float,
    width_rounds_down: bool,
) -> None:
    from dataclasses import replace
    from fractions import Fraction

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=2,
        link_capacity=1,
        async_classical=False,
    )
    model = LatencyModel(
        oneq=0.1,
        twoq=0.1,
        epr_gen=epr,
        epr_success_prob=success,
        classical_rtt=classical,
        remote_gate_overhead=overhead,
    )
    roots, hosts, (local, _) = (block.compute for block in arch.all_blocks())
    mapped = QuantumCircuit(arch.n_phys)
    for root, host in zip(roots, hosts, strict=True):
        mapped.cx(root, host)
    mapped.barrier(*hosts, local)
    for _ in range(4):
        mapped.h(local)

    width = Fraction(epr) / Fraction(success)
    setup = width + Fraction(classical) + Fraction(overhead)
    legacy_width = float(width)
    legacy_setup = legacy_width + classical + overhead
    assert (Fraction(legacy_width) < width) == width_rounds_down
    assert (Fraction(legacy_setup) < setup) != width_rounds_down
    previous = legacy_width + legacy_setup + model.twoq
    for _ in range(4):
        previous += model.oneq

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == float(width + setup + 5 * Fraction(0.1))
    assert previous < summary.makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    legacy = replace(summary, makespan=previous)
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize("barrier", ["full", "empty", "scoped"])
@pytest.mark.parametrize("local_first", [False, True])
def test_audit_combines_gate_and_channel_bounds_in_different_phases(
    barrier: str, local_first: bool
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=10.0, twoq=5.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, targets, (local, _) = (block.compute for block in arch.all_blocks())

    def append_work(is_local: bool) -> None:
        if is_local:
            for _ in range(4):
                mapped.h(local)
        else:
            for root, target in zip(roots, targets, strict=True):
                mapped.cx(root, target)

    append_work(local_first)
    if barrier == "full":
        mapped.barrier()
    elif barrier == "empty":
        mapped.append(Barrier(0), [])
    else:
        mapped.barrier(*roots, *targets)
    append_work(not local_first)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == (40.0 if barrier == "scoped" else 65.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if barrier != "scoped":
        # The 40-unit gate chain and the link's two 10-unit reservations
        # belong in successive phases. The dependency bound alone is 55.
        forged = replace(summary, makespan=55.0)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            "makespan is 55.0, but gate dependencies and link transfers in "
            "phases separated by global barriers need at least 60.0",
        )


@pytest.mark.parametrize("barrier", ["full", "empty", "scoped"])
@pytest.mark.parametrize("local_first", [False, True])
@pytest.mark.parametrize(
    ("shared_port", "makespan", "phase_floor"),
    [
        ("source", 65.0, 60.0),
        ("host", 70.0, 70.0),
    ],
)
def test_audit_combines_gate_and_port_bounds_in_different_phases(
    barrier: str,
    local_first: bool,
    shared_port: str,
    makespan: float,
    phase_floor: float,
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    model = LatencyModel(
        oneq=10.0, twoq=5.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    shared, (first, _), (second, _), (local, _) = (
        block.compute for block in arch.all_blocks()
    )

    def append_work(is_local: bool) -> None:
        if is_local:
            for _ in range(4):
                mapped.h(local)
        elif shared_port == "source":
            mapped.cx(shared[0], first)
            mapped.cx(shared[1], second)
        else:
            mapped.cx(first, shared[0])
            mapped.cx(second, shared[1])

    append_work(local_first)
    if barrier == "full":
        mapped.barrier()
    elif barrier == "empty":
        mapped.append(Barrier(0), [])
    else:
        mapped.barrier(*shared, first, second)
    append_work(not local_first)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == (40.0 if barrier == "scoped" else makespan)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if barrier != "scoped":
        # The two transfers use distinct links, but their common port has to
        # serve them in series. The independent 40-unit gate chain is in the
        # other phase, so the 55-unit gate dependency bound alone is too weak.
        forged = replace(summary, makespan=55.0)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            "makespan is 55.0, but gate dependencies and resource holds in "
            f"phases separated by global barriers need at least {phase_floor}",
        )


def test_audit_does_not_charge_a_spanning_host_hold_to_one_phase() -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, compute_qubits_per_qpu=3, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=10.0, twoq=5.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    (first, *_), targets, (second, *_), (early, local, _) = (
        block.compute for block in arch.all_blocks()
    )
    mapped.cx(early, targets[2])
    mapped.cx(first, targets[0])
    mapped.cx(second, targets[1])
    mapped.barrier()
    mapped.cx(first, targets[0])
    mapped.cx(second, targets[1])
    for _ in range(4):
        mapped.h(local)

    plan = aggregate_remote_operations(mapped, arch)
    assert [block.gate_indices for block in plan.blocks] == [(0,), (1, 4), (2, 5)]
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    # Both long host holds finish in the second phase. Charging them whole
    # to the first phase would overestimate it by five time units.
    assert summary.makespan == 70.0
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()


@pytest.mark.parametrize("barrier", ["full", "empty", "single", "scoped"])
@pytest.mark.parametrize("epr_gen", [0.0, 10.0])
def test_audit_counts_ports_pinned_through_a_whole_phase(
    barrier: str, epr_gen: float
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, compute_qubits_per_qpu=4, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=0.0,
        twoq=100.0,
        epr_gen=epr_gen,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    targets, (root, *_), (first, *_), (second, *_) = (
        block.compute for block in arch.all_blocks()
    )
    mapped.cx(root, targets[0])
    if barrier == "empty":
        mapped.append(Barrier(0), [])
    else:
        mapped.barrier()
    mapped.cx(first, targets[1])
    mapped.x(first)
    mapped.cx(second, targets[2])
    mapped.x(second)
    if barrier == "empty":
        mapped.append(Barrier(0), [])
    elif barrier == "full":
        mapped.barrier()
    elif barrier == "scoped":
        mapped.barrier(root)
    mapped.cx(root, targets[3])

    plan = aggregate_remote_operations(mapped, arch)
    assert [len(block.gate_indices) for block in plan.blocks] == [2, 1, 1]
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    whole_phase = barrier in ("full", "empty")
    assert summary.makespan == (400.0 if whole_phase else 300.0) + 3 * epr_gen
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()
    if whole_phase:
        # The copy occupies one of the host's two ports throughout the middle
        # phase. The two complete holds in that phase need the other port in turn.
        claim = 300.0 + 5 * epr_gen
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model, plan=plan) == (
            f"makespan is {claim}, but gate dependencies and resource holds in "
            f"phases separated by global barriers need at least {summary.makespan}",
        )


@pytest.mark.parametrize(
    ("link_channels", "comm_ports", "host_busy"),
    [(1, 3, 53.0), (2, 2, 53.0), (2, 3, 43.0)],
)
def test_audit_counts_resource_serialization_in_pinned_host_phases(
    link_channels: int, comm_ports: int, host_busy: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, comm_qubits_per_qpu=comm_ports, link_capacity=link_channels)
    model = LatencyModel(
        twoq=1.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    host, first_root, second_root = arch.block_of_qpu(0).compute
    root = arch.block_of_qpu(1).compute[0]
    first_target, second_target, _ = arch.block_of_qpu(2).compute
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(root, host)
    mapped.barrier()
    mapped.cx(first_root, first_target)
    mapped.cx(second_root, second_target)
    mapped.barrier()
    mapped.cx(root, host)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == host_busy - 20.0
    assert summary.port_busy_time[0] == host_busy
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    if host_busy > 43.0:
        forged = replace(summary, port_busy_time=(50.0, *summary.port_busy_time[1:]))
        problems = audit_entanglement_schedule(forged, mapped, arch, model)
        assert any(
            "at least 52.0 including holds through serialized resources in global barrier phases"
            in problem
            for problem in problems
        )


@pytest.mark.parametrize("legacy_rounding", [False, True])
def test_audit_checks_reported_peak_when_a_phase_pins_a_port(
    legacy_rounding: bool,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=2.0**55 if legacy_rounding else 250.0,
        twoq=1.0 if legacy_rounding else 100.0,
        epr_gen=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    targets, (root, local, _), (middle, *_) = (
        block.compute for block in arch.all_blocks()
    )
    mapped.cx(root, targets[0])
    if legacy_rounding:
        mapped.x(local)
    mapped.barrier()
    mapped.cx(middle, targets[1])
    mapped.barrier()
    mapped.cx(root, targets[2])
    if not legacy_rounding:
        mapped.barrier()
        mapped.x(local)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.peak_ports_in_use == (2, 0, 0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    lower_peak = replace(summary, peak_ports_in_use=(1, 0, 0))
    problems = audit_entanglement_schedule(lower_peak, mapped, arch, model)
    if legacy_rounding:
        # Earlier clocks could round away the middle hold at this absolute time.
        assert problems == ()
    else:
        # The independent final gate makes the reported busy time fit within
        # one port's total time, but the two holds overlap in the middle phase.
        assert problems == (
            "QPU 0 reports a port peak of 1, but a global barrier phase "
            "needs at least 2 to overlap",
        )


@pytest.mark.parametrize("barrier", ["full", "empty", "scoped"])
@pytest.mark.parametrize("phases", [1, 2])
def test_audit_counts_time_on_ports_held_across_global_barriers(
    barrier: str, phases: int
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=400.0,
        twoq=100.0,
        epr_gen=10.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    (first, last, _), (root, *_), (local, *_) = (
        block.compute for block in arch.all_blocks()
    )

    def synchronize() -> None:
        if barrier == "empty":
            mapped.append(Barrier(0), [])
        elif barrier == "full":
            mapped.barrier()
        else:
            mapped.barrier(root)

    mapped.cx(root, first)
    synchronize()
    for _ in range(phases):
        mapped.h(local)
        synchronize()
    mapped.cx(root, last)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    occupied = 210.0
    expected = occupied + phases * model.oneq if barrier != "scoped" else occupied
    assert summary.port_busy_time == (expected, 10.0, 0.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if barrier != "scoped":
        claim = replace(summary, port_busy_time=(occupied, 10.0, 0.0))
        assert audit_entanglement_schedule(claim, mapped, arch, model) == (
            "QPU 0 accrues 210.0 port-busy time, the plan needs at least "
            f"{expected} including holds through global barriers",
        )


@pytest.mark.parametrize(
    ("scope", "phases", "occupied"),
    [
        ("both", 1, 610.0),
        ("both", 2, 1010.0),
        ("first", 1, 210.0),
        ("last", 1, 500.0),
        ("global", 1, 610.0),
    ],
)
def test_audit_counts_time_on_ports_held_across_scoped_barriers(
    scope: str, phases: int, occupied: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=400.0,
        twoq=100.0,
        epr_gen=10.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    (first, last), (root, _), (local, _), (outside, _) = (
        block.compute for block in arch.all_blocks()
    )
    mapped.cx(root, first)
    if scope == "last":
        mapped.barrier(root)
    else:
        mapped.barrier(root, local)
    for _ in range(phases):
        if scope == "global":
            mapped.barrier()
        mapped.h(local)
        if scope == "global":
            mapped.barrier()
        if scope == "first":
            mapped.barrier(root)
        else:
            mapped.barrier(root, local)
    mapped.cx(root, last)
    for _ in range(3):
        mapped.h(outside)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.port_busy_time == (occupied, 10.0, 0.0, 0.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if scope != "global":
        assert summary.makespan == 1200.0
    if scope == "both":
        claim = replace(summary, port_busy_time=(210.0, 10.0, 0.0, 0.0))
        assert audit_entanglement_schedule(claim, mapped, arch, model) == (
            "QPU 0 accrues 210.0 port-busy time, the plan needs at least "
            f"{occupied} including holds through scoped barriers",
        )


@pytest.mark.parametrize("role", ["host", "source", "mixed"])
@pytest.mark.parametrize("includes_all_roots", [False, True])
def test_audit_adds_whole_port_holds_in_scoped_phases(
    role: str, includes_all_roots: bool
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, compute_qubits_per_qpu=3, comm_qubits_per_qpu=2)
    twoq = 100.0 if role == "host" else 0.0
    model = LatencyModel(
        oneq=0.0, twoq=twoq, epr_gen=100.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    shared, *peers = (block.compute for block in arch.all_blocks())
    pairs = [
        (
            (peer[0], local)
            if role == "host" or (role == "mixed" and index % 2 == 0)
            else (local, peer[0])
        )
        for index, (local, peer) in enumerate(zip(shared, peers, strict=True))
    ]
    roots = [root for root, _ in pairs]
    for phase in range(2):
        if phase:
            mapped.barrier(*(roots if includes_all_roots else roots[:-1]))
        for root, target in pairs:
            mapped.cx(root, target)
            mapped.x(root)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    hold = model.epr_gen + twoq
    assert summary.makespan == (4 if includes_all_roots else 3) * hold
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if includes_all_roots:
        # Three holds need two rounds on the two ports in each phase. A
        # scoped barrier can prevent packing across phases on just this QPU.
        claim = replace(summary, makespan=3 * hold)
        assert audit_entanglement_schedule(claim, mapped, arch, model) == (
            f"makespan is {claim.makespan}, but QPU 0 needs at least {4 * hold} "
            "for port holds between barriers over all its block roots",
        )


def test_audit_allows_legacy_rounding_of_scoped_port_phases() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, compute_qubits_per_qpu=3, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=0.0, twoq=0.0, epr_gen=0.1, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots, *peers = (block.compute for block in arch.all_blocks())
    finish = 0.0
    peer_busy = [0.0] * 3
    for phase in range(6):
        if phase:
            mapped.barrier(*roots)
        for root, peer in zip(roots, peers, strict=True):
            mapped.cx(root, peer[0])
            mapped.x(root)
        first_round = finish + model.epr_gen
        second_round = first_round + model.epr_gen
        peer_busy[0] += first_round - finish
        peer_busy[1] += first_round - finish
        peer_busy[2] += second_round - first_round
        finish = second_round

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert finish < summary.makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    legacy = replace(
        summary, makespan=finish, port_busy_time=(sum(peer_busy), *peer_busy)
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("direction", "expected"), [("host", 430.0), ("source", 330.0)]
)
def test_audit_adds_pinned_and_complete_port_holds(
    direction: str, expected: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, comm_qubits_per_qpu=2)
    model = LatencyModel(
        twoq=100.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    (first, middle, last), (root, *_), (other, *_) = (
        block.compute for block in arch.all_blocks()
    )
    mapped.cx(root, first)
    mapped.barrier()
    if direction == "host":
        mapped.cx(other, middle)
    else:
        mapped.cx(middle, other)
    mapped.barrier()
    mapped.cx(root, last)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 320.0
    assert summary.port_busy_time[0] == expected
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    # Keep the time of the pinned hold and omit the complete hold on the other port.
    claim = replace(summary, port_busy_time=(320.0, *summary.port_busy_time[1:]))
    assert audit_entanglement_schedule(claim, mapped, arch, model) == (
        "QPU 0 accrues 320.0 port-busy time, the plan needs at least "
        f"{expected} including holds through global barriers",
    )


@pytest.mark.parametrize("scoped", [False, True])
def test_audit_allows_legacy_rounding_when_a_port_spans_barriers(scoped: bool) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, comm_qubits_per_qpu=2)
    start = 2.0**56
    model = LatencyModel(
        oneq=8.0,
        twoq=64.0,
        swap=start,
        epr_gen=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    (first, last, _), (root, *_), (local, other, _) = (
        block.compute for block in arch.all_blocks()
    )
    mapped.swap(local, other)
    mapped.barrier()
    mapped.cx(root, first)

    def sync() -> None:
        if scoped:
            mapped.barrier(root, local)
        else:
            mapped.barrier()

    sync()
    for _ in range(3):
        mapped.h(local)
    sync()
    mapped.cx(root, last)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.port_busy_time == (152.0, 0.0, 0.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    # Earlier absolute clocks rounded away the one-qubit gates in the middle.
    legacy = replace(summary, makespan=start + 128.0, port_busy_time=(128.0, 0.0, 0.0))
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


def test_audit_allows_legacy_subnormal_channel_work_between_barriers() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    tick = ulp(0.0)
    arch = _arch(n_qpus=4, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    model = LatencyModel(
        twoq=0.0,
        epr_gen=tick,
        epr_success_prob=0.8,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    for source in (0, 2):
        if source:
            mapped.barrier()
        for root, target in zip(
            arch.block_of_qpu(source).compute,
            arch.block_of_qpu(source + 1).compute,
            strict=True,
        ):
            mapped.cx(root, target)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == summary.entanglement_time == 5 * tick
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    # Earlier clocks rounded each transfer to one tick before adding it.
    legacy = replace(summary, makespan=4 * tick, entanglement_time=4 * tick)
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize("limited_resource", ["port", "link"])
def test_audit_checks_the_combined_length_of_unequal_holds(
    limited_resource: str,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    link_limited = limited_resource == "link"
    arch = _arch(
        n_qpus=9,
        inter_topology="ring",
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=3 if link_limited else 2,
        link_capacity=2 if link_limited else 3,
    )
    model = LatencyModel(
        twoq=0.0 if link_limited else 50.0,
        epr_gen=10.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    circuit = QuantumCircuit(arch.n_phys)
    source_qpus = (4, 3, 2) if link_limited else (3, 2, 1)
    for source, target in zip(source_qpus, arch.block_of_qpu(0).compute, strict=True):
        circuit.cx(arch.block_of_qpu(source).compute[0], target)

    summary = estimate_entanglement_schedule(circuit, arch, model)
    assert summary.makespan == (50.0 if link_limited else 130.0)
    assert audit_entanglement_schedule(summary, circuit, arch, model) == ()

    # One channel must take two transfers from (40, 30, 20), or one port must
    # take two holds from (80, 70, 60). Even the two shortest exceed this time.
    forged = replace(summary, makespan=47.5 if link_limited else 125.0)
    problems = audit_entanglement_schedule(forged, circuit, arch, model)
    expected = (
        "link (0, 1) needs at least 50.0 for its indivisible transfers"
        if link_limited
        else "QPU 0 needs at least 130.0 for its port holds"
    )
    assert any(expected in problem for problem in problems)


def test_audit_allows_legacy_rounding_in_indivisible_link_windows() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=10)
    model = LatencyModel(
        twoq=0.0, epr_gen=0.1, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    previous_time = 0.0
    roots = arch.block_of_qpu(0).compute
    targets = arch.block_of_qpu(1).compute
    for root, target in zip(roots, targets):
        mapped.cx(root, target)
        previous_time += model.expected_epr_time()

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert previous_time < summary.makespan == 1.0
    legacy = replace(
        summary,
        makespan=previous_time,
        entanglement_time=previous_time,
        port_busy_time=(previous_time, previous_time),
        link_busy_time=(((0, 1), previous_time),),
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("capacity", "conflicting", "expected"),
    [(1, True, 300.0), (2, True, 100.0), (1, False, 50.0)],
)
def test_audit_checks_pairwise_conflicting_multihop_routes(
    capacity: int, conflicting: bool, expected: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=9,
        compute_qubits_per_qpu=1,
        link_capacity=capacity,
        inter_topology="ring",
    )
    model = LatencyModel(
        twoq=0.0, epr_gen=25.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    pairs = ((0, 4), (3, 7), (6, 1)) if conflicting else ((0, 2), (3, 5), (6, 8))
    for root, target in pairs:
        mapped.cx(
            arch.block_of_qpu(root).compute[0], arch.block_of_qpu(target).compute[0]
        )

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == expected
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if capacity == 1 and conflicting:
        # Different links enforce exclusion between each pair of transfers.
        # No link alone accounts for all three 100-unit routes.
        forged = replace(summary, makespan=200.0)
        problems = audit_entanglement_schedule(forged, mapped, arch, model)
        assert len(problems) == 1
        assert "pairwise conflicting routes need at least 300.0" in problems[0]


@pytest.mark.parametrize(("capacity", "expected"), [(2, 200.0), (3, 300.0)])
def test_audit_bounds_conflicting_routes_with_multiple_channels(
    capacity: int, expected: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=9,
        compute_qubits_per_qpu=capacity,
        comm_qubits_per_qpu=capacity,
        link_capacity=capacity,
        inter_topology="ring",
    )
    model = LatencyModel(
        twoq=0.0, epr_gen=25.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    qubits_by_route = [
        (arch.block_of_qpu(root).compute, arch.block_of_qpu(target).compute)
        for root, target in ((0, 4), (3, 7), (6, 1))
    ]
    if capacity == 2:
        # One transfer per route can run together on a two-channel network.
        for qubit_index in range(capacity):
            for roots, targets in qubits_by_route:
                mapped.cx(roots[qubit_index], targets[qubit_index])
    else:
        for roots, targets in qubits_by_route:
            for root, target in zip(roots, targets):
                mapped.cx(root, target)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == expected
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if capacity == 3:
        # Every pair shares a three-channel link, so at most four of the nine
        # 100-unit transfers fit at once. Two batches cannot fit all nine.
        forged = replace(summary, makespan=200.0)
        problems = audit_entanglement_schedule(forged, mapped, arch, model)
        assert len(problems) == 1
        assert "pairwise conflicting routes need at least 300.0" in problems[0]


@pytest.mark.parametrize(
    ("capacity", "prepare", "teleport", "claim", "minimum"),
    [
        (1, False, False, 300.0, 345.0),
        (1, True, False, 325.0, 425.0),
        (3, False, False, 300.0, 345.0),
        (3, True, False, 325.0, 425.0),
        (1, True, True, 400.0, 490.0),
    ],
)
def test_audit_checks_work_surrounding_conflicting_route_transfers(
    capacity: int, prepare: bool, teleport: bool, claim: float, minimum: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=9,
        compute_qubits_per_qpu=capacity,
        comm_qubits_per_qpu=capacity,
        link_capacity=capacity,
        inter_topology="ring",
        async_classical=False,
    )
    model = LatencyModel(
        oneq=80.0,
        twoq=20.0,
        swap=20.0,
        epr_gen=25.0,
        classical_rtt=10.0,
        remote_gate_overhead=5.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    for source, host in ((0, 4), (3, 7), (6, 1)):
        roots = arch.block_of_qpu(source).compute
        targets = arch.block_of_qpu(host).compute
        for root, target in zip(roots, targets, strict=True):
            if prepare:
                mapped.h(root)
            if teleport and source == 0:
                mapped.swap(target, root)
            else:
                mapped.cx(root, target)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan >= minimum
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    # No link accounts for the whole conflict group. If the last transfer
    # returns a teleported operand, only its last classical message remains.
    problems = audit_entanglement_schedule(
        replace(summary, makespan=claim), mapped, arch, model
    )
    assert problems == (
        f"makespan is {claim}, but pairwise conflicting routes need at least "
        f"{minimum} including work before and after their transfers",
    )


@pytest.mark.parametrize("capacity", [1, 3])
@pytest.mark.parametrize("local_first", [False, True])
@pytest.mark.parametrize("barrier", ["full", "empty", "scoped"])
def test_audit_combines_conflicting_routes_and_work_in_different_phases(
    capacity: int, local_first: bool, barrier: str
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=9,
        compute_qubits_per_qpu=capacity,
        comm_qubits_per_qpu=capacity,
        link_capacity=capacity,
        inter_topology="ring",
    )
    model = LatencyModel(
        oneq=400.0, twoq=0.0, epr_gen=25.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    routes = [
        (arch.block_of_qpu(root).compute, arch.block_of_qpu(target).compute)
        for root, target in ((0, 4), (3, 7), (6, 1))
    ]
    local = arch.block_of_qpu(8).compute[0]

    def append_work(is_local: bool) -> None:
        if is_local:
            mapped.h(local)
        else:
            for roots, targets in routes:
                for root, target in zip(roots, targets, strict=True):
                    mapped.cx(root, target)

    append_work(local_first)
    if barrier == "full":
        mapped.barrier()
    elif barrier == "empty":
        mapped.append(Barrier(0), [])
    else:
        mapped.barrier(*(qubit for route in routes for side in route for qubit in side))
    append_work(not local_first)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == (400.0 if barrier == "scoped" else 700.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if barrier != "scoped":
        # Each link needs at most 200 units, but the routes constrain one
        # another and need 300 together before or after the other phase.
        shortened = replace(summary, makespan=600.0)
        assert audit_entanglement_schedule(shortened, mapped, arch, model) == (
            "makespan is 600.0, but gate dependencies and resource holds in "
            "phases separated by global barriers need at least 700.0",
        )


@pytest.mark.parametrize(
    ("capacity", "case", "makespan", "claim"),
    [
        (1, "scoped", 775.0, 750.0),
        (1, "global-first", 775.0, 750.0),
        (1, "global-last", 775.0, 750.0),
        (1, "empty-last", 775.0, 750.0),
        (3, "scoped", 775.0, 750.0),
        (2, "interleaved", 675.0, None),
        (1, "partial-first", 675.0, None),
        (1, "partial-last", 750.0, None),
        (1, "independent", 400.0, None),
        (1, "fractional", 2.1700000000000004, 2.07),
        (1, "zero-local", 375.0, 350.0),
    ],
)
def test_audit_composes_conflicting_route_work_across_scoped_intervals(
    capacity: int, case: str, makespan: float, claim: float | None
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=9,
        compute_qubits_per_qpu=4 * capacity,
        comm_qubits_per_qpu=capacity,
        link_capacity=capacity,
        inter_topology="ring",
    )
    epr = 0.07 if case == "fractional" else 25.0
    model = LatencyModel(
        oneq=0.0 if case == "zero-local" else 16 * epr,
        twoq=0.0,
        epr_gen=epr,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    compute = [block.compute for block in arch.all_blocks()]
    routes = [
        (compute[src][:capacity], compute[dst][:capacity])
        for src, dst in ((0, 4), (3, 7), (6, 1))
    ]
    mapped = QuantumCircuit(arch.n_phys)
    if case == "interleaved":
        for wire in range(capacity):
            for roots, hosts in routes:
                mapped.cx(roots[wire], hosts[wire])
    else:
        for roots, hosts in routes:
            for root, host in zip(roots, hosts, strict=True):
                mapped.cx(root, host)

    local = compute[8][0]
    first_roots = [wire for roots, _ in routes for wire in roots]
    if case == "global-first":
        mapped.barrier()
    elif case == "partial-first":
        mapped.barrier(local, *first_roots[: 2 * capacity])
    elif case != "independent":
        mapped.barrier(local, *first_roots)
    mapped.h(local)

    last_roots, last_hosts = compute[2][: 3 * capacity], compute[1][capacity:]
    if case == "global-last":
        mapped.barrier()
    elif case == "empty-last":
        mapped.append(Barrier(0), [])
    elif case == "partial-last":
        mapped.barrier(local, *last_roots[1:])
    elif case != "independent":
        mapped.barrier(local, *last_roots)
    for root, host in zip(last_roots, last_hosts, strict=True):
        mapped.cx(root, host)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if claim is not None:
        # On one channel the first three routes are mutually exclusive. On
        # three channels, at most four of nine run at once. Both cases need
        # three four-hop transfers before moving on to the later work.
        if case == "zero-local":
            reason = "link transfers in phases separated by barriers over their roots"
        else:
            reason = "local work and link transfers ordered by barriers"
        assert audit_entanglement_schedule(
            replace(summary, makespan=claim), mapped, arch, model
        ) == (f"makespan is {claim}, but {reason} need at least {makespan}",)
    if case == "fractional":
        accumulated = 0.0
        for window in [4 * epr] * 3 + [model.oneq] + [epr] * 3:
            accumulated += window
        legacy = replace(summary, makespan=accumulated)
        assert legacy.makespan == 2.17 < summary.makespan
        assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize(
    "barrier", ["full", "used", "zero_delay_padding", "mixed_global", "scoped"]
)
def test_audit_counts_phases_across_barriers_covering_used_wires(barrier: str) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=3, comm_qubits_per_qpu=2, link_capacity=1)
    model = LatencyModel(
        oneq=400.0,
        twoq=0.0,
        epr_gen=100.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    first_source, second_source, local = arch.block_of_qpu(0).compute
    first_target, second_target, unused = arch.block_of_qpu(1).compute
    mapped.cx(first_source, first_target)
    mapped.cx(second_source, second_target)
    if barrier == "full":
        mapped.barrier()
    else:
        scope = [first_source, second_source, first_target, second_target]
        if barrier != "scoped":
            scope.append(local)
        mapped.barrier(*scope)
    mapped.x(local)
    if barrier == "zero_delay_padding":
        mapped.delay(0, unused)
    elif barrier == "mixed_global":
        mapped.barrier()

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == (400.0 if barrier == "scoped" else 600.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    claimed = replace(summary, makespan=500.0)
    problems = audit_entanglement_schedule(claimed, mapped, arch, model)
    if barrier == "scoped":
        assert problems == ()
    else:
        assert problems == (
            "makespan is 500.0, but gate dependencies and link transfers in "
            "phases separated by global barriers need at least 600.0",
        )


@pytest.mark.parametrize("local_phase", [False, True])
@pytest.mark.parametrize("protocol_work", [False, True])
def test_audit_allows_legacy_rounding_in_conflicting_routes(
    local_phase: bool, protocol_work: bool
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    tick = ulp(0.0)
    arch = _arch(n_qpus=9, compute_qubits_per_qpu=1, inter_topology="ring")
    model = LatencyModel(
        oneq=20 * tick,
        twoq=tick if protocol_work else 0.0,
        epr_gen=tick,
        epr_success_prob=0.95,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    for root, target in ((0, 4), (3, 7), (6, 1)):
        root_qubit = arch.block_of_qpu(root).compute[0]
        if protocol_work:
            mapped.h(root_qubit)
        mapped.cx(root_qubit, arch.block_of_qpu(target).compute[0])
    if local_phase:
        mapped.barrier()
        mapped.h(arch.block_of_qpu(8).compute[0])

    summary = estimate_entanglement_schedule(mapped, arch, model)
    local_time = 20 * tick if local_phase else 0.0
    if protocol_work:
        local_time += model.oneq + model.twoq
    assert summary.makespan == 13 * tick + local_time
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    # Each four-hop transfer formerly rounded to four ticks before summing.
    legacy = replace(
        summary, makespan=12 * tick + local_time, entanglement_time=48 * tick
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


def test_unreachable_qpus_are_reported_as_unschedulable() -> None:
    arch = _arch(inter_topology="degree_d", inter_degree=0)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)

    summary = estimate_entanglement_schedule(qc, arch, LatencyModel())

    assert summary.unschedulable_gates == 1
    assert summary.makespan > 1e8
    assert summary.link_busy_time == ()


def test_zero_link_capacity_is_reported_as_unschedulable() -> None:
    arch = _arch(link_capacity=0)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)

    summary = estimate_entanglement_schedule(qc, arch, LatencyModel())

    assert summary.unschedulable_gates == 1
    assert summary.makespan > 1e8


def test_zero_ports_leaves_every_remote_gate_unserved() -> None:
    arch = _arch(comm_qubits_per_qpu=0)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 3)

    summary = estimate_entanglement_schedule(qc, arch, LatencyModel())

    assert summary.blocks == 0
    assert summary.unschedulable_gates == 1
    assert summary.makespan > 1e8


def test_local_gates_on_separate_qpus_run_in_parallel() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 1)
    qc.cx(4, 5)

    summary = estimate_entanglement_schedule(qc, arch, LatencyModel())

    assert summary.makespan == pytest.approx(10.0)
    assert summary.qpu_busy_time == pytest.approx((10.0, 10.0))
    assert summary.epr_pairs == 0


def test_barriers_synchronise_the_qubits_they_span() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 1)
    qc.barrier(0, 1, 4)
    qc.cx(4, 5)

    summary = estimate_entanglement_schedule(qc, arch, LatencyModel())

    # The barrier drags qubit 4 to the end of QPU 0's first gate.
    assert summary.makespan == pytest.approx(20.0)


def test_teleport_block_pays_for_the_return_trip() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.swap(0, 4)

    summary = estimate_entanglement_schedule(qc, arch, LatencyModel())

    assert summary.epr_pairs == 2
    # Two distribution windows on the single link, one out and one back.
    assert summary.entanglement_time == pytest.approx(400.0)


def test_teleport_return_reserves_the_receiver_port() -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, compute_qubits_per_qpu=2, link_capacity=1)
    model = LatencyModel(
        swap=5.0, twoq=10.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.swap(arch.block_of_qpu(1).compute[0], arch.block_of_qpu(0).compute[0])
    qc.cx(arch.block_of_qpu(0).compute[1], arch.block_of_qpu(2).compute[0])

    summary = estimate_entanglement_schedule(qc, arch, model)

    # QPU 0's only port is needed for the outward distribution at t=0..10
    # and the return at t=15..25. The ten-unit distribution for the CX cannot
    # fit between them, even though it uses a different link.
    assert summary.makespan == 45.0
    assert summary.port_busy_time == (30.0, 25.0, 20.0)
    assert summary.peak_ports_in_use == (1, 1, 1)
    assert audit_entanglement_schedule(summary, qc, arch, model) == ()


@pytest.mark.parametrize(
    ("ports", "gate_time", "teleport"),
    [
        ((2, 2), 10.0, False),
        ((1, 2, 1), 10.0, False),
        ((1, 1), 0.0, False),
        ((1, 2, 1), 10.0, True),
    ],
    ids=["link", "source-port", "host-port", "return-port"],
)
def test_zero_width_reservations_leave_the_previous_availability(
    ports: tuple[int, ...], gate_time: float, teleport: bool
) -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=len(ports),
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=max(ports),
        link_capacity=1,
    )
    model = LatencyModel(
        oneq=100.0,
        twoq=gate_time,
        swap=gate_time,
        epr_gen=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    qc = QuantumCircuit(arch.n_phys)
    late_root, early_root = arch.block_of_qpu(0).compute
    late_target = arch.block_of_qpu(1).compute[0]
    early_target = arch.block_of_qpu(len(ports) - 1).compute[1]
    qc.x(late_root)
    if teleport:
        qc.swap(late_target, late_root)
    else:
        qc.cx(late_root, late_target)
    qc.cx(early_root, early_target)
    qc.x(early_target)

    summary = estimate_entanglement_schedule(qc, arch, model, ports_per_qpu=ports)

    assert summary.makespan == 100.0 + gate_time
    assert summary.entanglement_time == 0.0
    assert summary.unschedulable_gates == 0
    assert (
        audit_entanglement_schedule(summary, qc, arch, model, ports_per_qpu=ports) == ()
    )


@pytest.mark.parametrize("seed", range(5))
def test_port_budget_is_never_exceeded(seed: int) -> None:
    from quport.compiler import compile_distributed

    ports = 1 + (seed % 2)
    cfg = MultiQPUConfig(
        n_qpus=4,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=ports,
        inter_topology="ring",
    )
    qc = random_benchmark_circuit(10, 10, seed)
    result = compile_distributed(qc, cfg, seed=seed)
    arch = MultiQPUArchitecture(cfg)

    summary = estimate_entanglement_schedule(
        result.physical_circuit, arch, LatencyModel()
    )

    assert all(peak <= ports for peak in summary.peak_ports_in_use)
    assert summary.unschedulable_gates == 0
    assert summary.epr_pairs == result.aggregation.epr_pairs
    # Each QPU has `ports` ports, so its total port occupancy is bounded by
    # ports * makespan. Gate time carries no such bound: a QPU runs gates on
    # disjoint qubits concurrently and each one is counted.
    assert all(
        busy <= ports * summary.makespan + 1e-9 for busy in summary.port_busy_time
    )


def test_summary_serializes_to_standards_compliant_json() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)

    payload = estimate_entanglement_schedule(qc, arch, LatencyModel()).to_dict()
    text = json.dumps(payload, allow_nan=False)

    restored = json.loads(text)
    assert restored["epr_pairs"] == 1
    assert restored["link_busy_time"][0]["edge"] == [0, 1]


def test_plan_short_of_an_entangler_port_is_rejected() -> None:
    """Fitting the copies is not enough: the root's QPU needs a port too.

    With two ports, QPU0 can host a copy of qubit 4 and still lend a port to
    the entangler of a block rooted at qubit 1. With one, that port is taken.
    The plan never holds more than one copy per QPU, so a check on peak copies
    alone let it through, and the schedule reported a gate unschedulable
    instead of saying the plan did not fit.
    """
    arch = _arch(comm_qubits_per_qpu=1)  # QPU0 holds 0..3, QPU1 holds 4..7
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(4, 0)  # copy of 4 on QPU0
    qc.cx(1, 5)  # entangler for a copy of 1 needs a port on QPU0
    qc.cx(4, 2)  # keeps the copy of 4 live across it

    roomy_plan = aggregate_remote_operations(qc, arch, ports_per_qpu=2)
    assert roomy_plan.peak_cat_copies == (1, 1)

    with pytest.raises(ValueError, match="needs a root port on QPU 0"):
        estimate_entanglement_schedule(qc, arch, LatencyModel(), plan=roomy_plan)

    # The matching budget evicts instead: the copy of 4 to free QPU0 for the
    # entangler, then the copy of 1 to free QPU1 for the next one.
    matched = aggregate_remote_operations(qc, arch)
    summary = estimate_entanglement_schedule(qc, arch, LatencyModel(), plan=matched)
    assert summary.unschedulable_gates == 0
    assert matched.evictions == 2


def test_plan_built_for_a_larger_port_budget_is_rejected() -> None:
    """A mismatched plan is a clear error, not a silent unschedulable penalty."""
    arch = _arch(comm_qubits_per_qpu=1)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)
    qc.cx(1, 5)

    roomy_plan = aggregate_remote_operations(qc, arch, ports_per_qpu=UNBOUNDED_PORTS)

    with pytest.raises(ValueError, match="exceeds the schedule's comm-port budget"):
        estimate_entanglement_schedule(qc, arch, LatencyModel(), plan=roomy_plan)

    # Supplying the matching budget schedules the same plan without complaint.
    summary = estimate_entanglement_schedule(
        qc, arch, LatencyModel(), plan=roomy_plan, ports_per_qpu=UNBOUNDED_PORTS
    )
    assert summary.unschedulable_gates == 0


@pytest.mark.parametrize("canceled", ["gather", "cat_copy"])
def test_supplied_schedule_plan_checks_ports_only_for_routable_blocks(
    canceled: str,
) -> None:
    from dataclasses import replace

    from quport.protocol import build_telegate_circuit
    from quport.schedule import UNSCHEDULABLE_PENALTY, audit_entanglement_schedule

    arch = _arch(
        n_qpus=4,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=1,
    )
    model = LatencyModel(
        twoq=4.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    if canceled == "gather":
        # This CCX would need two ports on QPU 0. One of its operands is
        # disconnected, so only the later one-port CX can start.
        mapped.ccx(0, 4, 2)
        mapped.cx(0, 4)
        expected_overhead = 14.0
    else:
        # Both copies would occupy QPU 0, but only the reachable copy is
        # established and remains live across the canceled gate.
        mapped.cx(4, 0)
        mapped.cx(2, 0)
        mapped.cx(4, 0)
        expected_overhead = 18.0

    roomy = aggregate_remote_operations(mapped, arch, ports_per_qpu=2)
    program = build_telegate_circuit(mapped, arch, roomy)
    assert program.blocks == program.unschedulable_gates == 1
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=roomy)
    assert summary.unschedulable_gates == program.unschedulable_gates
    assert summary.makespan == UNSCHEDULABLE_PENALTY + expected_overhead
    assert summary.link_busy_time == (((0, 2), 10.0),)
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=roomy) == ()

    connected = MultiQPUArchitecture(replace(arch.cfg, inter_degree=2))
    with pytest.raises(ValueError, match="exceeds the schedule's comm-port budget"):
        estimate_entanglement_schedule(mapped, connected, model, plan=roomy)
    assert any(
        "exceeds the schedule's comm-port budget" in issue
        for issue in audit_entanglement_schedule(
            summary, mapped, connected, model, plan=roomy
        )
    )


def test_schedule_rejects_invalid_arguments() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)

    with pytest.raises(ValueError, match="plan must be an AggregationPlan"):
        estimate_entanglement_schedule(qc, arch, LatencyModel(), plan=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an integer or a sequence"):
        estimate_entanglement_schedule(qc, arch, LatencyModel(), ports_per_qpu="2")  # type: ignore[arg-type]


@pytest.mark.parametrize("ports", [[1], range(2**70)])
def test_schedule_and_audit_reject_incorrect_port_sequence_length(
    ports: list[int] | range,
) -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    model = LatencyModel()
    summary = estimate_entanglement_schedule(qc, arch, model)

    with pytest.raises(ValueError, match="length must match n_qpus"):
        estimate_entanglement_schedule(qc, arch, model, ports_per_qpu=ports)
    with pytest.raises(ValueError, match="length must match n_qpus"):
        audit_entanglement_schedule(summary, qc, arch, model, ports_per_qpu=ports)


def test_schedule_and_audit_reject_a_plan_for_a_different_circuit() -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=2)
    model = LatencyModel()
    remote = QuantumCircuit(arch.n_phys)
    remote.cx(0, arch.block_of_qpu(1).compute[0])
    plan = aggregate_remote_operations(remote, arch)

    local = QuantumCircuit(arch.n_phys)
    local.cx(0, 1)
    with pytest.raises(ValueError, match="serves instruction 0"):
        estimate_entanglement_schedule(local, arch, model, plan=plan)

    summary = estimate_entanglement_schedule(local, arch, model)
    problems = audit_entanglement_schedule(summary, local, arch, model, plan=plan)
    assert any("serves instruction 0" in problem for problem in problems)


def test_schedule_rejects_a_plan_that_keeps_a_cat_copy_across_a_root_flip() -> None:
    arch = _arch()
    model = LatencyModel()
    partner = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, partner)
    mapped.z(0)
    mapped.cx(0, partner)
    plan = aggregate_remote_operations(mapped, arch)
    assert len(plan.blocks) == 1

    altered = QuantumCircuit(arch.n_phys)
    altered.cx(0, partner)
    altered.x(0)
    altered.cx(0, partner)
    with pytest.raises(ValueError, match="cat copy of root 0 live at instruction 1"):
        estimate_entanglement_schedule(altered, arch, model, plan=plan)


# ---------------------------------------------------------------------------
# Auditing a finished entanglement schedule
# ---------------------------------------------------------------------------


def _scheduled_case(**overrides):
    """A compiled schedule with real EPR traffic, plus its inputs."""
    from quport.aggregation import aggregate_remote_operations
    from quport.compiler import compile_distributed
    from quport.pipeline import random_benchmark_circuit

    settings = dict(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=2,
        inter_topology="ring",
        optimization_level=0,
    )
    settings.update(overrides)
    cfg = MultiQPUConfig(**settings)
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel()
    qc = random_benchmark_circuit(n_logical=9, depth=10, seed=0)
    res = compile_distributed(qc, cfg, model, seed=0, strategy="tpccap_sa")
    plan = aggregate_remote_operations(
        res.physical_circuit, arch, ports_per_qpu=cfg.comm_qubits_per_qpu
    )
    summary = estimate_entanglement_schedule(
        res.physical_circuit, arch, model, plan=plan
    )
    assert summary.link_busy_time, "the fixture must generate EPR traffic"
    return summary, res.physical_circuit, arch, model, plan


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"inter_topology": "switch", "comm_qubits_per_qpu": 1},
        {"inter_topology": "mesh", "n_qpus": 4, "link_capacity": 2},
        {"n_qpus": 4, "compute_qubits_per_qpu": 4, "comm_qubits_per_qpu": 1},
    ],
    ids=["ring", "switch-1port", "mesh-2channels", "wide"],
)
def test_schedule_satisfies_the_properties_it_must(overrides):
    from quport.schedule import audit_entanglement_schedule

    summary, mapped, arch, model, plan = _scheduled_case(**overrides)

    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()


def test_audit_catches_a_schedule_that_cannot_be_true():
    """Each corruption breaks a property that holds by theorem, not convention."""
    import dataclasses

    from quport.schedule import audit_entanglement_schedule

    summary, mapped, arch, model, plan = _scheduled_case()
    edge, _busy = summary.link_busy_time[0]

    cases = {
        "cat copies at once": dataclasses.replace(
            summary, peak_ports_in_use=tuple(99 for _ in summary.peak_ports_in_use)
        ),
        "port-busy time": dataclasses.replace(
            summary,
            port_busy_time=tuple(
                summary.makespan * 1000.0 for _ in summary.port_busy_time
            ),
        ),
        "channels": dataclasses.replace(
            summary,
            link_busy_time=((edge, summary.makespan * 1000.0),)
            + summary.link_busy_time[1:],
        ),
        "per-link busy times sum": dataclasses.replace(
            summary, entanglement_time=summary.entanglement_time + 1.0
        ),
        "serialised on the busiest": dataclasses.replace(summary, makespan=1.0),
        "operations spanning more than one QPU": dataclasses.replace(
            summary, remote_gates=summary.remote_gates + 1
        ),
        "only": dataclasses.replace(
            summary, unschedulable_gates=summary.remote_gates + 1
        ),
        "the plan has": dataclasses.replace(summary, blocks=summary.blocks + 1),
        "the plan spends": dataclasses.replace(
            summary, epr_pairs=summary.epr_pairs + 1
        ),
        "entries for": dataclasses.replace(
            summary, qpu_busy_time=summary.qpu_busy_time[:-1]
        ),
    }

    for expected, broken in cases.items():
        problems = audit_entanglement_schedule(broken, mapped, arch, model, plan=plan)
        assert problems, f"audit missed: {expected}"
        assert any(
            expected in problem for problem in problems
        ), f"audit reported {problems} for {expected!r}"


def test_audit_holds_a_schedule_to_the_plan_it_describes():
    """The plan fixes a schedule's link traffic, gate time, unserved gates and a
    floor on its port time whatever the timing; each of these used to pass."""
    import dataclasses

    from quport.schedule import UNSCHEDULABLE_PENALTY, audit_entanglement_schedule

    summary, mapped, arch, model, plan = _scheduled_case()
    links = dict(summary.link_busy_time)
    zeroed = tuple(0.0 for _ in summary.port_busy_time)

    cases = {
        "not a finite non-negative number": dataclasses.replace(
            summary, qpu_busy_time=tuple(-1.0 for _ in summary.qpu_busy_time)
        ),
        "listed more than once": dataclasses.replace(
            summary, link_busy_time=summary.link_busy_time[:1] * 2
        ),
        "holds at most": dataclasses.replace(
            summary, peak_ports_in_use=tuple(0 for _ in summary.peak_ports_in_use)
        ),
        "its gates take": dataclasses.replace(
            summary, qpu_busy_time=tuple(0.0 for _ in summary.qpu_busy_time)
        ),
        "the plan's blocks put": dataclasses.replace(
            summary,
            link_busy_time=tuple((edge, 0.0) for edge in links),
            entanglement_time=0.0,
        ),
        "hold ports for at least": dataclasses.replace(
            summary,
            port_busy_time=zeroed,
            peak_ports_in_use=tuple(0 for _ in zeroed),
        ),
        "leaves 0 unserved": dataclasses.replace(
            summary, unschedulable_gates=1, makespan=UNSCHEDULABLE_PENALTY
        ),
        "each charged": dataclasses.replace(summary, unschedulable_gates=1),
        "not a link of the interconnect": dataclasses.replace(
            summary,
            link_busy_time=summary.link_busy_time + (((0, arch.cfg.n_qpus), 0.0),),
        ),
    }

    for expected, broken in cases.items():
        problems = audit_entanglement_schedule(broken, mapped, arch, model, plan=plan)
        assert any(
            expected in problem for problem in problems
        ), f"audit reported {problems} for {expected!r}"


@pytest.mark.parametrize("include_adjacency", [False, True])
def test_audit_uses_the_custom_interconnect_selected_for_scheduling(
    include_adjacency: bool,
) -> None:
    from dataclasses import replace

    from quport.network import QpuShortestPaths, all_pairs_shortest_paths
    from quport.schedule import audit_entanglement_schedule

    paths = all_pairs_shortest_paths([[], [3], [3], [1, 2]])
    if not include_adjacency:
        paths = replace(paths, adj=None)

    class CustomRoutes(MultiQPUArchitecture):
        def qpu_shortest_paths(self) -> QpuShortestPaths:
            return paths

    arch = CustomRoutes(
        MultiQPUConfig(
            n_qpus=4,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            inter_topology="ring",
        )
    )
    assert 2 in arch.qpu_graph()[1] and 3 not in arch.qpu_graph()[1]
    model = LatencyModel(
        twoq=0.0, epr_gen=3.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(arch.block_of_qpu(1).compute[0], arch.block_of_qpu(2).compute[0])

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 6.0
    assert summary.link_busy_time == (((1, 3), 6.0), ((2, 3), 6.0))
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    for edge in ((1, 2), (3, 1)):
        altered = replace(
            summary, link_busy_time=summary.link_busy_time + ((edge, 0.0),)
        )
        problems = audit_entanglement_schedule(altered, mapped, arch, model)
        assert f"link {edge} is not a link of the interconnect" in problems
    duplicate = replace(
        summary, link_busy_time=summary.link_busy_time + (((1, 3), 0.0),)
    )
    problems = audit_entanglement_schedule(duplicate, mapped, arch, model)
    assert "link (1, 3) is listed more than once" in problems


def test_audit_reports_malformed_numeric_fields_before_arithmetic() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    summary, mapped, arch, model, plan = _scheduled_case()
    malformed = replace(
        summary,
        remote_gates=True,
        port_busy_time=("invalid", *summary.port_busy_time[1:]),  # type: ignore[arg-type]
    )

    problems = audit_entanglement_schedule(malformed, mapped, arch, model, plan=plan)
    assert any("remote_gates is True" in problem for problem in problems)
    assert any("port_busy_time[0] is 'invalid'" in problem for problem in problems)


def test_audit_reports_a_link_entry_without_a_busy_time() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    summary, mapped, arch, model, plan = _scheduled_case()
    malformed = replace(summary, link_busy_time=(((0, 1),),))  # type: ignore[arg-type]
    problems = audit_entanglement_schedule(malformed, mapped, arch, model, plan=plan)
    assert any("must contain an edge and busy time" in problem for problem in problems)


@pytest.mark.parametrize(
    "field", ["peak_ports_in_use", "port_busy_time", "qpu_busy_time"]
)
def test_audit_reports_occupancy_vectors_reloaded_as_null(field: str) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    summary, mapped, arch, model, plan = _scheduled_case()
    malformed = replace(summary, **{field: None})
    problems = audit_entanglement_schedule(malformed, mapped, arch, model, plan=plan)
    assert any(f"{field} must contain a sequence" in problem for problem in problems)


@pytest.mark.parametrize("latency", [1e-12, 1e-300, ulp(0.0)])
def test_audit_detects_missing_work_at_small_time_scales(latency: float) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch()
    model = LatencyModel(
        oneq=latency,
        twoq=latency,
        swap=latency,
        epr_gen=latency,
        classical_rtt=latency,
        remote_gate_overhead=latency,
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, arch.block_of_qpu(1).compute[0])
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    no_span = replace(summary, makespan=0.0)
    problems = audit_entanglement_schedule(no_span, mapped, arch, model)
    assert any("makespan is 0.0" in problem for problem in problems)

    no_total = replace(summary, entanglement_time=0.0)
    problems = audit_entanglement_schedule(no_total, mapped, arch, model)
    assert any("per-link busy times sum to" in problem for problem in problems)

    no_work = replace(
        summary,
        makespan=0.0,
        entanglement_time=0.0,
        peak_ports_in_use=(0, 0),
        port_busy_time=(0.0, 0.0),
        qpu_busy_time=(0.0, 0.0),
        link_busy_time=tuple((edge, 0.0) for edge, _busy in summary.link_busy_time),
    )
    problems = audit_entanglement_schedule(no_work, mapped, arch, model)
    assert any("makespan is 0.0" in problem for problem in problems)
    assert any("gates take" in problem for problem in problems)
    assert any("plan's blocks put" in problem for problem in problems)


def test_audit_checks_busy_time_against_the_reported_port_peak() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=2, comm_qubits_per_qpu=4, link_capacity=2)
    model = LatencyModel()
    mapped = QuantumCircuit(arch.n_phys)
    first, second = arch.block_of_qpu(1).compute
    mapped.cx(0, first)
    mapped.cx(1, second)
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.peak_ports_in_use == (2, 2)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(summary, peak_ports_in_use=(1, 1))
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any("simultaneously occupied ports" in problem for problem in problems)

    forged = replace(summary, peak_ports_in_use=(3, 3))
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any("only 2 port acquisitions" in problem for problem in problems)


@pytest.mark.parametrize("operation", ["cx", "swap"])
@pytest.mark.parametrize("empty_barrier", [False, True])
def test_audit_rejects_overlapping_port_holds_separated_by_a_global_barrier(
    operation: str, empty_barrier: bool
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(comm_qubits_per_qpu=2, link_capacity=2)
    first, second, _ = arch.block_of_qpu(1).compute
    model = LatencyModel(
        twoq=5.0, swap=5.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    getattr(mapped, operation)(0, first)
    if empty_barrier:
        mapped.append(Barrier(0), [])
    else:
        mapped.barrier()
    getattr(mapped, operation)(1, second)
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == (30.0 if operation == "cx" else 50.0)
    assert summary.peak_ports_in_use == (1, 1)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(summary, peak_ports_in_use=(2, 2))
    assert audit_entanglement_schedule(forged, mapped, arch, model) == (
        "QPU 0 reports a peak of 2 ports, but its global barriers allow at most 1 to overlap",
        "QPU 1 reports a peak of 2 ports, but its global barriers allow at most 1 to overlap",
    )


@pytest.mark.parametrize("operation", ["cx", "swap"])
def test_audit_checks_scoped_barriers_over_all_roots_using_a_qpus_ports(
    operation: str,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, comm_qubits_per_qpu=2, link_capacity=2)
    first, second, _ = arch.block_of_qpu(1).compute
    other_roots = arch.block_of_qpu(2).compute
    other_targets = arch.block_of_qpu(3).compute
    model = LatencyModel(
        twoq=5.0, swap=5.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    getattr(mapped, operation)(0, first)
    mapped.cx(other_roots[0], other_targets[0])
    # A CX copy is rooted at its control. A SWAP teleports its second operand.
    mapped.barrier(*((0, 1) if operation == "cx" else (first, second)))
    getattr(mapped, operation)(1, second)
    mapped.cx(other_roots[1], other_targets[1])
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.peak_ports_in_use == (1, 1, 2, 2)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(summary, peak_ports_in_use=(2, 2, 2, 2))
    assert audit_entanglement_schedule(forged, mapped, arch, model) == (
        "QPU 0 reports a peak of 2 ports, but barriers over its block roots "
        "allow at most 1 to overlap",
        "QPU 1 reports a peak of 2 ports, but barriers over its block roots "
        "allow at most 1 to overlap",
    )


@pytest.mark.parametrize("mode", ["partial", "scoped_live_copy", "global_live_copy"])
def test_audit_allows_port_overlap_across_a_barrier(mode: str) -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch(comm_qubits_per_qpu=2, link_capacity=2)
    first, second, third = arch.block_of_qpu(1).compute
    model = LatencyModel(
        twoq=5.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, first)
    if mode == "global_live_copy":
        mapped.barrier()
    elif mode == "scoped_live_copy":
        mapped.barrier(0, 1)
    else:
        mapped.barrier(0, 2)
    mapped.cx(1, second)
    live_copy = mode != "partial"
    if live_copy:
        mapped.cx(0, third)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.peak_ports_in_use == ((1, 2) if live_copy else (2, 2))
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()


@pytest.mark.parametrize(("operation", "trips"), [("cx", 1), ("swap", 2)])
@pytest.mark.parametrize("epr_gen", [0.0, 10.0])
def test_audit_rejects_excess_busy_time_on_source_only_ports(
    operation: str, trips: int, epr_gen: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=200.0,
        twoq=100.0,
        swap=100.0,
        epr_gen=epr_gen,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    first = arch.block_of_qpu(0).compute[0]
    second = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    # The host port stays occupied while its operand finishes this gate.
    mapped.x(second if operation == "cx" else first)
    getattr(mapped, operation)(first, second)
    plan = aggregate_remote_operations(mapped, arch)
    (block,) = plan.blocks
    root, host = block.root_qpu, block.remote_qpu
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert summary.port_busy_time[root] == trips * epr_gen
    assert summary.port_busy_time[host] > model.twoq + trips * epr_gen
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()

    busy = list(summary.port_busy_time)
    peak = list(summary.peak_ports_in_use)
    busy[root] = summary.makespan
    peak[root] = 1
    forged = replace(summary, port_busy_time=tuple(busy), peak_ports_in_use=tuple(peak))
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert any("its source ports are occupied for" in problem for problem in problems)


@pytest.mark.parametrize("protocol", ["cat", "teleport"])
@pytest.mark.parametrize(
    ("preparation", "transfer"),
    [(100.0, 10.0), (2 * ulp(0.0), ulp(0.0))],
)
@pytest.mark.parametrize("placement", ["before", "after", "both"])
def test_audit_bounds_host_busy_time_between_root_dependencies(
    protocol: str, preparation: float, transfer: float, placement: str
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch()
    model = LatencyModel(
        oneq=preparation,
        twoq=transfer,
        swap=transfer,
        epr_gen=transfer,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    source, host = (block.compute[0] for block in arch.all_blocks())
    before = placement in ("before", "both")
    after = placement in ("after", "both")
    if before:
        mapped.x(source)
    if protocol == "cat":
        mapped.cx(source, host)
    else:
        mapped.swap(host, source)
    if after:
        mapped.x(source)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.peak_ports_in_use == (1, 1)
    assert summary.port_busy_time[1] == (2 if protocol == "cat" else 3) * transfer
    assert (
        summary.makespan == (before + after) * preparation + summary.port_busy_time[1]
    )
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    # With work on both sides, the claim fits either individual bound.
    claimed_busy = summary.makespan - (preparation if before and after else 0.0)
    forged = replace(summary, port_busy_time=(summary.port_busy_time[0], claimed_busy))
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    bounds = []
    if before:
        bounds.append(f"its first hold cannot start before {preparation}")
    if after:
        bounds.append(
            f"its last hold must leave at least {preparation} for subsequent work "
            "depending on its root"
        )
    assert problems == (
        f"QPU 1 accrues {claimed_busy} port-busy time, but "
        f"{' and '.join(bounds)} in a {summary.makespan} makespan",
    )


def test_audit_includes_earlier_source_holds_on_a_late_host() -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3)
    model = LatencyModel(
        oneq=100.0, twoq=10.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    outgoing, incoming, _ = arch.block_of_qpu(0).compute
    target = arch.block_of_qpu(1).compute[0]
    source = arch.block_of_qpu(2).compute[0]
    mapped.cx(outgoing, target)
    mapped.x(source)
    mapped.cx(source, incoming)
    mapped.x(outgoing)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 120.0
    assert summary.peak_ports_in_use == (1, 1, 1)
    assert summary.port_busy_time == (30.0, 20.0, 10.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()


@pytest.mark.parametrize("protocol", ["cat", "teleport"])
@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
@pytest.mark.parametrize("port_capacity", [1, 2])
def test_audit_bounds_port_holds_with_different_root_deadlines(
    protocol: str, unit: float, port_capacity: int
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, comm_qubits_per_qpu=port_capacity, async_classical=False)
    model = LatencyModel(
        oneq=100 * unit,
        twoq=20 * unit,
        swap=10 * unit,
        epr_gen=10 * unit,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    for qpu, host in enumerate(arch.block_of_qpu(0).compute, start=1):
        root = arch.block_of_qpu(qpu).compute[0]
        if protocol == "cat":
            mapped.cx(root, host)
        else:
            mapped.swap(host, root)
        if qpu < 3:
            mapped.x(root)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == (160 if port_capacity == 1 else 130) * unit
    assert summary.peak_ports_in_use[0] == port_capacity
    assert summary.port_busy_time[0] == 90 * unit
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if port_capacity == 1:
        # Both 30-unit holds with a 100-unit tail need to finish within
        # 40 units. The third hold has no work left after release.
        claim = 140 * unit
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but QPU 0 needs at least {160 * unit} for "
            f"port holds followed by {100 * unit} or more of work",
        )


def test_local_root_work_can_run_during_a_live_host_hold() -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch()
    model = LatencyModel(
        oneq=100.0, twoq=10.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    source = arch.block_of_qpu(0).compute[0]
    first, second, _ = arch.block_of_qpu(1).compute
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(source, first)
    mapped.z(source)
    mapped.cx(source, second)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.blocks == 1
    assert summary.makespan == 110.0
    assert summary.port_busy_time == (10.0, 30.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()


def test_audit_ignores_zero_duration_source_port_acquisitions() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(comm_qubits_per_qpu=2)
    model = LatencyModel(epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=10.0)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.swap(0, arch.block_of_qpu(1).compute[0])
    plan = aggregate_remote_operations(mapped, arch)
    (block,) = plan.blocks
    assert block.protocol == "teleport"
    root = block.root_qpu
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert summary.peak_ports_in_use[root] == 1
    assert summary.port_busy_time[root] == 10.0
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()

    peak = list(summary.peak_ports_in_use)
    peak[root] = 2
    forged = replace(summary, peak_ports_in_use=tuple(peak))
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert any("only 1 port acquisition" in problem for problem in problems)


@pytest.mark.parametrize("protocol", ["cat", "teleport"])
def test_audit_rejects_fabricated_port_holds_for_an_instant_gate(protocol: str) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch()
    model = LatencyModel(
        oneq=10.0,
        twoq=0.0,
        swap=0.0,
        epr_gen=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    first, idle, _ = arch.block_of_qpu(0).compute
    second = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    if protocol == "cat":
        mapped.cx(first, second)
    else:
        mapped.swap(first, second)
    mapped.x(idle)
    plan = aggregate_remote_operations(mapped, arch)
    (block,) = plan.blocks
    assert block.protocol == protocol
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert summary.makespan == 10.0
    assert summary.port_busy_time == (0.0, 0.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()

    peak = tuple(int(qpu == block.remote_qpu) for qpu in range(2))
    forged = replace(
        summary,
        peak_ports_in_use=peak,
        port_busy_time=tuple(summary.makespan * count for count in peak),
    )
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert any("only 0 port acquisitions" in problem for problem in problems)


@pytest.mark.parametrize("global_barrier", [False, True])
def test_audit_excludes_instant_teleports_from_barrier_phase_peaks(
    global_barrier: bool,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(comm_qubits_per_qpu=2)
    model = LatencyModel(
        twoq=5.0, swap=0.0, epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    first_target, instant_target, second_target = arch.block_of_qpu(0).compute
    first_root, second_root, instant_root = arch.block_of_qpu(1).compute
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(first_root, first_target)
    mapped.swap(instant_target, instant_root)
    if global_barrier:
        mapped.barrier()
    else:
        mapped.barrier(first_root, second_root)
    mapped.cx(second_root, second_target)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 10.0
    assert summary.peak_ports_in_use == (1, 0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(summary, peak_ports_in_use=(2, 0))
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any("allow at most 1 to overlap" in problem for problem in problems)


def test_audit_counts_host_holds_joined_by_multiple_gate_operands() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=20.0, twoq=5.0, epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    first, second, _ = arch.block_of_qpu(0).compute
    first_root, second_root, idle = arch.block_of_qpu(1).compute
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(first_root, first)
    mapped.cx(second_root, second)
    mapped.cx(first, second)
    mapped.cx(first_root, second)
    mapped.cx(second_root, first)
    mapped.x(idle)
    mapped.x(idle)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 40.0
    assert summary.port_busy_time == (30.0, 0.0)
    assert summary.peak_ports_in_use == (2, 0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(summary, peak_ports_in_use=(1, 0))
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any(
        "local instruction 2 overlaps at least 2 host holds" in p for p in problems
    )


def test_audit_bounds_host_hold_through_classical_feedforward() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch()
    model = LatencyModel(
        oneq=20.0, twoq=5.0, epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    first, left, right = arch.block_of_qpu(0).compute
    root = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 3)
    measured, left_flag, right_flag = mapped.clbits
    mapped.cx(root, first)
    mapped.measure(first, measured)
    mapped.store(left_flag, measured)
    mapped.store(right_flag, measured)
    with mapped.if_test((left_flag, True)):
        mapped.x(left)
    with mapped.if_test((right_flag, True)):
        mapped.x(right)
    mapped.cx(left, right)
    mapped.cx(root, right)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.blocks == 1
    # The two feedforward operations overlap, but the copy spans their entire chain.
    assert summary.makespan == 55.0
    assert summary.port_busy_time == (55.0, 0.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(summary, port_busy_time=(10.0, 0.0))
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any(
        "at least 55.0 including holds through gate dependencies" in p for p in problems
    )


@pytest.mark.parametrize("distribution", [0.0, 2.0])
def test_audit_bounds_host_hold_through_teleport_and_store(distribution: float) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=20.0,
        twoq=5.0,
        swap=40.0,
        epr_gen=distribution,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    first, second = arch.block_of_qpu(0).compute
    root = arch.block_of_qpu(1).compute[0]
    target = arch.block_of_qpu(2).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 2)
    measured, flag = mapped.clbits
    mapped.cx(root, first)
    mapped.swap(target, first)
    mapped.measure(first, measured)
    mapped.store(flag, measured)
    with mapped.if_test((flag, True)):
        mapped.x(second)
    mapped.cx(root, second)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    host_busy = 90.0 + 5 * distribution
    assert summary.makespan == 90.0 + 3 * distribution
    assert summary.port_busy_time == (host_busy, distribution, 40.0 + 2 * distribution)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(
        summary,
        port_busy_time=(
            host_busy - 40.0 - 2 * distribution,
            *summary.port_busy_time[1:],
        ),
    )
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any(
        f"at least {host_busy} including holds through gate dependencies" in p
        for p in problems
    )


def test_audit_allows_root_work_to_overlap_another_copys_disentangling() -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2, async_classical=False
    )
    model = LatencyModel(
        oneq=30.0, twoq=5.0, epr_gen=0.0, classical_rtt=5.0, remote_gate_overhead=0.0
    )
    host = arch.block_of_qpu(0).compute[0]
    root = arch.block_of_qpu(1).compute[0]
    first, second = arch.block_of_qpu(2).compute
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(root, host)
    mapped.cx(host, first)
    mapped.z(host)
    mapped.cx(host, second)
    mapped.cx(root, host)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    # The host's Z ends at 45, after the inner block has disentangled at 30.
    assert summary.makespan == 55.0
    assert summary.port_busy_time == (60.0, 5.0, 20.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()


@pytest.mark.parametrize(
    ("case", "makespan", "host_busy"),
    [
        ("serialized", 35.0, 55.0),
        ("parallel", 26.0, 46.0),
        ("not_ancestor", 33.0, 45.0),
        ("not_descendant", 26.0, 46.0),
        ("root_work", 55.0, 55.0),
        ("independent_work", 35.0, 55.0),
    ],
)
def test_audit_charges_link_contention_inside_the_host_hold(
    case: str, makespan: float, host_busy: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=3,
        link_capacity=2 if case == "parallel" else 1,
    )
    model = LatencyModel(
        oneq=1.0, twoq=1.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    opener, first_root, second_root, closing = arch.block_of_qpu(0).compute
    root, independent, *_ = arch.block_of_qpu(1).compute
    first_target, second_target, *_ = arch.block_of_qpu(2).compute
    mapped = QuantumCircuit(arch.n_phys)
    work = {"root_work": root, "independent_work": independent}.get(case)
    if work is not None:
        for _ in range(10):
            mapped.x(work)
    mapped.cx(root, opener)
    mapped.cx(opener, first_root)
    if case == "not_descendant":
        mapped.cx(second_root, second_target)
    else:
        mapped.cx(opener, second_root)
    mapped.cx(first_root, first_target)
    if case != "not_descendant":
        mapped.cx(second_root, second_target)
    mapped.cx(first_root, closing)
    if case != "not_ancestor":
        mapped.cx(second_root, closing)
    mapped.cx(root, closing)
    if work is not None:
        for _ in range(10):
            mapped.x(work)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert summary.port_busy_time[0] == host_busy
    assert dict(summary.link_busy_time)[0, 2] == 20.0
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    if case == "serialized":
        forged = replace(summary, port_busy_time=(50.0, *summary.port_busy_time[1:]))
        problems = audit_entanglement_schedule(forged, mapped, arch, model)
        assert any(
            "at least 52.0 including holds through dependent link transfers" in p
            for p in problems
        )
    if case == "root_work":
        forged = replace(summary, makespan=51.0)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            "makespan is 51.0, but a contended host hold and its root "
            "dependencies need at least 52.0",
        )


def _contended_source_circuit(
    arch: MultiQPUArchitecture, *, teleport: bool, root_work: int
) -> QuantumCircuit:
    opener, first_root, second_root, closing = arch.block_of_qpu(0).compute
    root = arch.block_of_qpu(1).compute[0]
    first_target, second_target, *_ = arch.block_of_qpu(2).compute
    mapped = QuantumCircuit(arch.n_phys)
    for _ in range(root_work):
        mapped.x(root)
    mapped.cx(root, opener)
    mapped.cx(opener, first_root)
    mapped.cx(opener, second_root)
    for source, target in ((first_root, first_target), (second_root, second_target)):
        if teleport:
            mapped.swap(target, source)
        else:
            mapped.cx(source, target)
        mapped.cx(source, closing)
    mapped.cx(root, closing)
    for _ in range(root_work):
        mapped.x(root)
    return mapped


@pytest.mark.parametrize("root_work", [0, 10])
@pytest.mark.parametrize(
    ("teleport", "epr", "rtt", "overhead", "makespan", "host_busy", "required_busy"),
    [
        (False, 10.0, 0.0, 0.0, 35.0, 55.0, 52.0),
        (False, 0.0, 0.0, 10.0, 35.0, 55.0, 52.0),
        (True, 0.0, 10.0, 0.0, 66.0, 106.0, 102.0),
    ],
)
def test_audit_charges_source_port_contention_inside_the_host_hold(
    teleport: bool,
    epr: float,
    rtt: float,
    overhead: float,
    makespan: float,
    host_busy: float,
    required_busy: float,
    root_work: int,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=2,
        link_capacity=2,
        async_classical=False,
    )
    model = LatencyModel(
        oneq=1.0,
        twoq=1.0,
        swap=1.0,
        epr_gen=epr,
        classical_rtt=rtt,
        remote_gate_overhead=overhead,
    )
    mapped = _contended_source_circuit(arch, teleport=teleport, root_work=root_work)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan + 2 * root_work
    assert summary.port_busy_time[0] == host_busy
    assert dict(summary.link_busy_time)[0, 2] == 2 * epr
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(
        summary, port_busy_time=(required_busy - 2, *summary.port_busy_time[1:])
    )
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any(
        f"at least {required_busy} including holds through dependent source-port reservations"
        in problem
        for problem in problems
    )
    completion = (62.0 if teleport else 32.0) + 2 * root_work
    forged = replace(summary, makespan=completion - 1)
    assert audit_entanglement_schedule(forged, mapped, arch, model) == (
        f"makespan is {completion - 1}, but a contended host hold and its root "
        f"dependencies need at least {completion}",
    )


@pytest.mark.parametrize(
    ("case", "makespan", "claim", "floor"),
    [
        ("serial", 71.0, 63.0, 64.0),
        ("overlapping", 45.0, None, None),
        ("fractional", 0.6000000000000001, 0.55, 0.6000000000000001),
    ],
)
def test_audit_composes_contended_host_holds_only_in_root_order(
    case: str, makespan: float, claim: float | None, floor: float | None
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=5, compute_qubits_per_qpu=8, comm_qubits_per_qpu=2, link_capacity=2
    )
    fractional = case == "fractional"
    model = LatencyModel(
        oneq=0.0 if fractional else 1.0,
        twoq=0.0 if fractional else 1.0,
        epr_gen=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.1 if fractional else 10.0,
    )
    root = arch.block_of_qpu(1).compute[0]
    host = arch.block_of_qpu(0).compute
    targets = arch.block_of_qpu(3).compute
    mapped = QuantumCircuit(arch.n_phys)

    def contained_work(wires: list[int], peers: list[int]) -> None:
        opening, first, second, closing = wires
        mapped.cx(opening, first)
        mapped.cx(opening, second)
        mapped.cx(first, peers[0])
        mapped.cx(first, closing)
        mapped.cx(second, peers[1])
        mapped.cx(second, closing)

    if case == "overlapping":
        second_host = arch.block_of_qpu(2).compute[:4]
        other_targets = arch.block_of_qpu(4).compute[:2]
        mapped.cx(root, host[0])
        mapped.cx(root, second_host[0])
        contained_work(host[:4], targets[:2])
        contained_work(second_host, other_targets)
        mapped.cx(root, host[3])
        mapped.cx(root, second_host[3])
    else:
        mapped.cx(root, host[0])
        contained_work(host[:4], targets[:2])
        mapped.cx(root, host[3])
        mapped.x(root)
        mapped.cx(root, host[4])
        contained_work(host[4:], targets[2:4])
        mapped.cx(root, host[7])

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == makespan
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if claim is not None:
        # Each hold includes its own setup, endpoint gates and the two
        # source setups sharing its host's remaining port.
        forged = replace(summary, makespan=claim)
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"makespan is {claim}, but serial contended host holds on "
            f"the same root need at least {floor}",
        )
    if fractional:
        historical = 0.0
        for _ in range(6):
            historical += 0.1
        assert historical == 0.6
        legacy = replace(summary, makespan=historical)
        assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


def test_audit_allows_legacy_rounding_of_contended_completion() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3, compute_qubits_per_qpu=4, comm_qubits_per_qpu=2, link_capacity=2
    )
    model = LatencyModel(
        oneq=0.1, twoq=0.0, epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=0.1
    )
    mapped = _contended_source_circuit(arch, teleport=False, root_work=2)
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 0.7000000000000001
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    historical = 0.0
    for _ in range(7):
        historical += 0.1
    assert historical == 0.7
    legacy = replace(summary, makespan=historical)
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()
    forged = replace(summary, makespan=0.65)
    assert audit_entanglement_schedule(forged, mapped, arch, model) == (
        "makespan is 0.65, but a contended host hold and its root dependencies "
        "need at least 0.7000000000000001",
    )


@pytest.mark.parametrize(
    ("case", "makespan", "host_busy", "required_busy"),
    [
        ("serialized", 37.0, 59.0, 56.0),
        ("overhead_only", 37.0, 59.0, 56.0),
        ("mixed", 37.0, 58.0, 54.0),
        ("root_work", 57.0, 59.0, 56.0),
        ("parallel", 27.0, 49.0, None),
        ("not_ancestor", 35.0, 48.0, None),
        ("not_descendant", 27.0, 49.0, None),
        ("overlapping_return", 80.0, 134.0, None),
    ],
)
def test_audit_charges_receiver_port_contention_inside_the_host_hold(
    case: str, makespan: float, host_busy: float, required_busy: float | None
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3,
        compute_qubits_per_qpu=4,
        comm_qubits_per_qpu=3,
        link_capacity=2,
        async_classical=False,
    )
    model = LatencyModel(
        oneq=1.0,
        twoq=1.0,
        swap=1.0,
        epr_gen=0.0 if case == "overhead_only" else 10.0,
        classical_rtt=5.0 if case == "overlapping_return" else 0.0,
        remote_gate_overhead=10.0 if case == "overhead_only" else 0.0,
    )
    ports = (3 if case == "parallel" else 2, 2, 2)
    opener, first_target, second_target, closing = arch.block_of_qpu(0).compute
    root, first_source, *_ = arch.block_of_qpu(1).compute
    second_source = arch.block_of_qpu(2).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 3)
    measured, left, right = mapped.clbits
    if case == "root_work":
        for _ in range(10):
            mapped.x(root)
    mapped.cx(root, opener)
    mapped.measure(opener, measured)
    mapped.store(left, measured)
    mapped.store(right, measured)
    with mapped.if_test((left, True)):
        mapped.x(first_source)
    if case == "not_descendant":
        mapped.cx(second_source, second_target)
        mapped.x(second_source)
    else:
        with mapped.if_test((right, True)):
            mapped.x(second_target if case == "mixed" else second_source)
    if case == "overlapping_return":
        mapped.swap(first_target, first_source)
    else:
        mapped.cx(first_source, first_target)
    mapped.x(first_source)
    if case == "mixed":
        mapped.cx(second_target, second_source)
    elif case == "overlapping_return":
        mapped.swap(second_target, second_source)
    elif case != "not_descendant":
        mapped.cx(second_source, second_target)
    mapped.cx(first_target, closing)
    if case != "not_ancestor":
        mapped.cx(second_target, closing)
    mapped.cx(root, closing)
    if case == "root_work":
        for _ in range(10):
            mapped.x(root)

    summary = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=ports)
    assert summary.makespan == makespan
    assert summary.port_busy_time[0] == host_busy
    assert (
        audit_entanglement_schedule(summary, mapped, arch, model, ports_per_qpu=ports)
        == ()
    )

    if required_busy is not None:
        forged = replace(
            summary, port_busy_time=(required_busy - 1, *summary.port_busy_time[1:])
        )
        problems = audit_entanglement_schedule(
            forged, mapped, arch, model, ports_per_qpu=ports
        )
        assert any(
            f"at least {required_busy} including holds through dependent receiver-port reservations"
            in problem
            for problem in problems
        )
    if case == "serialized":
        forged = replace(summary, makespan=30.0)
        problems = audit_entanglement_schedule(
            forged, mapped, arch, model, ports_per_qpu=ports
        )
        assert (
            "makespan is 30.0, shorter than the 34.0 one block holds its host's port for"
            in problems
        )
    if case == "root_work":
        forged = replace(summary, makespan=53.0)
        assert audit_entanglement_schedule(
            forged, mapped, arch, model, ports_per_qpu=ports
        ) == (
            "makespan is 53.0, but a contended host hold and its root "
            "dependencies need at least 54.0",
        )


@pytest.mark.parametrize(
    ("receiver", "inside_hold", "epr", "host_ports", "host_busy", "host_peak"),
    [
        (False, True, 10.0, 2, 35.0, 2),
        (False, True, 10.0, 4, 35.0, 2),
        (True, True, 10.0, 4, 37.0, 2),
        (False, True, 0.0, 2, 5.0, 1),
        (True, True, 0.0, 2, 7.0, 2),
        (False, False, 10.0, 2, 24.0, 1),
        (True, False, 10.0, 2, 23.0, 1),
    ],
)
def test_audit_checks_port_peak_inside_a_dependent_host_hold(
    receiver: bool,
    inside_hold: bool,
    epr: float,
    host_ports: int,
    host_busy: float,
    host_peak: int,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3, compute_qubits_per_qpu=4, comm_qubits_per_qpu=4, link_capacity=2
    )
    model = LatencyModel(
        oneq=1.0, twoq=1.0, epr_gen=epr, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    ports = (host_ports, 2, 2)
    opening, intermediate, closing, independent = arch.block_of_qpu(0).compute
    root = arch.block_of_qpu(1).compute[0]
    other = arch.block_of_qpu(2).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 1)
    measured = mapped.clbits[0]
    mapped.cx(root, opening)
    if receiver:
        if not inside_hold:
            mapped.cx(root, closing)
        mapped.measure(opening if inside_hold else closing, measured)
        with mapped.if_test((measured, True)):
            mapped.x(other)
        mapped.cx(other, intermediate)
        if inside_hold:
            mapped.cx(intermediate, closing)
            mapped.cx(root, closing)
    else:
        mapped.cx(opening, intermediate)
        if inside_hold:
            mapped.cx(intermediate, other)
        mapped.cx(intermediate, closing)
        mapped.cx(root, closing)
        if not inside_hold:
            mapped.cx(closing, intermediate)
            mapped.cx(intermediate, other)
    # The unrelated critical path makes one port appear sufficient by volume.
    for _ in range(45):
        mapped.x(independent)

    summary = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=ports)
    assert summary.makespan == 45.0
    assert summary.port_busy_time[0] == host_busy
    assert summary.peak_ports_in_use[0] == host_peak
    assert (
        audit_entanglement_schedule(summary, mapped, arch, model, ports_per_qpu=ports)
        == ()
    )
    if host_peak == 2:
        forged = replace(summary, peak_ports_in_use=(1, *summary.peak_ports_in_use[1:]))
        assert (
            "QPU 0 reports a port peak of 1, but dependent reservations need at least 2 ports at once"
            in audit_entanglement_schedule(
                forged, mapped, arch, model, ports_per_qpu=ports
            )
        )


@pytest.mark.parametrize(("receiver", "host_busy"), [(False, 63.0), (True, 68.0)])
def test_audit_counts_both_host_copies_containing_one_reservation(
    receiver: bool, host_busy: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3, compute_qubits_per_qpu=6, comm_qubits_per_qpu=4, link_capacity=2
    )
    model = LatencyModel(
        oneq=1.0, twoq=1.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    ports = (4, 2, 2)
    left, right, common, left_end, right_end, independent = arch.block_of_qpu(0).compute
    left_root, right_root, *_ = arch.block_of_qpu(1).compute
    other = arch.block_of_qpu(2).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 1)
    measured = mapped.clbits[0]
    mapped.cx(left_root, left)
    mapped.cx(right_root, right)
    mapped.cx(left, common)
    mapped.cx(right, common)
    if receiver:
        mapped.measure(common, measured)
        with mapped.if_test((measured, True)):
            mapped.x(other)
        mapped.cx(other, common)
    else:
        mapped.cx(common, other)
    mapped.cx(common, left_end)
    mapped.cx(common, right_end)
    mapped.cx(left_root, left_end)
    mapped.cx(right_root, right_end)
    for _ in range(75):
        mapped.x(independent)

    summary = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=ports)
    assert summary.makespan == 75.0
    assert summary.port_busy_time[0] == host_busy
    assert summary.peak_ports_in_use[0] == 3
    assert (
        audit_entanglement_schedule(summary, mapped, arch, model, ports_per_qpu=ports)
        == ()
    )
    forged = replace(summary, peak_ports_in_use=(2, *summary.peak_ports_in_use[1:]))
    assert (
        "QPU 0 reports a port peak of 2, but dependent reservations need at least 3 ports at once"
        in audit_entanglement_schedule(forged, mapped, arch, model, ports_per_qpu=ports)
    )


@pytest.mark.parametrize(
    ("host_ports", "makespan", "host_busy"), [(3, 40.0, 102.0), (4, 30.0, 82.0)]
)
def test_audit_counts_ports_pinned_by_both_host_copies(
    host_ports: int, makespan: float, host_busy: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=3, compute_qubits_per_qpu=8, comm_qubits_per_qpu=4, link_capacity=2
    )
    ports = (host_ports, 3, 2)
    model = LatencyModel(
        oneq=1.0, twoq=1.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    left, right, join, first_target, second_target, left_end, right_end, _ = (
        arch.block_of_qpu(0).compute
    )
    left_root, right_root, first_source, *_ = arch.block_of_qpu(1).compute
    second_source = arch.block_of_qpu(2).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 3)
    measured, first_bit, second_bit = mapped.clbits
    mapped.cx(left_root, left)
    mapped.cx(right_root, right)
    mapped.cx(left, join)
    mapped.cx(right, join)
    mapped.measure(join, measured)
    mapped.store(first_bit, measured)
    mapped.store(second_bit, measured)
    with mapped.if_test((first_bit, True)):
        mapped.x(first_source)
    with mapped.if_test((second_bit, True)):
        mapped.x(second_source)
    mapped.cx(first_source, first_target)
    mapped.x(first_source)
    mapped.cx(second_source, second_target)
    mapped.cx(first_target, left_end)
    mapped.cx(second_target, left_end)
    mapped.cx(left_end, right_end)
    mapped.cx(left_root, left_end)
    mapped.cx(right_root, right_end)

    summary = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=ports)
    assert summary.makespan == makespan
    assert summary.port_busy_time[0] == host_busy
    assert summary.peak_ports_in_use[0] == host_ports
    assert (
        audit_entanglement_schedule(summary, mapped, arch, model, ports_per_qpu=ports)
        == ()
    )
    if host_ports == 3:
        # The two copies leave one port for both 11-tick reservations.
        # Each copy needs 10 ticks of setup, both endpoint gates and both
        # serialized reservations. The total volume is at least 2*34 + 22.
        forged = replace(summary, port_busy_time=(89.0, *summary.port_busy_time[1:]))
        assert (
            "QPU 0 accrues 89.0 port-busy time, the plan needs at least 90.0 "
            "including holds through reservations within multiple host holds"
        ) in audit_entanglement_schedule(
            forged, mapped, arch, model, ports_per_qpu=ports
        )
        forged = replace(
            summary, makespan=33.0, port_busy_time=(95.0, *summary.port_busy_time[1:])
        )
        assert (
            "makespan is 33.0, shorter than the 34.0 one block holds its host's port for"
            in audit_entanglement_schedule(
                forged, mapped, arch, model, ports_per_qpu=ports
            )
        )


@pytest.mark.parametrize(
    ("host_ports", "makespan", "host_busy"), [(3, 39.0, 97.0), (4, 30.0, 79.0)]
)
def test_audit_counts_source_windows_between_two_live_copies(
    host_ports: int, makespan: float, host_busy: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=4, compute_qubits_per_qpu=8, comm_qubits_per_qpu=4, link_capacity=2
    )
    ports = (host_ports, 2, 2, 2)
    model = LatencyModel(
        oneq=1.0, twoq=1.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    (
        left,
        right,
        opening_join,
        first_source,
        second_source,
        closing_join,
        left_end,
        right_end,
    ) = arch.block_of_qpu(0).compute
    left_root, right_root, *_ = arch.block_of_qpu(1).compute
    first_target = arch.block_of_qpu(2).compute[0]
    second_target = arch.block_of_qpu(3).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(left_root, left)
    mapped.cx(right_root, right)
    mapped.cx(left, opening_join)
    mapped.cx(right, opening_join)
    mapped.cx(opening_join, first_source)
    mapped.cx(opening_join, second_source)
    mapped.cx(first_source, first_target)
    mapped.cx(second_source, second_target)
    mapped.cx(first_source, closing_join)
    mapped.cx(second_source, closing_join)
    mapped.cx(closing_join, left_end)
    mapped.cx(closing_join, right_end)
    mapped.cx(left_root, left_end)
    mapped.cx(right_root, right_end)

    summary = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=ports)
    assert summary.makespan == makespan
    assert summary.port_busy_time[0] == host_busy
    assert summary.peak_ports_in_use[0] == host_ports
    assert (
        audit_entanglement_schedule(summary, mapped, arch, model, ports_per_qpu=ports)
        == ()
    )
    if host_ports == 3:
        forged = replace(summary, port_busy_time=(83.0, *summary.port_busy_time[1:]))
        assert (
            "QPU 0 accrues 83.0 port-busy time, the plan needs at least 84.0 "
            "including holds through reservations within multiple host holds"
        ) in audit_entanglement_schedule(
            forged, mapped, arch, model, ports_per_qpu=ports
        )


@pytest.mark.parametrize(
    ("capacity", "makespan", "host_busy"), [(4, 410.0, 1526.0), (5, 310.0, 1226.0)]
)
def test_audit_counts_a_shared_reservation_when_another_copy_joins(
    capacity: int, makespan: float, host_busy: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=5, compute_qubits_per_qpu=13, comm_qubits_per_qpu=4, link_capacity=3
    )
    ports = (capacity, 3, 1, 1, 1)
    model = LatencyModel(
        oneq=1.0, twoq=1.0, epr_gen=100.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    (
        left,
        right,
        third,
        opening_join,
        first,
        second,
        last,
        ending_join,
        third_end,
        left_end,
        right_end,
        *_,
    ) = arch.block_of_qpu(0).compute
    left_root, right_root, third_root, *_ = arch.block_of_qpu(1).compute
    first_target, second_target, last_target = (
        arch.block_of_qpu(qpu).compute[0] for qpu in (2, 3, 4)
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(left_root, left)
    mapped.cx(right_root, right)
    mapped.cx(third_root, third)
    mapped.cx(left, opening_join)
    mapped.cx(right, opening_join)
    mapped.cx(opening_join, first)
    mapped.cx(opening_join, second)
    mapped.cx(opening_join, last)
    mapped.cx(third, last)
    mapped.cx(first, first_target)
    mapped.cx(second, second_target)
    mapped.cx(last, last_target)
    mapped.cx(last, third_end)
    mapped.cx(third_root, third_end)
    mapped.cx(first, ending_join)
    mapped.cx(second, ending_join)
    mapped.cx(last, ending_join)
    mapped.cx(ending_join, left_end)
    mapped.cx(ending_join, right_end)
    mapped.cx(left_root, left_end)
    mapped.cx(right_root, right_end)

    summary = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=ports)
    assert summary.makespan == makespan
    assert summary.port_busy_time[0] == host_busy
    assert summary.peak_ports_in_use[0] == capacity
    assert (
        audit_entanglement_schedule(summary, mapped, arch, model, ports_per_qpu=ports)
        == ()
    )
    if capacity == 4:
        # Two copies enclose all three outward setups. The third copy is
        # proved active during only the last setup. Two remaining ports
        # must cover three 100-tick setups, so both shared holds last at
        # least 302 ticks. Add the third hold's 102 ticks and 300 of setup.
        forged = replace(summary, port_busy_time=(1005.0, *summary.port_busy_time[1:]))
        assert (
            "QPU 0 accrues 1005.0 port-busy time, the plan needs at least 1006.0 "
            "including holds through reservations within multiple host holds"
        ) in audit_entanglement_schedule(
            forged, mapped, arch, model, ports_per_qpu=ports
        )


@pytest.mark.parametrize(
    ("role", "capacity", "makespan", "host_busy", "minimum_busy"),
    [
        ("source", 5, 413.0, 1942.0, 1308.0),
        ("source", 6, 313.0, 1542.0, None),
        ("receiver", 5, 417.0, 1961.0, 1317.0),
        ("receiver", 6, 316.0, 1557.0, None),
        ("mixed", 5, 417.0, 1960.0, 1314.0),
        ("mixed", 6, 316.0, 1556.0, None),
    ],
)
def test_audit_counts_incompatible_port_windows_with_distinct_holders(
    role: str,
    capacity: int,
    makespan: float,
    host_busy: float,
    minimum_busy: float | None,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=5, compute_qubits_per_qpu=15, comm_qubits_per_qpu=5, link_capacity=4
    )
    ports = (capacity, 4, 1, 1, 1)
    model = LatencyModel(
        oneq=1.0, twoq=1.0, epr_gen=100.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    (
        left,
        right,
        third,
        fourth,
        join,
        first,
        last,
        second,
        end,
        third_end,
        fourth_end,
        left_end,
        right_end,
        *_,
    ) = arch.block_of_qpu(0).compute
    left_root, right_root, third_root, fourth_root, *_ = arch.block_of_qpu(1).compute
    first_target, second_target, last_target = (
        arch.block_of_qpu(qpu).compute[0] for qpu in (2, 3, 4)
    )
    mapped = QuantumCircuit(arch.n_phys, 3)
    for root, target in (
        (left_root, left),
        (right_root, right),
        (third_root, third),
        (fourth_root, fourth),
        (left, join),
        (right, join),
        (join, first),
        (join, last),
        (join, second),
        (third, first),
        (third, last),
        (fourth, second),
        (fourth, last),
    ):
        mapped.cx(root, target)
    for index, (local, peer) in enumerate(
        ((first, first_target), (second, second_target), (last, last_target))
    ):
        if role == "source" or (role == "mixed" and index == 2):
            mapped.cx(local, peer)
        else:
            bit = mapped.clbits[index]
            mapped.measure(local, bit)
            with mapped.if_test((bit, True)):
                mapped.x(peer)
            mapped.cx(peer, local)
            mapped.x(peer)
    for root, target in (
        (first, third_end),
        (last, third_end),
        (third_root, third_end),
        (second, fourth_end),
        (last, fourth_end),
        (fourth_root, fourth_end),
        (first, end),
        (last, end),
        (second, end),
        (end, left_end),
        (end, right_end),
        (left_root, left_end),
        (right_root, right_end),
    ):
        mapped.cx(root, target)

    summary = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=ports)
    assert summary.makespan == makespan
    assert summary.port_busy_time[0] == host_busy
    assert summary.peak_ports_in_use[0] == capacity
    assert (
        audit_entanglement_schedule(summary, mapped, arch, model, ports_per_qpu=ports)
        == ()
    )
    if minimum_busy is not None:
        # Two windows together would need four pinned copies and two
        # additional ports. The two copies common to all three windows
        # must hold through their serial work and both endpoint gates.
        forged = replace(
            summary, port_busy_time=(minimum_busy - 1, *summary.port_busy_time[1:])
        )
        assert (
            f"QPU 0 accrues {minimum_busy - 1} port-busy time, "
            f"the plan needs at least {minimum_busy} "
            "including holds through reservations within multiple host holds"
        ) in audit_entanglement_schedule(
            forged, mapped, arch, model, ports_per_qpu=ports
        )


def test_receiving_copy_keeps_its_port_while_enclosing_a_source_window() -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=4, compute_qubits_per_qpu=8, comm_qubits_per_qpu=4, link_capacity=2
    )
    ports = (4, 2, 1, 1)
    model = LatencyModel(
        oneq=1.0, twoq=1.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    left, right, join, receive_first, receive_last, left_end, right_end, _ = (
        arch.block_of_qpu(0).compute
    )
    left_root, right_root, *_ = arch.block_of_qpu(1).compute
    receiver_root = arch.block_of_qpu(2).compute[0]
    last_target = arch.block_of_qpu(3).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.cx(left_root, left)
    mapped.cx(right_root, right)
    mapped.cx(left, join)
    mapped.cx(right, join)
    bit = mapped.clbits[0]
    mapped.measure(join, bit)
    with mapped.if_test((bit, True)):
        mapped.x(receiver_root)
    mapped.cx(receiver_root, receive_first)
    mapped.cx(receive_first, last_target)
    mapped.cx(receive_first, receive_last)
    mapped.cx(receiver_root, receive_last)
    mapped.cx(receive_last, left_end)
    mapped.cx(receive_last, right_end)
    mapped.cx(left_root, left_end)
    mapped.cx(right_root, right_end)

    summary = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=ports)
    # The inbound copy holds its port from 15 to 39. The outgoing
    # reservation from 26 to 36 uses the fourth port beside that copy
    # and the two outer copies, which hold from 0 to 41 and 42.
    assert summary.makespan == 42.0
    assert summary.port_busy_time[0] == 117.0
    assert summary.peak_ports_in_use[0] == 4
    assert (
        audit_entanglement_schedule(summary, mapped, arch, model, ports_per_qpu=ports)
        == ()
    )


def test_held_copy_leaves_ports_on_other_qpus_available() -> None:
    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=4, compute_qubits_per_qpu=4, comm_qubits_per_qpu=3, link_capacity=2
    )
    model = LatencyModel(
        oneq=1.0, twoq=1.0, epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=10.0
    )
    ports = (3, 1, 2, 3)
    first, last, *_ = arch.block_of_qpu(0).compute
    root = arch.block_of_qpu(1).compute[0]
    first_source, second_source, *_ = arch.block_of_qpu(2).compute
    first_target, second_target, *_ = arch.block_of_qpu(3).compute
    mapped = QuantumCircuit(arch.n_phys, 3)
    measured, left, right = mapped.clbits
    mapped.cx(root, first)
    mapped.measure(first, measured)
    for source in (first_source, second_source):
        with mapped.if_test((measured, True)):
            mapped.x(source)
    mapped.cx(first_source, first_target)
    mapped.cx(second_source, second_target)
    mapped.measure(first_source, left)
    mapped.measure(second_source, right)
    for condition in (left, right):
        with mapped.if_test((condition, True)):
            mapped.x(last)
    mapped.cx(root, last)

    summary = estimate_entanglement_schedule(mapped, arch, model, ports_per_qpu=ports)
    assert summary.makespan == 28.0
    assert summary.port_busy_time == (28.0, 10.0, 20.0, 22.0)
    assert (
        audit_entanglement_schedule(summary, mapped, arch, model, ports_per_qpu=ports)
        == ()
    )


def test_audit_bounds_makespan_for_mixed_source_and_host_port_holds() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, comm_qubits_per_qpu=2, link_capacity=2)
    model = LatencyModel(
        twoq=0.0, epr_gen=100.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    first, second, third = arch.block_of_qpu(0).compute
    mapped.cx(arch.block_of_qpu(1).compute[0], first)
    mapped.cx(arch.block_of_qpu(2).compute[0], second)
    mapped.cx(third, arch.block_of_qpu(3).compute[0])

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 200.0
    assert summary.peak_ports_in_use == (2, 1, 1, 1)
    assert summary.port_busy_time == (300.0, 100.0, 100.0, 100.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    # Each link has one transfer, and peak times makespan still allows all
    # 300 units of port-busy time. One port must serve at least two holds.
    forged = replace(summary, makespan=150.0)
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert len(problems) == 1
    assert "QPU 0 needs at least 200.0 for its port holds on 2 ports" in problems[0]


def test_audit_allows_legacy_subnormal_rounding_in_mixed_port_holds() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    tick = ulp(0.0)
    arch = _arch(n_qpus=6, compute_qubits_per_qpu=5, comm_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=2 * tick,
        twoq=0.0,
        epr_gen=tick,
        epr_success_prob=0.8,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    hub = arch.block_of_qpu(0).compute
    leaves = [arch.block_of_qpu(qpu).compute[0] for qpu in range(1, 6)]
    mapped.x(hub[0])
    for root, target in zip(leaves[:4], hub[:4]):
        mapped.cx(root, target)
    mapped.cx(hub[4], leaves[4])

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 4 * tick
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    # Earlier clocks rounded each transfer to one tick. The first host
    # hold took two ticks while waiting for its local operand.
    legacy = replace(
        summary,
        makespan=3 * tick,
        entanglement_time=5 * tick,
        port_busy_time=(6 * tick,) + (tick,) * 5,
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


def test_audit_bounds_rounding_of_large_link_and_gate_totals() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(async_classical=False)
    model = LatencyModel(
        twoq=1e16, epr_gen=1e16, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, arch.block_of_qpu(1).compute[0])
    summary = estimate_entanglement_schedule(qc, arch, model)
    forged = replace(
        summary,
        entanglement_time=summary.entanglement_time + 5e6,
        link_busy_time=(((0, 1), 1e16 - 5e6),),
        qpu_busy_time=(0.0, 1e16 + 5e6),
    )
    problems = audit_entanglement_schedule(forged, qc, arch, model)
    assert any("per-link busy times sum to" in problem for problem in problems)
    assert any("plan's blocks put" in problem for problem in problems)
    assert any("gates take" in problem for problem in problems)


@pytest.mark.parametrize("dependency", ["barrier", "classical"])
def test_audit_checks_local_dependency_chains_between_qpus(dependency: str) -> None:
    from dataclasses import replace

    from qiskit.circuit import Barrier

    from quport.schedule import audit_entanglement_schedule

    arch = _arch()
    model = LatencyModel(oneq=1.0)
    target = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys, 2)
    for _ in range(3):
        mapped.x(0)
    if dependency == "barrier":
        mapped.append(Barrier(0), [], [])
        mapped.x(target)
        expected = 4.0
    else:
        mapped.measure(0, 0)
        mapped.store(mapped.clbits[1], mapped.clbits[0])
        with mapped.if_test((mapped.clbits[1], 1)):
            mapped.x(target)
        expected = 5.0

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == expected
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(summary, makespan=expected - 1.0)
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any("along a gate dependency chain" in problem for problem in problems)


@pytest.mark.parametrize(("comm_ports", "link_capacity"), [(2, 1), (0, 1), (2, 0)])
def test_audit_checks_classical_dependencies_between_remote_gates(
    comm_ports: int, link_capacity: int
) -> None:
    from dataclasses import replace

    from quport.schedule import UNSCHEDULABLE_PENALTY, audit_entanglement_schedule

    arch = _arch(
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=comm_ports,
        link_capacity=link_capacity,
    )
    model = LatencyModel(
        oneq=0.0, twoq=10.0, epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    left, next_left = arch.block_of_qpu(0).compute
    right, next_right = arch.block_of_qpu(1).compute
    mapped = QuantumCircuit(arch.n_phys, 2)
    with mapped.for_loop(range(1)):
        mapped.cx(left, right)
        mapped.measure(right, 0)
    mapped.store(mapped.clbits[1], mapped.clbits[0])
    with mapped.if_test((mapped.clbits[1], 1)):
        mapped.cx(next_left, next_right)

    schedulable = comm_ports > 0 and link_capacity > 0
    duration = model.twoq if schedulable else UNSCHEDULABLE_PENALTY
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 2 * duration
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    # The two gates use disjoint quantum operands, and with two ports the
    # host's total time alone allows the gates to appear simultaneous.
    forged = replace(
        summary,
        makespan=duration,
        port_busy_time=(2 * model.twoq, 0.0) if schedulable else (0.0, 0.0),
    )
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert len(problems) == 1
    assert "along a gate dependency chain" in problems[0]


def test_audit_follows_dependencies_through_a_remote_cat_gate() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch()
    model = LatencyModel(
        oneq=100.0, twoq=10.0, epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    root = arch.block_of_qpu(0).compute[0]
    target = arch.block_of_qpu(1).compute[0]
    serial = QuantumCircuit(arch.n_phys)
    serial.x(root)
    serial.cx(root, target)
    serial.x(target)
    summary = estimate_entanglement_schedule(serial, arch, model)
    assert summary.makespan == 210.0

    forged = replace(summary, makespan=110.0)
    assert audit_entanglement_schedule(summary, serial, arch, model) == ()
    problems = audit_entanglement_schedule(forged, serial, arch, model)
    assert any("along a gate dependency chain" in problem for problem in problems)

    large = replace(model, oneq=1e308)
    with pytest.raises(ValueError, match="makespan must be finite"):
        estimate_entanglement_schedule(serial, arch, large)
    clipped = replace(
        summary,
        makespan=1e308,
        peak_ports_in_use=(0, 0),
        port_busy_time=(0.0, 0.0),
        qpu_busy_time=(1e308, 1e308),
    )
    problems = audit_entanglement_schedule(clipped, serial, arch, large)
    assert any("exceeds finite makespan range" in problem for problem in problems)

    overlap = QuantumCircuit(arch.n_phys)
    overlap.h(target)
    overlap.cx(root, target)
    overlap.z(root)
    overlap.cx(root, target)
    summary = estimate_entanglement_schedule(overlap, arch, model)
    assert summary.makespan == 120.0
    assert audit_entanglement_schedule(summary, overlap, arch, model) == ()


@pytest.mark.parametrize(("protocol", "expected"), [("cat", 40.0), ("teleport", 50.0)])
def test_audit_follows_dependencies_through_communication_phases(
    protocol: str, expected: float
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=2 if protocol == "cat" else 3,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=2,
    )
    model = LatencyModel(
        twoq=10.0, swap=10.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    operands = [block.compute[0] for block in arch.all_blocks()]
    if protocol == "cat":
        left, right = operands
        # The second cat setup waits for its root's first gate.
        mapped.cx(left, right)
        mapped.cx(right, left)
    else:
        left, middle, right = operands
        # The second setup overlaps the first gate and return, but the
        # second gate must wait until the middle qubit returns.
        mapped.swap(left, middle)
        mapped.swap(middle, right)

    plan = aggregate_remote_operations(mapped, arch)
    assert [block.protocol for block in plan.blocks] == [protocol, protocol]
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert summary.makespan == expected
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()

    forged = replace(summary, makespan=expected - 10.0)
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert len(problems) == 1
    assert f"below the {expected} of work along a gate dependency chain" in problems[0]


def test_audit_allows_legacy_subnormal_rounding_in_communication_phases() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    tick = ulp(0.0)
    arch = _arch(n_qpus=4, compute_qubits_per_qpu=1, comm_qubits_per_qpu=2)
    model = LatencyModel(
        twoq=0.0,
        epr_gen=tick,
        epr_success_prob=0.8,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    operands = [block.compute[0] for block in arch.all_blocks()]
    for root, next_root in zip(operands, operands[1:]):
        mapped.cx(root, next_root)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == summary.entanglement_time == 4 * tick
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    # Earlier clocks rounded each transfer to one tick before adding it.
    legacy = replace(summary, makespan=3 * tick, entanglement_time=3 * tick)
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


def test_audit_checks_the_full_time_a_teleported_root_is_unavailable() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(comm_qubits_per_qpu=4, link_capacity=4, async_classical=False)
    model = LatencyModel(
        swap=3.0, epr_gen=10.0, classical_rtt=5.0, remote_gate_overhead=4.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    partner = arch.block_of_qpu(1).compute[0]
    for _ in range(3):
        mapped.swap(0, partner)
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 111.0
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(summary, makespan=100.0, peak_ports_in_use=(2, 2))
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any("teleport returns" in problem for problem in problems)


def test_audit_counts_the_gates_a_portless_plan_leaves_unserved():
    """With no ports both remote gates go unserved, and are charged the penalty."""
    import dataclasses

    from quport.schedule import audit_entanglement_schedule

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    model = LatencyModel()
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    mapped.cx(1, 3)
    plan = aggregate_remote_operations(mapped, arch)
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    forged = dataclasses.replace(summary, unschedulable_gates=0, makespan=0.0)

    assert summary.unschedulable_gates == plan.unschedulable_gates == 2
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    assert any(
        "leaves 2 unserved" in problem
        for problem in audit_entanglement_schedule(forged, mapped, arch, model)
    )


def test_audit_rebuilds_the_plan_it_is_not_given():
    """Without ``plan`` the audit checks the one the estimator builds itself."""
    import dataclasses

    from quport.schedule import audit_entanglement_schedule

    summary, mapped, arch, model, _plan = _scheduled_case()
    broken = dataclasses.replace(summary, blocks=summary.blocks + 1)

    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    assert any(
        "the plan has" in problem
        for problem in audit_entanglement_schedule(broken, mapped, arch, model)
    )


def test_widening_a_resource_never_lengthens_one_fixed_plan():
    """Monotonicity is a property of the estimator, so it is checked directly.

    More ports and more link channels can only let an acquire return earlier, so
    every event time can only move earlier. A schedule that got *longer* when a
    resource was widened would mean the pools are not doing what they claim.
    """
    import dataclasses as dc

    from quport.aggregation import aggregate_remote_operations
    from quport.compiler import compile_distributed
    from quport.pipeline import random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        inter_topology="ring",
        optimization_level=0,
    )
    arch = MultiQPUArchitecture(cfg)
    model = LatencyModel()
    qc = random_benchmark_circuit(n_logical=9, depth=10, seed=0)
    res = compile_distributed(qc, cfg, model, seed=0, strategy="tpccap_sa")
    mapped = res.physical_circuit
    plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=1)

    previous = None
    for budget in (1, 2, 4, 8):
        makespan = estimate_entanglement_schedule(
            mapped, arch, model, plan=plan, ports_per_qpu=budget
        ).makespan
        if previous is not None:
            assert makespan <= previous + 1e-9
        previous = makespan

    previous = None
    for link_capacity in (1, 2, 4):
        wider = MultiQPUArchitecture(dc.replace(cfg, link_capacity=link_capacity))
        makespan = estimate_entanglement_schedule(
            mapped, wider, model, plan=plan, ports_per_qpu=1
        ).makespan
        if previous is not None:
            assert makespan <= previous + 1e-9
        previous = makespan


def test_slower_or_less_reliable_entanglement_never_shortens_a_schedule():
    from quport.aggregation import aggregate_remote_operations
    from quport.compiler import compile_distributed
    from quport.pipeline import random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=2,
        inter_topology="ring",
        optimization_level=0,
    )
    arch = MultiQPUArchitecture(cfg)
    qc = random_benchmark_circuit(n_logical=9, depth=10, seed=0)
    res = compile_distributed(qc, cfg, LatencyModel(), seed=0, strategy="tpccap_sa")
    mapped = res.physical_circuit
    plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=2)

    previous = None
    for epr_gen in (50.0, 200.0, 800.0):
        makespan = estimate_entanglement_schedule(
            mapped, arch, LatencyModel(epr_gen=epr_gen), plan=plan
        ).makespan
        if previous is not None:
            assert makespan >= previous - 1e-9
        previous = makespan

    previous = None
    for prob in (1.0, 0.5, 0.25):
        makespan = estimate_entanglement_schedule(
            mapped, arch, LatencyModel(epr_success_prob=prob), plan=plan
        ).makespan
        if previous is not None:
            assert makespan >= previous - 1e-9
        previous = makespan


@pytest.mark.parametrize("controls", [2, 3])
@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
@pytest.mark.parametrize(("transfer", "gate_time"), [(0, 0), (0, 10), (1, 0), (10, 10)])
def test_audit_requires_overlapping_host_ports_for_a_wide_gate(
    controls: int, unit: float, transfer: int, gate_time: int
) -> None:
    from dataclasses import replace

    from qiskit.circuit.library import C3XGate, CCXGate

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=controls + 2, comm_qubits_per_qpu=controls, async_classical=False
    )
    wires = [block.compute[0] for block in arch.all_blocks()]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(CCXGate() if controls == 2 else C3XGate(), wires[: controls + 1])
    mapped.x(wires[-1])
    model = LatencyModel(
        oneq=300 * unit,
        twoq=gate_time * unit,
        epr_gen=transfer * unit,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 300 * unit
    assert summary.port_busy_time[0] == controls * (2 * transfer + gate_time) * unit
    assert summary.peak_ports_in_use[0] == (controls if transfer or gate_time else 0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if transfer or gate_time:
        # The unrelated X gives the report room for all busy time on fewer
        # ports, but every teleported operand is already at the host together.
        shortage = controls - 1
        forged = replace(
            summary, peak_ports_in_use=(shortage, *summary.peak_ports_in_use[1:])
        )
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"QPU 0 reports a port peak of {shortage}, but remote gate 0 "
            f"needs at least {controls} host ports at once",
        )


@pytest.mark.parametrize("protocol", ["cat", "teleport"])
@pytest.mark.parametrize("pinned", [1, 2])
@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
@pytest.mark.parametrize("shared_target", [False, True])
def test_audit_counts_holds_spanning_a_gate_on_the_same_host_wire(
    protocol: str, pinned: int, unit: float, shared_target: bool
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=pinned + 3, comm_qubits_per_qpu=pinned + 1, async_classical=False
    )
    host, independent, _ = arch.block_of_qpu(0).compute
    roots = [arch.block_of_qpu(qpu).compute[0] for qpu in range(1, pinned + 1)]
    newcomer = arch.block_of_qpu(pinned + 1).compute[0]
    padding = arch.block_of_qpu(pinned + 2).compute[0]
    model = LatencyModel(
        oneq=300 * unit,
        twoq=10 * unit,
        swap=10 * unit,
        epr_gen=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )

    mapped = QuantumCircuit(arch.n_phys)
    for root in roots:
        mapped.cx(root, host)
    mapped.x(newcomer)
    gate_index = len(mapped.data)
    target = host if shared_target else independent
    if protocol == "cat":
        mapped.cx(newcomer, target)
    else:
        mapped.swap(target, newcomer)
    for root in roots:
        mapped.cx(root, host)
    mapped.x(padding)
    mapped.x(padding)

    # When the newcomer uses the other host wire, the original holds can
    # all finish before its gate despite spanning it in instruction order.
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 600 * unit
    assert summary.peak_ports_in_use[0] == pinned + shared_target
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if shared_target:
        forged = replace(
            summary, peak_ports_in_use=(pinned, *summary.peak_ports_in_use[1:])
        )
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"QPU 0 reports a port peak of {pinned}, but remote gate {gate_index} "
            f"needs at least {pinned + 1} host ports at once",
        )


@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
@pytest.mark.parametrize("transfer", [0, 10])
@pytest.mark.parametrize("distinct_copies", [False, True])
def test_audit_counts_distinct_holds_across_wide_gates_host_wires(
    unit: float, transfer: int, distinct_copies: bool
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    holds = 3 if distinct_copies else 2
    arch = _arch(n_qpus=holds + 2, comm_qubits_per_qpu=holds, async_classical=False)
    host_first, host_second, _ = arch.block_of_qpu(0).compute
    roots = [arch.block_of_qpu(qpu).compute[0] for qpu in range(1, holds + 2)]
    first_root = roots[0]
    second_root = roots[1] if distinct_copies else first_root
    newcomer, padding = roots[-2:]
    model = LatencyModel(
        oneq=300 * unit,
        twoq=10 * unit,
        epr_gen=transfer * unit,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )

    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(first_root, host_first)
    mapped.cx(second_root, host_second)
    mapped.x(newcomer)
    gate_index = len(mapped.data)
    mapped.ccx(host_first, newcomer, host_second)
    mapped.cx(first_root, host_first)
    mapped.cx(second_root, host_second)
    mapped.x(padding)
    mapped.x(padding)

    # Each wire keeps a cat copy live through the CCX. The copies may be
    # distinct, or both wires may use a single held copy.
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 600 * unit
    assert summary.peak_ports_in_use[0] == holds
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if distinct_copies:
        forged = replace(summary, peak_ports_in_use=(2, *summary.peak_ports_in_use[1:]))
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"QPU 0 reports a port peak of 2, but remote gate {gate_index} "
            "needs at least 3 host ports at once",
        )


@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
@pytest.mark.parametrize("operation", ["delay", "zero_delay", "x", "swap"])
@pytest.mark.parametrize("shared_wire", [False, True])
def test_audit_counts_holds_spanning_a_local_host_instruction(
    unit: float, operation: str, shared_wire: bool
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, comm_qubits_per_qpu=2, async_classical=False)
    host, auxiliary, disjoint = arch.block_of_qpu(0).compute
    first, second, padding = [arch.block_of_qpu(qpu).compute[0] for qpu in range(1, 4)]
    second_target = host if shared_wire else disjoint
    model = LatencyModel(
        oneq=100 * unit,
        twoq=0.0,
        swap=100 * unit,
        epr_gen=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(first, host)
    mapped.cx(second, second_target)
    local_index = len(mapped.data)
    if operation in ("delay", "zero_delay"):
        mapped.delay(int(operation == "delay"), host)
    elif operation == "x":
        mapped.x(host)
    else:
        mapped.swap(host, auxiliary)
    mapped.cx(first, host)
    mapped.cx(second, second_target)
    for _ in range(4):
        mapped.x(padding)

    # All remote gates and protocol steps are instantaneous. Only a timed
    # operation on their actual host wires can keep these holds open.
    peak = (2 if shared_wire else 1) if operation != "zero_delay" else 0
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 400 * unit
    assert summary.peak_ports_in_use[0] == peak
    assert summary.port_busy_time[0] == peak * 100 * unit
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if peak == 2:
        forged = replace(summary, peak_ports_in_use=(1, *summary.peak_ports_in_use[1:]))
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"QPU 0 reports a port peak of 1, but local instruction {local_index} "
            "overlaps at least 2 host holds",
        )
        forged = replace(
            summary, port_busy_time=(100 * unit, *summary.port_busy_time[1:])
        )
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"QPU 0 accrues {100 * unit} port-busy time, but its holds through "
            f"local instruction {local_index} need at least {200 * unit}",
        )


@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
def test_audit_does_not_add_parallel_local_anchors_of_the_same_hold(
    unit: float,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, comm_qubits_per_qpu=1, async_classical=False)
    first, second, _ = arch.block_of_qpu(0).compute
    root = arch.block_of_qpu(1).compute[0]
    padding = arch.block_of_qpu(2).compute[0]
    model = LatencyModel(
        oneq=100 * unit,
        twoq=0.0,
        epr_gen=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(root, first)
    mapped.cx(root, second)
    mapped.x(first)
    mapped.x(second)
    mapped.cx(root, first)
    mapped.cx(root, second)
    mapped.x(padding)
    mapped.x(padding)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 200 * unit
    assert summary.peak_ports_in_use[0] == 1
    assert summary.port_busy_time[0] == 100 * unit
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    forged = replace(summary, port_busy_time=(50 * unit, *summary.port_busy_time[1:]))
    assert audit_entanglement_schedule(forged, mapped, arch, model) == (
        f"QPU 0 accrues {50 * unit} port-busy time, but its holds through "
        f"local instruction 2 need at least {100 * unit}",
    )


@pytest.mark.parametrize("unit", [1.0, ulp(0.0)])
@pytest.mark.parametrize(
    ("dependency", "busy_time"),
    [
        ("parallel", 200),
        ("same_wire", 400),
        ("zero_bridge", 400),
        ("timed_bridge", 420),
    ],
)
def test_host_holds_cover_serial_local_operations_only_once_per_interval(
    unit: float, dependency: str, busy_time: int
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=4, comm_qubits_per_qpu=2, async_classical=False)
    first, second, _ = arch.block_of_qpu(0).compute
    roots = [arch.block_of_qpu(qpu).compute[0] for qpu in (1, 2)]
    padding = arch.block_of_qpu(3).compute[0]
    model = LatencyModel(
        oneq=100 * unit,
        twoq=0.0,
        swap=10 * unit if dependency == "timed_bridge" else 0.0,
        epr_gen=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    for root in roots:
        mapped.cx(root, first)
        mapped.cx(root, second)
    mapped.delay(1, first)
    if dependency in ("zero_bridge", "timed_bridge"):
        mapped.swap(first, second)
    local_index = len(mapped.data)
    mapped.x(first if dependency == "same_wire" else second)
    for root in roots:
        mapped.cx(root, first)
        mapped.cx(root, second)
    for _ in range(6):
        mapped.x(padding)

    # The local instructions can overlap on independent wires. A SWAP
    # carries the dependency to the other wire, even with zero gate time.
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 600 * unit
    assert summary.peak_ports_in_use[0] == 2
    assert summary.port_busy_time[0] == busy_time * unit
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    if dependency != "parallel":
        forged = replace(
            summary, port_busy_time=(300 * unit, *summary.port_busy_time[1:])
        )
        assert audit_entanglement_schedule(forged, mapped, arch, model) == (
            f"QPU 0 accrues {300 * unit} port-busy time, but its holds through "
            f"serial local instructions ending at {local_index} need at least {busy_time * unit}",
        )


def test_a_wide_gate_the_links_cannot_serve_counts_once() -> None:
    """Blocks are the plan's unit of work; ``unschedulable_gates`` counts gates.

    A three-qubit gate spanning three QPUs is gathered by two teleport blocks.
    With no link capacity neither can run, but that is one gate the schedule
    could not place, and the audit's ``unschedulable <= remote`` check says so.
    """
    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, compute_qubits_per_qpu=1, comm_qubits_per_qpu=2)
    starved = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=3,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=2,
            intra_topology="clique",
            inter_topology="switch",
            link_capacity=0,
        )
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.ccx(0, 3, 6)

    plan = aggregate_remote_operations(mapped, starved)
    assert len(plan.blocks) == 2

    model = LatencyModel()
    summary = estimate_entanglement_schedule(mapped, starved, model, plan=plan)

    assert summary.remote_gates == 1
    assert summary.unschedulable_gates == 1
    assert audit_entanglement_schedule(summary, mapped, starved, model, plan=plan) == ()


def test_unroutable_wide_gate_skips_even_its_reachable_transfers() -> None:
    from dataclasses import replace

    from quport.aggregation import RemoteBlock
    from quport.schedule import UNSCHEDULABLE_PENALTY, audit_entanglement_schedule

    arch = _arch(
        n_qpus=4,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=2,
        inter_topology="degree_d",
        inter_degree=1,
    )
    model = LatencyModel(
        twoq=4.0, epr_gen=10.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.ccx(0, 6, 3)
    plan = aggregate_remote_operations(mapped, arch)
    assert len(plan.blocks) == 2

    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert (summary.blocks, summary.epr_pairs) == (2, 4)
    assert summary.remote_gates == summary.unschedulable_gates == 1
    assert summary.makespan == UNSCHEDULABLE_PENALTY
    assert summary.link_busy_time == ()
    assert summary.entanglement_time == 0.0
    assert summary.peak_ports_in_use == (0, 0, 0, 0)
    assert summary.port_busy_time == (0.0, 0.0, 0.0, 0.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()

    # Older saved summaries include an outward trip to QPU 0 and a return to
    # QPU 2, even though the block gathering QPU 1 could never start.
    legacy = replace(
        summary,
        makespan=UNSCHEDULABLE_PENALTY + 20,
        entanglement_time=20.0,
        peak_ports_in_use=(1, 0, 1, 0),
        port_busy_time=(UNSCHEDULABLE_PENALTY + 20, 0.0, 20.0, 0.0),
        link_busy_time=(((0, 2), 20.0),),
    )
    assert audit_entanglement_schedule(legacy, mapped, arch, model, plan=plan) == ()
    altered = replace(legacy, link_busy_time=(((0, 2), 19.0),))
    assert audit_entanglement_schedule(altered, mapped, arch, model, plan=plan)

    mapped.cx(0, 6)
    shared = replace(
        plan,
        blocks=(
            RemoteBlock("cat", 0, 0, 2, (0, 1), 1),
            RemoteBlock("teleport", 3, 1, 2, (0,), 2),
        ),
        remote_gates=2,
        epr_pairs=3,
        baseline_epr_pairs=5,
        peak_cat_copies=(0, 0, 2, 0),
    )
    following = estimate_entanglement_schedule(mapped, arch, model, plan=shared)
    assert following.remote_gates == 2
    assert following.unschedulable_gates == 1
    assert following.makespan == UNSCHEDULABLE_PENALTY + 14
    assert following.link_busy_time == (((0, 2), 10.0),)
    assert following.port_busy_time == (10.0, 0.0, 14.0, 0.0)
    assert (
        audit_entanglement_schedule(following, mapped, arch, model, plan=shared) == ()
    )


def test_an_infeasible_cat_block_still_charges_every_gate_it_served() -> None:
    """One block, many gates: each gate it cannot serve is one gate lost."""
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=2,
            comm_qubits_per_qpu=1,
            intra_topology="clique",
            inter_topology="switch",
            link_capacity=0,
        )
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)
    mapped.cx(0, 4)

    plan = aggregate_remote_operations(mapped, arch)
    assert len(plan.blocks) == 1
    assert plan.blocks[0].size() == 2

    summary = estimate_entanglement_schedule(mapped, arch, LatencyModel(), plan=plan)
    assert summary.remote_gates == 2
    assert summary.unschedulable_gates == 2


@pytest.mark.parametrize("name", ["swap", "logical_swap"])
def test_a_swap_is_charged_swap_time_not_two_qubit_time(name: str) -> None:
    """SWAP is the one two-qubit gate with its own duration in the model.

    A local swap occupies its QPU for ``LatencyModel.swap``; a cross-QPU swap is
    served by a teleport (neither operand is diagonal) and the gate itself still
    costs swap time on the host that runs it.
    """
    from qiskit.circuit.library import SwapGate

    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
    )

    arch = _arch(compute_qubits_per_qpu=2)
    model = LatencyModel(oneq=1.0, twoq=10.0, swap=30.0)

    swap = SwapGate().copy(name=name)
    local = QuantumCircuit(arch.n_phys)
    local.append(swap, [0, 1])  # both operands on QPU 0
    for estimate in (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
        estimate_entanglement_schedule,
    ):
        assert estimate(local, arch, model).makespan == 30.0

    local.cx(0, 3)  # a remote gate, run against a cat copy on QPU 1

    plan = aggregate_remote_operations(local, arch)
    summary = estimate_entanglement_schedule(local, arch, model, plan=plan)

    assert summary.qpu_busy_time == (30.0, 10.0)
    assert audit_entanglement_schedule(summary, local, arch, model, plan=plan) == ()

    remote = QuantumCircuit(arch.n_phys)
    remote.append(swap, [0, 3])

    remote_plan = aggregate_remote_operations(remote, arch)
    assert [block.protocol for block in remote_plan.blocks] == ["teleport"]

    remote_summary = estimate_entanglement_schedule(
        remote, arch, model, plan=remote_plan
    )
    assert remote_summary.qpu_busy_time == (30.0, 0.0)
    assert (
        audit_entanglement_schedule(
            remote_summary, remote, arch, model, plan=remote_plan
        )
        == ()
    )


@pytest.mark.parametrize(
    "overrides",
    [{"link_capacity": 0}, {"inter_topology": "degree_d", "inter_degree": 0}],
    ids=["no-link-capacity", "no-route"],
)
def test_every_gate_of_an_infeasible_block_pays_the_penalty(
    overrides: dict[str, object],
) -> None:
    """Each unschedulable gate is charged, not each block that would serve it.

    Charging once per block made three lost gates cost one penalty when one
    block would have aggregated them, and three when the plan split them --
    and three again when no port could serve them at all.
    """
    from quport.schedule import UNSCHEDULABLE_PENALTY

    arch = _arch(**overrides)
    qc = QuantumCircuit(arch.n_phys)
    for _ in range(3):
        qc.cx(0, 4)

    plan = aggregate_remote_operations(qc, arch)
    assert len(plan.blocks) == 1
    summary = estimate_entanglement_schedule(qc, arch, LatencyModel(), plan=plan)

    assert summary.unschedulable_gates == 3
    assert summary.makespan >= 3 * UNSCHEDULABLE_PENALTY

    unserved = estimate_entanglement_schedule(qc, arch, LatencyModel(), ports_per_qpu=0)
    assert unserved.makespan == pytest.approx(summary.makespan, rel=1e-6)


@pytest.mark.parametrize("before_barrier", [True, False])
def test_a_barrier_over_a_root_orders_the_gates_its_cat_copy_serves(
    before_barrier: bool,
) -> None:
    """Gates on a cat copy run on the copy's timeline, not the root's.

    A barrier over the root still has to order them against the work on its
    other side, or the makespan drops below the circuit's dependency chain.
    """
    arch = _arch()
    model = LatencyModel(oneq=1.0, twoq=10.0, epr_gen=0.0)
    qc = QuantumCircuit(arch.n_phys)
    if before_barrier:
        for _ in range(100):
            qc.x(4)
        qc.cz(0, 4)  # the copy of qubit 0 serves this on QPU 1 ...
        qc.barrier(0, 1)
        for _ in range(100):
            qc.x(1)  # ... and this must wait for it
        qc.cz(0, 4)
    else:
        qc.cz(0, 4)
        for _ in range(100):
            qc.x(1)
        qc.barrier(0, 1)
        qc.cz(0, 4)  # must wait for the x(1) run before the barrier ...
        for _ in range(100):
            qc.x(4)  # ... and this for it

    plan = aggregate_remote_operations(qc, arch)
    assert len(plan.blocks) == 1, "the copy must stay live across the barrier"
    summary = estimate_entanglement_schedule(qc, arch, model, plan=plan)

    # 100 x-gates, a remote gate (10), then 100 more x-gates on the far side.
    assert summary.makespan >= 210.0


@pytest.mark.parametrize(
    ("wire", "duration", "makespan", "host_busy"),
    [(0, 8, 124.0, 124.0), (1, 8, 100.0, 24.0), (0, 0, 24.0, 24.0)],
)
@pytest.mark.parametrize("use_subclass", [False, True])
def test_a_timed_delay_orders_the_gates_its_cat_copy_serves(
    wire: int, duration: int, makespan: float, host_busy: float, use_subclass: bool
) -> None:
    from dataclasses import replace

    from qiskit.circuit import Delay

    from quport.schedule import audit_entanglement_schedule

    class DelaySubclass(Delay):
        pass

    arch = _arch(compute_qubits_per_qpu=2)
    model = LatencyModel(
        oneq=100.0, twoq=10.0, epr_gen=4.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)
    delay_type = DelaySubclass if use_subclass else Delay
    mapped.append(delay_type(duration), [wire])
    mapped.cx(0, 4)

    plan = aggregate_remote_operations(mapped, arch)
    (block,) = plan.blocks
    assert block.gate_indices == (0, 2)
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert summary.makespan == makespan
    assert summary.port_busy_time == (4.0, host_busy)
    assert summary.qpu_busy_time == (100.0 if duration else 0.0, 20.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()

    if wire == 0 and duration:
        shortened = replace(summary, makespan=104.0, port_busy_time=(4.0, 24.0))
        problems = audit_entanglement_schedule(
            shortened, mapped, arch, model, plan=plan
        )
        assert any("gate dependency chain" in issue for issue in problems)

        missing_hold = replace(summary, port_busy_time=(4.0, 24.0))
        problems = audit_entanglement_schedule(
            missing_hold, mapped, arch, model, plan=plan
        )
        assert any(
            "its blocks hold ports for at least 124.0" in issue for issue in problems
        )


def test_a_huge_comm_budget_measures_the_unconstrained_schedule() -> None:
    """Passing a large budget is the documented way to lift a constraint."""
    import sys

    arch = _arch()
    qc = random_benchmark_circuit(arch.n_phys, 6, 3)
    model = LatencyModel()

    ample = estimate_entanglement_schedule(qc, arch, model, ports_per_qpu=64)
    for budget in (sys.maxsize, 2**64):
        huge = estimate_entanglement_schedule(qc, arch, model, ports_per_qpu=budget)
        assert huge.makespan == ample.makespan

    wide = MultiQPUArchitecture(
        MultiQPUConfig(**{**arch.cfg.__dict__, "link_capacity": sys.maxsize})
    )
    roomy = MultiQPUArchitecture(
        MultiQPUConfig(**{**arch.cfg.__dict__, "link_capacity": 64})
    )
    assert (
        estimate_entanglement_schedule(qc, wide, model).makespan
        == estimate_entanglement_schedule(qc, roomy, model).makespan
    )


def test_a_classical_store_synchronizes_nothing() -> None:
    """A store is a directive with no qubits, not a barrier over the machine."""
    from qiskit.circuit.classical import expr

    from quport.schedule import (
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_parallel_makespan_topology,
    )

    arch = _arch()
    model = LatencyModel(oneq=1.0)
    for with_store in (False, True):
        qc = QuantumCircuit(arch.n_phys, 1)
        for _ in range(50):
            qc.x(0)
        if with_store:
            qc.store(qc.clbits[0], expr.lift(True))
        qc.x(4)  # independent work on the other QPU
        for estimator in (
            estimate_parallel_makespan,
            estimate_parallel_makespan_layered,
            estimate_parallel_makespan_topology,
            estimate_entanglement_schedule,
        ):
            assert estimator(qc, arch, model).makespan == 50.0, estimator.__name__


def test_the_linear_estimator_schedules_classical_variables() -> None:
    """It no longer needs a split, which a circuit with variables cannot make."""
    from qiskit.circuit.classical import expr

    from quport.schedule import estimate_parallel_makespan

    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    flag = qc.add_var("flag", False)
    qc.x(0)
    qc.cx(0, 4)
    qc.store(flag, expr.lift(True))

    summary = estimate_parallel_makespan(qc, arch, LatencyModel())
    assert summary.remote_ops == 1


def test_a_relabelling_inside_one_qpu_leaves_the_makespan_alone() -> None:
    """A wide gate's teleports were served in order of physical index, so
    swapping two qubit labels inside one QPU changed which took the link first."""
    from qiskit import QuantumCircuit

    from quport.aggregation import aggregate_remote_operations
    from quport.architecture import MultiQPUArchitecture
    from quport.config import LatencyModel, MultiQPUConfig
    from quport.schedule import estimate_entanglement_schedule

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=2,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=2,
            inter_topology="ring",
            link_capacity=1,
        )
    )
    spans = []
    for a, b in ((5, 3), (3, 5)):  # QPU 1 holds 3, 4 and 5
        qc = QuantumCircuit(arch.n_phys)
        qc.ccx(0, a, b)
        qc.cx(b, 0)
        plan = aggregate_remote_operations(qc, arch)
        spans.append(
            (
                [block.root_phys for block in plan.blocks],
                estimate_entanglement_schedule(qc, arch, LatencyModel()).makespan,
            )
        )
    assert spans[0][0] == [5, 3, 3] and spans[1][0] == [3, 5, 5]
    assert spans[0][1] == spans[1][1]


@pytest.mark.parametrize("field", ["ports", "link_capacity"])
def test_the_audit_takes_a_budget_beyond_float_range(field: str) -> None:
    """A large budget is the documented way to lift a constraint; one beyond
    float range crashed the audit with OverflowError."""
    from qiskit import QuantumCircuit

    from quport.architecture import MultiQPUArchitecture
    from quport.config import LatencyModel, MultiQPUConfig
    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    huge = 10**400
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        link_capacity=huge if field == "link_capacity" else 1,
    )
    arch = MultiQPUArchitecture(cfg)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 2)
    ports = huge if field == "ports" else None
    summary = estimate_entanglement_schedule(
        qc, arch, LatencyModel(), ports_per_qpu=ports
    )

    assert (
        audit_entanglement_schedule(
            summary, qc, arch, LatencyModel(), ports_per_qpu=ports
        )
        == ()
    )


def test_audit_holds_the_makespan_to_a_cat_copy_serving_its_gates_in_turn():
    """One copy serves 1000 gates one after another while its host's port is
    held, so neither that port's time nor the makespan can be shorter; both
    floors used to count only the entangler and local gates."""
    import dataclasses

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=2)
    model = LatencyModel()
    root = arch.block_of_qpu(0).compute[0]
    partner = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    for _ in range(1000):
        mapped.cz(root, partner)
    plan = aggregate_remote_operations(mapped, arch)
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert len(plan.blocks) == 1
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()

    forged = dataclasses.replace(
        summary,
        makespan=290.0,
        port_busy_time=tuple(min(busy, 290.0) for busy in summary.port_busy_time),
    )
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert any("shorter than" in problem for problem in problems)
    assert any("hold ports for at least" in problem for problem in problems)


def test_entanglement_preserves_small_port_holds_far_out_on_a_timeline():
    """The setup, gate, and release must retain their durations after penalties."""

    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=3, compute_qubits_per_qpu=1, async_classical=False)
    model = LatencyModel(
        oneq=1e-8,
        twoq=1e-7,
        swap=3e-7,
        epr_gen=5e-7,
        classical_rtt=5e-7,
        remote_gate_overhead=5e-7,
    )
    first, second, third = (arch.block_of_qpu(qpu).compute[0] for qpu in range(3))
    mapped = QuantumCircuit(arch.n_phys)
    for _ in range(18):
        mapped.cz(first, third)
    mapped.cx(first, second)
    ports = [1, 1, 0]
    plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=ports)
    summary = estimate_entanglement_schedule(
        mapped, arch, model, plan=plan, ports_per_qpu=ports
    )

    assert summary.unschedulable_gates == 18 and len(plan.blocks) == 1
    assert summary.makespan == 1.8e10 + ulp(1.8e10)
    assert summary.peak_ports_in_use == (1, 1, 0)
    assert summary.port_busy_time == pytest.approx((1.5e-6, 2.1e-6, 0.0))
    assert (
        audit_entanglement_schedule(
            summary, mapped, arch, model, plan=plan, ports_per_qpu=ports
        )
        == ()
    )
    forged = replace(
        summary, port_busy_time=(0.0, 0.0, 0.0), peak_ports_in_use=(0, 0, 0)
    )
    problems = audit_entanglement_schedule(
        forged, mapped, arch, model, plan=plan, ports_per_qpu=ports
    )
    assert sum("hold ports for at least" in problem for problem in problems) == 2


def test_audit_reports_a_raw_summary_manifest() -> None:
    from quport.schedule import audit_entanglement_schedule

    summary, mapped, arch, model, plan = _scheduled_case()

    assert audit_entanglement_schedule(
        summary.to_dict(), mapped, arch, model, plan=plan  # type: ignore[arg-type]
    ) == ("summary must be an EntanglementScheduleSummary",)


def test_audit_takes_a_summary_rebuilt_from_json():
    """A reconstructed summary can be audited and exported again."""
    import dataclasses
    import json

    from quport.schedule import audit_entanglement_schedule

    summary, mapped, arch, model, plan = _scheduled_case()
    payload = summary.to_dict()
    links = json.loads(json.dumps(payload))["link_busy_time"]
    rebuilt = dataclasses.replace(
        summary,
        link_busy_time=tuple((entry["edge"], entry["busy"]) for entry in links),
    )

    assert isinstance(rebuilt.link_busy_time[0][0], list)
    assert audit_entanglement_schedule(rebuilt, mapped, arch, model, plan=plan) == ()
    assert rebuilt.to_dict() == payload


def test_audit_holds_the_makespan_to_the_penalties_on_one_qubit():
    """Two unserved gates on one pair of qubits cost two penalties in turn, but
    the makespan floor counted only gates that stay on one QPU, and a makespan
    of a single penalty passed."""
    import dataclasses

    from quport.schedule import UNSCHEDULABLE_PENALTY, audit_entanglement_schedule

    arch = _arch(comm_qubits_per_qpu=0)
    model = LatencyModel()
    first = arch.block_of_qpu(0).compute[0]
    second = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(first, second)
    mapped.cx(first, second)
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.unschedulable_gates == 2
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = dataclasses.replace(summary, makespan=UNSCHEDULABLE_PENALTY)
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any("serialises on one qubit" in problem for problem in problems)


def test_audit_holds_the_makespan_to_a_partner_serving_many_roots():
    """Each root's copy serves one gate, so no single hold is long, but every
    gate runs on the shared partner in turn."""
    import dataclasses

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=3, comm_qubits_per_qpu=3)
    model = LatencyModel(twoq=1000.0)
    partner = arch.block_of_qpu(1).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    for _ in range(5):
        for root in arch.block_of_qpu(0).compute:
            mapped.h(root)
            mapped.cx(root, partner)
    plan = aggregate_remote_operations(mapped, arch)
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()
    assert summary.makespan >= 15 * 1000.0

    forged = dataclasses.replace(summary, makespan=summary.makespan / 3)
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert any("serialises on one qubit" in problem for problem in problems)


def test_audit_holds_the_makespan_to_a_root_rooting_blocks_in_turn():
    """A root waits for each of its blocks' entanglers, but the per-qubit floor
    counted nothing on roots, so a makespan a tenth of the genuine one passed."""
    import dataclasses

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(compute_qubits_per_qpu=10, comm_qubits_per_qpu=10, link_capacity=10)
    model = LatencyModel()
    root = arch.block_of_qpu(0).compute[0]
    mapped = QuantumCircuit(arch.n_phys)
    for partner in arch.block_of_qpu(1).compute:
        mapped.cx(root, partner)
        mapped.h(root)
    plan = aggregate_remote_operations(mapped, arch)
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert len(plan.blocks) == 10
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()

    forged = dataclasses.replace(summary, makespan=summary.makespan / 9.5)
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert any("entanglers" in problem for problem in problems)


def test_audit_allows_port_time_rounded_past_its_reported_budget():
    """Rounding the makespan first can hide real occupancy on parallel ports."""
    from dataclasses import replace
    from math import inf, nextafter

    from quport.schedule import audit_entanglement_schedule

    large = 2.0**53
    arch = _arch(comm_qubits_per_qpu=3, link_capacity=3, async_classical=False)
    model = LatencyModel(
        oneq=0.0,
        twoq=0.0,
        epr_gen=large,
        classical_rtt=0.0,
        remote_gate_overhead=1.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    for root, partner in zip(
        arch.block_of_qpu(0).compute, arch.block_of_qpu(1).compute
    ):
        mapped.cz(root, partner)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == large
    assert summary.port_busy_time == (3 * large + 4.0, 3 * large + 4.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
    over = replace(
        summary,
        port_busy_time=tuple(nextafter(busy, inf) for busy in summary.port_busy_time),
    )
    problems = audit_entanglement_schedule(over, mapped, arch, model)
    assert any("ports over a" in problem for problem in problems)


def test_audit_follows_work_through_a_barrier_on_an_open_cat_root() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(async_classical=False)
    model = LatencyModel(
        oneq=100.0,
        twoq=0.0,
        epr_gen=0.0,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    root, local, _ = arch.block_of_qpu(0).compute
    first, second, _ = arch.block_of_qpu(1).compute
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(first)
    mapped.cz(root, first)
    mapped.barrier(root, local)
    mapped.h(local)
    mapped.cz(root, second)
    plan = aggregate_remote_operations(mapped, arch)

    assert len(plan.blocks) == 1 and plan.blocks[0].gate_indices == (1, 4)
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert summary.makespan == 200.0
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()
    forged = replace(summary, makespan=100.0)
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert any("gate dependency chain" in problem for problem in problems)


def test_audit_keeps_a_huge_link_capacity_finite_on_a_short_timeline() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(link_capacity=10**400, async_classical=False)
    model = LatencyModel(
        oneq=0.0,
        twoq=0.0,
        epr_gen=1e-320,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cz(0, arch.block_of_qpu(1).compute[0])
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    forged = replace(
        summary, link_busy_time=(((0, 1), 1e100),), entanglement_time=1e100
    )
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any("channels over" in problem for problem in problems)


def test_audit_accepts_a_legacy_summary_with_small_rounding_drift() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(async_classical=False)
    model = LatencyModel(
        oneq=0.1,
        twoq=0.0,
        epr_gen=0.1,
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    for _ in range(6):
        mapped.h(0)
    mapped.cz(0, arch.block_of_qpu(1).compute[0])
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.makespan == 0.7000000000000001
    assert summary.port_busy_time == (0.1, 0.1)

    legacy = replace(summary, makespan=0.7, port_busy_time=(0.7 - 0.6,) * 2)
    assert audit_entanglement_schedule(legacy, mapped, arch, model) == ()


@pytest.mark.parametrize("max_block_gates", [1, 6])
def test_audit_excludes_free_remote_work_from_makespan_tolerance(
    max_block_gates: int,
) -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(async_classical=False)
    host = arch.block_of_qpu(1).compute[0]
    model = LatencyModel(
        oneq=1.0, twoq=0.0, epr_gen=0.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.x(0)
    mapped.x(0)
    for _ in range(6):
        mapped.cx(0, host)
    mapped.x(host)
    mapped.x(host)

    plan = aggregate_remote_operations(mapped, arch, max_block_gates=max_block_gates)
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert summary.blocks == 6 // max_block_gates
    assert summary.unschedulable_gates == 0
    assert summary.makespan == 4.0
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()
    legacy = replace(summary, makespan=summary.makespan - ulp(summary.makespan))
    assert audit_entanglement_schedule(legacy, mapped, arch, model, plan=plan) == ()

    forged = replace(summary, makespan=4.0 - 5 * ulp(4.0))
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert any("gate dependency chain" in problem for problem in problems)

    forged = replace(summary, makespan=2.0 - 5 * ulp(2.0))
    problems = audit_entanglement_schedule(forged, mapped, arch, model, plan=plan)
    assert any("busiest single qubit" in problem for problem in problems)
    assert any("serialises on one qubit" in problem for problem in problems)


def test_audit_excludes_free_remote_gates_from_host_hold_tolerance() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(async_classical=False)
    host = arch.block_of_qpu(1).compute[0]
    model = LatencyModel(
        twoq=0.0, epr_gen=0.0, classical_rtt=1.0, remote_gate_overhead=0.0
    )
    mapped = QuantumCircuit(arch.n_phys)
    for _ in range(6):
        mapped.cx(0, host)

    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.blocks == 1
    assert summary.makespan == 2.0
    assert summary.port_busy_time == (1.0, 2.0)
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()

    short = summary.makespan - 8 * ulp(summary.makespan)
    forged = replace(summary, makespan=short, port_busy_time=(1.0, short))
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any("holds its host's port" in problem for problem in problems)


def test_audit_bounds_clock_rounding_on_a_short_schedule() -> None:
    from dataclasses import replace

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(n_qpus=1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    model = LatencyModel(oneq=2.0**53)
    summary = estimate_entanglement_schedule(mapped, arch, model)
    forged = replace(summary, makespan=summary.makespan * (1.0 - 1e-10))
    problems = audit_entanglement_schedule(forged, mapped, arch, model)
    assert any("busiest single qubit" in problem for problem in problems)


def test_audit_keeps_a_finite_total_when_rounded_link_times_overflow() -> None:
    from sys import float_info

    from quport.schedule import audit_entanglement_schedule

    arch = _arch(
        n_qpus=4, compute_qubits_per_qpu=1, inter_topology="ring", async_classical=False
    )
    model = LatencyModel(
        oneq=0.0,
        twoq=0.0,
        epr_gen=float.fromhex("0x1.9999999999999p+1021"),
        classical_rtt=0.0,
        remote_gate_overhead=0.0,
    )
    mapped = QuantumCircuit(arch.n_phys)
    roots = [arch.block_of_qpu(index).compute[0] for index in range(4)]
    for source, host, repetitions in ((0, 1, 2), (2, 3, 3)):
        for _ in range(repetitions):
            mapped.cz(roots[source], roots[host])
            mapped.h(roots[source])
    summary = estimate_entanglement_schedule(mapped, arch, model)
    assert summary.entanglement_time == float_info.max
    assert sum(busy for _edge, busy in summary.link_busy_time) == float("inf")
    assert audit_entanglement_schedule(summary, mapped, arch, model) == ()
