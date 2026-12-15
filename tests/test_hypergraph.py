# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

pytest.importorskip("qiskit")

from qiskit import QuantumCircuit

from quport.hypergraph import (
    DistributablePacket,
    PacketDecomposition,
    UnpackableGate,
    build_distributable_packets,
    ebit_cost,
    ebit_objective,
    ebit_report,
    ebit_traffic_matrix,
)


def _packet_view(
    decomposition: PacketDecomposition,
) -> list[tuple[int, tuple[int, ...], tuple[int, ...]]]:
    return [
        (packet.root, packet.partners, packet.gate_indices)
        for packet in decomposition.packets
    ]


def test_packet_rejects_a_partner_list_that_disagrees_with_its_gates() -> None:
    with pytest.raises(ValueError, match="partners must list the gate partners"):
        DistributablePacket(0, (1,), (0,), (2,))


@pytest.mark.parametrize("indices", [(), (2, 1), (1, 1)])
def test_packet_rejects_empty_or_unordered_gate_indices(
    indices: tuple[int, ...],
) -> None:
    with pytest.raises(
        ValueError, match="gate_indices must be nonempty and increasing"
    ):
        DistributablePacket(0, (1,), indices, (1,) * len(indices))


def test_decomposition_rejects_an_operand_outside_its_qubit_count() -> None:
    packet = DistributablePacket(0, (2,), (0,), (2,))

    with pytest.raises(ValueError, match="packet references an out-of-range qubit"):
        PacketDecomposition(2, (packet,), (), 1)


def test_decomposition_rejects_a_gate_placed_in_two_transactions() -> None:
    packet = DistributablePacket(0, (1,), (0,), (1,))
    gate = UnpackableGate(0, (1, 0))

    with pytest.raises(ValueError, match="repeats a gate index"):
        PacketDecomposition(2, (packet,), (gate,), 1)


@pytest.mark.parametrize("packed", [True, False])
def test_decomposition_rejects_a_two_qubit_gate_count_below_listed_gates(
    packed: bool,
) -> None:
    packets = (DistributablePacket(0, (1,), (0,), (1,)),) if packed else ()
    gates = () if packed else (UnpackableGate(0, (0, 1)),)

    with pytest.raises(ValueError, match="two_qubit_gates must cover every listed"):
        PacketDecomposition(2, packets, gates, 0)


def test_unpackable_gate_rejects_duplicate_operands() -> None:
    with pytest.raises(ValueError, match="distinct qubits"):
        UnpackableGate(0, (0, 1, 1))


def test_shared_control_collapses_into_one_packet() -> None:
    qc = QuantumCircuit(5)
    qc.h(0)
    for target in range(1, 5):
        qc.cx(0, target)

    decomposition = build_distributable_packets(qc)

    assert _packet_view(decomposition) == [(0, (1, 2, 3, 4), (1, 2, 3, 4))]
    assert decomposition.two_qubit_gates == 4
    assert decomposition.packed_gates() == 4
    assert decomposition.unpackable_gates == ()

    # All four targets on one remote QPU: one cat copy serves every gate.
    assert ebit_cost(decomposition, [0, 1, 1, 1, 1], 2) == 1
    # Spread across three QPUs: one cat copy per distinct destination.
    assert ebit_cost(decomposition, [0, 1, 1, 2, 2], 3) == 2
    # Everything local: no entanglement at all.
    assert ebit_cost(decomposition, [0, 0, 0, 0, 0], 2) == 0


def test_diagonal_rotations_on_the_root_keep_a_packet_open() -> None:
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.rz(0.3, 0)
    qc.t(0)
    qc.barrier(0)
    qc.cx(0, 2)

    decomposition = build_distributable_packets(qc)

    assert _packet_view(decomposition) == [(0, (1, 2), (0, 4))]
    assert ebit_cost(decomposition, [0, 1, 1], 2) == 1


@pytest.mark.parametrize("use_matrix_exponential", [False, True])
def test_diagonal_pauli_evolution_keeps_a_packet_open(
    use_matrix_exponential: bool,
) -> None:
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    generator = SparsePauliOp.from_list([("Z", 1.0), ("I", 0.25)])
    synthesis = MatrixExponential() if use_matrix_exponential else None
    circuit.append(PauliEvolutionGate(generator, time=0.3, synthesis=synthesis), [0])
    circuit.cx(0, 2)

    decomposition = build_distributable_packets(circuit)

    assert _packet_view(decomposition) == [(0, (1, 2), (0, 2))]
    assert ebit_cost(decomposition, [0, 1, 1], 2) == 1


@pytest.mark.parametrize("multiplexed", [False, True])
def test_native_diagonal_gate_keeps_a_packet_open(multiplexed: bool) -> None:
    from qiskit.circuit.library import DiagonalGate, UCRZGate

    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    if multiplexed:
        circuit.append(UCRZGate([0.3, -0.7]), [0, 1])
    else:
        circuit.append(DiagonalGate([1, -1j]), [0])
    circuit.cx(0, 2)

    decomposition = build_distributable_packets(circuit)
    indices = (0, 1, 2) if multiplexed else (0, 2)
    assert _packet_view(decomposition) == [(0, (1, 2), indices)]
    assert ebit_cost(decomposition, [0, 1, 1], 2) == 1


@pytest.mark.parametrize("multiplexer", [False, True])
def test_native_controlled_gates_keep_a_packet_open(multiplexer: bool) -> None:
    import numpy as np
    from qiskit.circuit.library import MCMTGate, UCGate, XGate, ZGate

    circuit = QuantumCircuit(5)
    circuit.cx(2, 3)
    if multiplexer:
        part = [1, 0, 0, 1, 1]
        circuit.append(UCGate([np.eye(2), XGate().to_matrix()]), [0, 2])
    else:
        part = [0, 0, 0, 1, 1]
        circuit.append(MCMTGate(ZGate(), 1, 2), [0, 1, 2])
    circuit.cx(2, 4)

    decomposition = build_distributable_packets(circuit)

    assert ebit_cost(decomposition, part, 2) == 1


@pytest.mark.parametrize("breaker", ["x", "h", "sx", "measure_like"])
def test_non_diagonal_operations_on_the_root_split_a_packet(breaker: str) -> None:
    qc = QuantumCircuit(3, 1)
    qc.cx(0, 1)
    if breaker == "x":
        qc.x(0)
    elif breaker == "h":
        qc.h(0)
    elif breaker == "sx":
        qc.sx(0)
    else:
        qc.measure(0, 0)
    qc.cx(0, 2)

    decomposition = build_distributable_packets(qc)

    assert len(decomposition.packets) == 2
    assert ebit_cost(decomposition, [0, 1, 1], 2) == 2


def test_target_side_of_a_cx_closes_the_target_packet() -> None:
    """A qubit used as a CX target cannot simultaneously root a live cat copy."""
    qc = QuantumCircuit(3)
    qc.cx(1, 2)  # opens a packet rooted at qubit 1
    qc.cx(0, 1)  # qubit 1 is the target here, so its packet must close
    qc.cx(1, 2)

    decomposition = build_distributable_packets(qc)

    roots = [packet.root for packet in decomposition.packets]
    assert roots.count(1) == 2
    # Qubit 1 needs a fresh cat copy on QPU 1 either side of the break, while
    # the packet rooted at qubit 0 stays local and costs nothing.
    assert ebit_cost(decomposition, [0, 0, 1], 2) == 2


def test_symmetric_gates_are_charged_to_exactly_one_root() -> None:
    qc = QuantumCircuit(3)
    qc.cz(0, 1)
    qc.cz(0, 2)

    decomposition = build_distributable_packets(qc)

    # Both operands of a CZ are diagonal; charging both would double count.
    assert sum(packet.size() for packet in decomposition.packets) == 2
    assert ebit_cost(decomposition, [0, 1, 1], 2) == 1


def test_greedy_symmetric_root_extends_an_open_packet() -> None:
    qc = QuantumCircuit(3)
    qc.cx(1, 0)  # opens a packet rooted at qubit 1
    qc.cz(0, 1)  # both operands diagonal; greedy should reuse qubit 1

    greedy = build_distributable_packets(qc, symmetric_root="greedy")
    lowest = build_distributable_packets(qc, symmetric_root="min_index")

    assert _packet_view(greedy) == [(1, (0,), (0, 1))]
    # Packets are ordered by first gate, so the CX packet comes before the CZ one.
    assert _packet_view(lowest) == [(1, (0,), (0,)), (0, (1,), (1,))]
    assert ebit_cost(greedy, [0, 1, 0], 2) == 1
    assert ebit_cost(lowest, [0, 1, 0], 2) == 2


def test_unpackable_two_qubit_gate_costs_two_ebits() -> None:
    qc = QuantumCircuit(2)
    qc.swap(0, 1)

    decomposition = build_distributable_packets(qc)

    assert decomposition.packets == ()
    assert len(decomposition.unpackable_gates) == 1
    assert ebit_cost(decomposition, [0, 1], 2) == 2
    assert ebit_cost(decomposition, [0, 0], 2) == 0


def test_multi_qubit_gate_spanning_three_qpus_costs_two_round_trips() -> None:
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)

    decomposition = build_distributable_packets(qc)

    assert len(decomposition.unpackable_gates) == 1
    assert ebit_cost(decomposition, [0, 1, 2], 3) == 4
    assert ebit_cost(decomposition, [0, 0, 1], 3) == 2
    assert ebit_cost(decomposition, [0, 0, 0], 3) == 0


def test_multi_qubit_gate_pays_one_round_trip_per_foreign_operand() -> None:
    """Two operands on the same foreign QPU are two teleports, not one.

    One EPR pair moves one qubit, so gathering a Toffoli whose two controls sit
    together on another QPU takes two round trips. Charging per distinct QPU
    instead under-counted it at two e-bits.
    """
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    part = [0, 1, 1]

    decomposition = build_distributable_packets(qc)

    assert ebit_cost(decomposition, part, 2) == 4
    report = ebit_report(decomposition, part, 2)
    assert report.unpackable_ebits == 4
    assert report.pair_ebits == (((0, 1), 4),)
    # Both teleported operands sit on the host while the gate runs.
    assert report.peak_cat_copies == (2, 0)
    assert ebit_traffic_matrix(decomposition, part, 2) == [[0.0, 4.0], [4.0, 0.0]]
    assert ebit_objective(decomposition, part, 2, [[0, 3], [3, 0]]) == (4, 12.0)


def test_report_counts_baseline_and_reduction() -> None:
    qc = QuantumCircuit(4)
    for target in range(1, 4):
        qc.cx(0, target)

    decomposition = build_distributable_packets(qc)
    report = ebit_report(decomposition, [0, 1, 1, 1], 2)

    assert report.ebits == 1
    assert report.baseline_ebits == 3
    assert report.cut_gates == 3
    assert report.reduction == 2 / 3
    assert report.active_packets == 1
    assert report.pair_ebits == (((0, 1), 1),)
    assert report.to_dict()["ebits"] == 1


def test_report_peak_cat_copies_counts_overlapping_windows() -> None:
    qc = QuantumCircuit(4)
    qc.cx(0, 2)  # copy of qubit 0 lands on QPU 1
    qc.cx(1, 3)  # copy of qubit 1 lands on QPU 1, overlapping the first
    qc.cx(0, 2)
    qc.cx(1, 3)

    decomposition = build_distributable_packets(qc)
    report = ebit_report(decomposition, [0, 0, 1, 1], 2)

    assert report.ebits == 2
    assert report.peak_cat_copies == (0, 2)


def test_hop_weighted_objective_scales_with_distance() -> None:
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.cx(0, 2)

    decomposition = build_distributable_packets(qc)
    part = [0, 1, 2]
    # A path graph 0 - 1 - 2: reaching QPU 2 from QPU 0 costs two hops.
    dist = [[0, 1, 2], [1, 0, 1], [2, 1, 0]]

    count, weighted = ebit_objective(decomposition, part, 3, dist)

    assert count == 2
    assert weighted == pytest.approx(3.0)
    assert ebit_objective(decomposition, part, 3)[1] == pytest.approx(2.0)


def test_teleport_hop_weight_uses_both_directions_of_the_round_trip() -> None:
    circuit = QuantumCircuit(2)
    circuit.swap(0, 1)
    packets = build_distributable_packets(circuit)
    # On the directed cycle 0 -> 1 -> 2 -> 0, the same round trip has
    # one direct hop and two hops in the reverse direction.
    dist = [[0, 1, 2], [2, 0, 1], [1, 2, 0]]

    assert ebit_objective(packets, [0, 1], 3, dist) == (2, 3.0)
    assert ebit_objective(packets, [1, 0], 3, dist) == (2, 3.0)


def test_hop_weighted_objective_rejects_unrepresentable_costs() -> None:
    circuit = QuantumCircuit(2)
    circuit.swap(0, 1)
    packets = build_distributable_packets(circuit)

    with pytest.raises(ValueError, match="hop-weighted e-bit cost is too large"):
        ebit_objective(packets, [0, 1], 2, [[0, 10**400], [10**400, 0]])
    with pytest.raises(ValueError, match="hop-weighted e-bit cost is too large"):
        ebit_objective(packets, [0, 1], 2, [[0, 10**308], [10**308, 0]])


def test_hop_weighted_objective_rounds_only_the_final_total() -> None:
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.h(0)
    circuit.cx(0, 2)
    circuit.h(0)
    circuit.cx(0, 2)
    packets = build_distributable_packets(circuit)
    long_hop = 10**16
    dist = [[0, long_hop, 1], [long_hop, 0, long_hop], [1, long_hop, 0]]

    assert ebit_objective(packets, [0, 1, 2], 3, dist) == (3, float(long_hop + 2))


def test_hop_weighted_objective_accepts_unused_large_integer_distances() -> None:
    circuit = QuantumCircuit(2)
    circuit.swap(0, 1)
    packets = build_distributable_packets(circuit)
    unavailable = 10**400
    distances = [
        [0, 3, unavailable],
        [2, 0, unavailable],
        [unavailable, unavailable, 0],
    ]

    assert ebit_objective(packets, [0, 1], 3, distances) == (2, 5.0)
    assert ebit_objective(packets, [2, 2], 3, distances) == (0, 0.0)


def test_unweighted_ebit_objectives_allow_sparse_qpu_labels() -> None:
    circuit = QuantumCircuit(4)
    circuit.cx(0, 1)
    circuit.cx(0, 2)
    circuit.cx(0, 3)
    circuit.swap(2, 3)
    packets = build_distributable_packets(circuit)
    n_qpus = 10**100
    part = [n_qpus - 1, 0, 0, n_qpus - 2]

    # The three cat gates need two remote copies, and the SWAP needs two
    # teleports. Unoccupied labels do not contribute to either count.
    assert ebit_cost(packets, part, n_qpus) == 4
    assert ebit_objective(packets, part, n_qpus) == (4, 4.0)


def test_traffic_matrix_is_symmetric_and_matches_the_ebit_count() -> None:
    qc = QuantumCircuit(4)
    qc.cx(0, 1)
    qc.cx(0, 2)
    qc.cx(0, 3)

    decomposition = build_distributable_packets(qc)
    part = [0, 1, 1, 2]
    traffic = ebit_traffic_matrix(decomposition, part, 3)

    assert traffic == [[0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    assert sum(sum(row) for row in traffic) / 2 == ebit_cost(decomposition, part, 3)


def test_empty_circuit_produces_no_packets() -> None:
    decomposition = build_distributable_packets(QuantumCircuit(3))

    assert decomposition.packets == ()
    assert decomposition.unpackable_gates == ()
    assert ebit_cost(decomposition, [0, 0, 0], 1) == 0
    report = ebit_report(decomposition, [0, 0, 0], 1)
    assert report.reduction == 0.0


@pytest.mark.parametrize(
    ("part", "n_qpus", "message"),
    [
        ([0, 0], 2, "part length must match"),
        ([0, 0, 2], 2, "outside the valid QPU range"),
        ([0, 0, -1], 2, "outside the valid QPU range"),
        ([0, 0, True], 2, "must be an integer QPU index"),
    ],
)
def test_ebit_cost_rejects_malformed_partitions(
    part: list[object], n_qpus: int, message: str
) -> None:
    decomposition = build_distributable_packets(QuantumCircuit(3))

    with pytest.raises(ValueError, match=message):
        ebit_cost(decomposition, part, n_qpus)  # type: ignore[arg-type]


def test_ebit_cost_rejects_invalid_qpu_counts() -> None:
    decomposition = build_distributable_packets(QuantumCircuit(2))

    with pytest.raises(ValueError, match="n_qpus must be positive"):
        ebit_cost(decomposition, [0, 0], 0)
    with pytest.raises(ValueError, match="n_qpus must be an integer"):
        ebit_cost(decomposition, [0, 0], 1.5)  # type: ignore[arg-type]


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_ebit_cost_and_objective_reject_durations_as_integers(unit: str) -> None:
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    decomposition = build_distributable_packets(circuit)
    duration = cast(Any, np.timedelta64(1, unit))

    with pytest.raises(ValueError, match=r"part\[1\] must be an integer QPU index"):
        ebit_cost(decomposition, [0, duration], 2)
    with pytest.raises(ValueError, match="n_qpus must be an integer"):
        ebit_cost(decomposition, [0, 0], duration)
    with pytest.raises(ValueError, match="dist must contain integer distances"):
        ebit_objective(decomposition, [0, 1], 2, [[0, duration], [1, 0]])


def test_build_distributable_packets_validates_inputs() -> None:
    with pytest.raises(ValueError, match="qc must be a QuantumCircuit"):
        build_distributable_packets(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="symmetric_root must be one of"):
        build_distributable_packets(QuantumCircuit(1), symmetric_root="nope")  # type: ignore[arg-type]


def test_ebit_objective_rejects_malformed_distance_tables() -> None:
    decomposition = build_distributable_packets(QuantumCircuit(2))

    with pytest.raises(ValueError, match="dist dimensions do not match n_qpus"):
        ebit_objective(decomposition, [0, 1], 2, [[0, 1]])
    with pytest.raises(ValueError, match="dist rows must be sequences"):
        ebit_objective(decomposition, [0, 1], 2, [0, 1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dist must contain integer distances"):
        ebit_objective(decomposition, [0, 1], 2, [[0, 1.5], [1.5, 0]])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-negative distances"):
        ebit_objective(decomposition, [0, 1], 2, [[0, -1], [-1, 0]])


def test_report_accounts_for_teleport_served_gates() -> None:
    """A gate with no diagonal operand costs a round trip, and the report says so.

    ``swap`` is diagonal on neither operand, so no cat copy can serve it: the
    operand is teleported to the other QPU and back, at two EPR pairs. That has
    to show up in ``unpackable_ebits``, in the pair breakdown, and in the total,
    which is otherwise dominated by the cat blocks around it.
    """
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.swap(0, 2)
    qc.cx(0, 2)
    part = [0, 0, 1, 1]

    decomposition = build_distributable_packets(qc)
    assert len(decomposition.unpackable_gates) == 1

    report = ebit_report(decomposition, part, 2)

    assert report.unpackable_ebits == 2
    assert report.ebits == 3  # two for the teleport, one for the cat block
    assert report.pair_ebits == (((0, 1), 3),)
    # The teleported operand occupies a slot on the host while the gate runs.
    assert report.peak_cat_copies == (1, 1)

    # The three independent readings of the same quantity must still agree.
    assert ebit_cost(decomposition, part, 2) == report.ebits
    traffic = ebit_traffic_matrix(decomposition, part, 2)
    assert sum(sum(row) for row in traffic) == 2 * report.ebits


def test_first_operand_symmetric_root_policy() -> None:
    """``first_operand`` roots every symmetric gate at operand 0, as written.

    Unlike ``greedy`` it never looks at which packets are open, so a run of
    symmetric gates that share a qubit in different operand positions is split
    into one packet per root rather than collected onto one.
    """
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.h(1)
    qc.cz(1, 0)
    qc.cz(0, 2)

    written = build_distributable_packets(qc, symmetric_root="first_operand")
    greedy = build_distributable_packets(qc, symmetric_root="greedy")

    assert [packet.root for packet in written.packets] == [1, 0]
    assert [packet.root for packet in greedy.packets] == [0]

    # Both are valid chargings of the same gates, so both cost what they claim.
    part = [0, 0, 1, 1]
    assert ebit_cost(written, part, 2) == 1
    assert ebit_cost(greedy, part, 2) == 1
