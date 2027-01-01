# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json

import pytest

pytest.importorskip("qiskit")

from qiskit import QuantumCircuit
from qiskit.circuit import BreakLoopOp, ContinueLoopOp

from quport.aggregation import aggregate_remote_operations
from quport.architecture import MultiQPUArchitecture
from quport.config import MultiQPUConfig
from quport.hypergraph import build_distributable_packets, ebit_cost
from quport.pipeline import random_benchmark_circuit

UNBOUNDED_PORTS = 1_000_000


def _arch(
    *, n_qpus: int = 2, compute: int = 3, comm: int = 1, inter: str = "switch"
) -> MultiQPUArchitecture:
    return MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=n_qpus,
            compute_qubits_per_qpu=compute,
            comm_qubits_per_qpu=comm,
            intra_topology="clique",
            inter_topology=inter,  # type: ignore[arg-type]
        )
    )


@pytest.mark.parametrize(
    ("owner", "error"),
    [(-1, "out-of-range QPU"), (2, "out-of-range QPU"), (True, "integer QPU index")],
)
def test_aggregation_rejects_an_invalid_custom_qpu_owner(
    owner: int, error: str
) -> None:
    class CustomOwner(MultiQPUArchitecture):
        def qpu_of_phys(self, physical: int) -> int:
            return owner if physical == 0 else super().qpu_of_phys(physical)

    arch = CustomOwner(_arch(compute=1).cfg)
    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(0, 2)

    with pytest.raises(ValueError, match=error):
        aggregate_remote_operations(circuit, arch, ports_per_qpu=1)


@pytest.mark.parametrize("terminator", [BreakLoopOp, ContinueLoopOp])
def test_loop_body_terminator_needs_no_entanglement(
    terminator: type[BreakLoopOp] | type[ContinueLoopOp],
) -> None:
    arch = _arch(compute=1, comm=1)
    body = QuantumCircuit(arch.n_phys)
    body.cx(0, 2)
    body.append(terminator(body.num_qubits, 0), body.qubits)

    plan = aggregate_remote_operations(body, arch)
    packets = build_distributable_packets(body)

    assert plan.remote_gates == 1
    assert plan.epr_pairs == 1
    assert packets.unpackable_gates == ()
    assert ebit_cost(packets, [0, 0, 1, 1], 2) == 1


@pytest.mark.parametrize("remote_body", [False, True])
@pytest.mark.parametrize("loop_kind", ["for", "while", "computed-while"])
def test_zero_iteration_loop_preserves_cat_copy_and_schedule(
    remote_body: bool, loop_kind: str
) -> None:
    from qiskit.circuit import ForLoopOp, WhileLoopOp
    from qiskit.circuit.classical import expr

    from quport.config import LatencyModel
    from quport.protocol import build_telegate_circuit
    from quport.schedule import (
        audit_entanglement_schedule,
        audit_topology_schedule_plan,
        estimate_entanglement_schedule,
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_topology_schedule_plan,
    )

    arch = _arch(compute=1, comm=1)
    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(0, 2)
    if loop_kind == "for":
        loop = circuit.for_loop(range(0))
    else:
        condition = (
            expr.logic_not(True) if loop_kind == "computed-while" else expr.lift(False)
        )
        loop = circuit.while_loop(condition)
    with loop:
        if remote_body:
            circuit.cx(0, 2)
        else:
            circuit.x(0)
    circuit.cx(0, 2)

    plan = aggregate_remote_operations(circuit, arch)
    assert plan.remote_gates == plan.baseline_epr_pairs == 2
    assert plan.epr_pairs == 1
    assert [block.gate_indices for block in plan.blocks] == [(0, 2)]
    packets = build_distributable_packets(circuit)
    assert packets.unpackable_gates == ()
    assert ebit_cost(packets, [0, 0, 1, 1], 2) == plan.epr_pairs

    emitted = build_telegate_circuit(circuit, arch, plan)
    assert emitted.epr_pairs == 1 and emitted.unschedulable_gates == 0
    loop_type = ForLoopOp if loop_kind == "for" else WhileLoopOp
    (retained,) = [
        item for item in emitted.circuit.data if isinstance(item.operation, loop_type)
    ]
    assert retained.operation == circuit.data[1].operation
    assert [emitted.circuit.find_bit(qubit).index for qubit in retained.qubits] == (
        [0, 2] if remote_body else [0]
    )

    model = LatencyModel(
        oneq=1.0, twoq=2.0, epr_gen=3.0, classical_rtt=0.0, remote_gate_overhead=0.0
    )
    assert estimate_parallel_makespan(circuit, arch, model).makespan == 6.0
    assert estimate_parallel_makespan_layered(circuit, arch, model).makespan == 6.0
    topology = estimate_topology_schedule_plan(circuit, arch, model)
    assert topology.summary.makespan == 6.0 and topology.summary.remote_ops == 2
    assert audit_topology_schedule_plan(topology, arch, model, circuit) == ()
    summary = estimate_entanglement_schedule(circuit, arch, model, plan=plan)
    assert summary.makespan == 7.0 and summary.epr_pairs == 1
    assert audit_entanglement_schedule(summary, circuit, arch, model, plan=plan) == ()


@pytest.mark.parametrize("kind", ["if", "switch"])
@pytest.mark.parametrize("selector_kind", ["literal", "computed", "indexed"])
@pytest.mark.parametrize("empty_arm", [False, True])
def test_an_unselected_constant_branch_preserves_remote_plan(
    kind: str, selector_kind: str, empty_arm: bool
) -> None:
    from qiskit.circuit import CASE_DEFAULT, IfElseOp, SwitchCaseOp
    from qiskit.circuit.classical import expr, types

    from quport.config import LatencyModel
    from quport.interaction import extract_temporal_twoq_weights, extract_twoq_weights
    from quport.metrics import compute_metrics, count_ops
    from quport.protocol import build_telegate_circuit
    from quport.schedule import (
        audit_entanglement_schedule,
        audit_topology_schedule_plan,
        estimate_entanglement_schedule,
        estimate_parallel_makespan,
        estimate_parallel_makespan_layered,
        estimate_topology_schedule_plan,
    )

    arch = _arch(compute=1, comm=1)
    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(0, 2)
    remote = QuantumCircuit(2)
    remote.swap(0, 1)
    if kind == "if":
        if selector_kind == "computed":
            condition = expr.logic_not(not empty_arm)
        elif selector_kind == "indexed":
            word = expr.Value(42 + int(empty_arm), types.Uint(8))
            condition = expr.index(word, 0)
        else:
            condition = expr.lift(empty_arm)
        arms = (QuantumCircuit(2), remote) if empty_arm else (remote,)
        branch = IfElseOp(condition, *arms)
    else:
        if selector_kind == "computed":
            selector = expr.shift_left(3, 1)
        elif selector_kind == "indexed":
            selector = expr.index(expr.Value(42, types.Uint(8)), 1)
        else:
            selector = expr.lift(2)
        cases = [(0, remote)]
        if empty_arm:
            cases.append((CASE_DEFAULT, QuantumCircuit(2)))
        branch = SwitchCaseOp(selector, cases)
    circuit.append(branch, [0, 2])
    circuit.cx(0, 2)

    plain = QuantumCircuit(arch.n_phys)
    plain.cx(0, 2)
    plain.cx(0, 2)
    assert compute_metrics(circuit, arch) == compute_metrics(plain, arch)
    assert count_ops(circuit)["swap"] == 1
    assert extract_twoq_weights(circuit, block_operands=True) == {(0, 2): 2}
    assert extract_temporal_twoq_weights(circuit, 0.5, block_operands=True) == {
        (0, 2): 1.5
    }

    plan = aggregate_remote_operations(circuit, arch)
    assert plan.remote_gates == 2 and plan.epr_pairs == 1
    assert [block.gate_indices for block in plan.blocks] == [(0, 2)]
    packets = build_distributable_packets(circuit)
    assert ebit_cost(packets, [0, 0, 1, 1], 2) == 1
    assert packets.unpackable_gates == ()
    emitted = build_telegate_circuit(circuit, arch, plan)
    assert emitted.epr_pairs == 1 and emitted.unschedulable_gates == 0
    (branch,) = [
        item
        for item in emitted.circuit.data
        if item.operation.name == circuit.data[1].operation.name
    ]
    assert branch.operation == circuit.data[1].operation

    model = LatencyModel(oneq=1.0, twoq=2.0, epr_gen=3.0)
    for estimate in (estimate_parallel_makespan, estimate_parallel_makespan_layered):
        assert estimate(circuit, arch, model) == estimate(plain, arch, model)
    topology = estimate_topology_schedule_plan(circuit, arch, model)
    assert (
        topology.summary == estimate_topology_schedule_plan(plain, arch, model).summary
    )
    assert audit_topology_schedule_plan(topology, arch, model, circuit) == ()
    summary = estimate_entanglement_schedule(circuit, arch, model, plan=plan)
    assert (
        summary.makespan == estimate_entanglement_schedule(plain, arch, model).makespan
    )
    assert audit_entanglement_schedule(summary, circuit, arch, model, plan=plan) == ()


@pytest.mark.parametrize(
    ("selector_kind", "value", "possible_swap"),
    [
        ("bool-cast", -0.0, False),
        ("bool-cast", -0.5, True),
        ("compare", 0.25, False),
        ("compare", 0.75, True),
        ("uint-cast", -0.75, False),
        ("uint-cast", 0.75, False),
        ("uint-cast", 1.75, True),
        ("uint-cast", 2.75, False),
        ("runtime-compare", 0.5, True),
    ],
)
def test_float_control_selectors_in_remote_plans(
    selector_kind: str, value: float, possible_swap: bool
) -> None:
    from qiskit.circuit.classical import expr, types

    from quport.config import LatencyModel
    from quport.interaction import extract_twoq_weights
    from quport.metrics import compute_metrics
    from quport.protocol import build_telegate_circuit
    from quport.schedule import (
        estimate_entanglement_schedule,
        estimate_topology_schedule_plan,
    )

    arch = _arch(compute=1, comm=1)
    operand: float | expr.Var = value
    circuit = QuantumCircuit(arch.n_phys)
    if selector_kind == "runtime-compare":
        operand = circuit.add_input("angle", types.Float())
    circuit.cx(0, 2)
    if selector_kind == "uint-cast":
        with circuit.switch(expr.cast(operand, types.Uint(2))) as case:
            with case(1):
                circuit.swap(0, 2)
    else:
        condition = (
            expr.cast(operand, types.Bool())
            if selector_kind == "bool-cast"
            else expr.greater(operand, 0.5)
        )
        with circuit.if_test(condition):
            circuit.swap(0, 2)
    circuit.cx(0, 2)

    pairs = 4 if possible_swap else 1
    remote_ops = 3 if possible_swap else 2
    plan = aggregate_remote_operations(circuit, arch)
    assert plan.epr_pairs == pairs
    packets = build_distributable_packets(circuit)
    assert ebit_cost(packets, [0, 0, 1, 1], 2) == pairs
    program = build_telegate_circuit(circuit, arch, plan)
    assert program.epr_pairs == pairs and program.unschedulable_gates == 0
    model = LatencyModel(oneq=1.0, twoq=2.0, epr_gen=3.0)
    assert (
        estimate_entanglement_schedule(circuit, arch, model, plan=plan).epr_pairs
        == pairs
    )
    topology = estimate_topology_schedule_plan(circuit, arch, model)
    assert topology.summary.remote_ops == remote_ops
    assert compute_metrics(circuit, arch).swaps == int(possible_swap)
    assert extract_twoq_weights(circuit) == {(0, 2): remote_ops}


@pytest.mark.parametrize("dynamic", [False, True])
def test_a_phase_only_or_runtime_branch_keeps_remote_work(dynamic: bool) -> None:
    from qiskit.circuit import IfElseOp
    from qiskit.circuit.classical import expr

    from quport.protocol import build_telegate_circuit

    arch = _arch(compute=1, comm=1)
    circuit = QuantumCircuit(arch.n_phys, 1)
    circuit.cx(0, 2)
    active = QuantumCircuit(2, global_phase=0 if dynamic else 0.25)
    other = QuantumCircuit(2)
    other.swap(0, 1)
    condition = expr.lift(circuit.clbits[0] if dynamic else True)
    circuit.append(IfElseOp(condition, active, other), [0, 2])
    circuit.cx(0, 2)

    plan = aggregate_remote_operations(circuit, arch)
    assert plan.remote_gates == 3 and plan.epr_pairs == 4
    program = build_telegate_circuit(circuit, arch, plan)
    assert program.epr_pairs == 4
    (retained,) = [
        item.operation
        for item in program.circuit.data
        if isinstance(item.operation, IfElseOp)
    ]
    assert retained.blocks[0].global_phase == active.global_phase
    assert retained.blocks[1].count_ops() == {"swap": 1}


def test_deeply_nested_local_boxes_do_not_split_remote_gates() -> None:
    from sys import getrecursionlimit, setrecursionlimit

    from qiskit.circuit import BoxOp

    arch = _arch(compute=1, comm=1)
    body = QuantumCircuit(1)
    body.x(0)
    depth = 160
    for _ in range(depth):
        enclosing = QuantumCircuit(1)
        enclosing.append(BoxOp(body), [0], copy=False)
        body = enclosing

    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(0, 2)
    circuit.append(BoxOp(body), [1], copy=False)
    circuit.cx(0, 2)

    previous_limit = getrecursionlimit()
    try:
        setrecursionlimit(depth)
        plan = aggregate_remote_operations(circuit, arch)
        packets = build_distributable_packets(circuit)
    except RecursionError:
        pytest.fail(
            "control-flow analysis exceeded the Python recursion limit", pytrace=False
        )
    finally:
        setrecursionlimit(previous_limit)

    assert [block.gate_indices for block in plan.blocks] == [(0, 2)]
    assert ebit_cost(packets, [0, 0, 1, 1], 2) == plan.epr_pairs == 1


def test_run_of_gates_from_one_root_costs_a_single_epr_pair() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.cx(0, 4)
    qc.cx(0, 5)
    qc.cx(0, 4)

    plan = aggregate_remote_operations(qc, arch)

    assert len(plan.blocks) == 1
    block = plan.blocks[0]
    assert block.protocol == "cat"
    assert block.root_phys == 0
    assert block.root_qpu == 0
    assert block.remote_qpu == 1
    assert block.gate_indices == (1, 2, 3)
    assert block.start_index == 1
    assert block.end_index == 3
    assert plan.epr_pairs == 1
    assert plan.baseline_epr_pairs == 3
    assert plan.remote_gates == 3
    assert plan.reduction == 2 / 3
    assert plan.peak_cat_copies == (0, 1)
    assert plan.evictions == 0
    assert plan.unschedulable_gates == 0


def test_breaking_the_root_forces_a_second_epr_pair() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)
    qc.x(0)
    qc.cx(0, 4)

    plan = aggregate_remote_operations(qc, arch)

    assert [block.gate_indices for block in plan.blocks] == [(0,), (2,)]
    assert plan.epr_pairs == 2
    assert plan.baseline_epr_pairs == 2
    assert plan.reduction == 0.0


@pytest.mark.parametrize("family", ["permutation", "linear", "clifford"])
def test_native_basis_maps_keep_a_cat_copy_on_a_fixed_label(family: str) -> None:
    from qiskit.circuit.library import LinearFunction, PermutationGate
    from qiskit.quantum_info import Clifford

    from quport.entanglement import diagonal_positions
    from quport.protocol import verify_telegate_equivalence

    body = QuantumCircuit(3)
    if family == "permutation":
        operation = PermutationGate([1, 0, 2])
        preserved = {2}
    elif family == "linear":
        body.cx(0, 1)
        operation = LinearFunction(body)
        preserved = {0, 2}
    else:
        body.cx(0, 1)
        body.x(0)
        body.s(2)
        operation = Clifford(body)
        preserved = {2}

    arch = _arch()
    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(2, 4)
    circuit.append(operation, [0, 1, 2])
    circuit.cx(2, 5)

    assert diagonal_positions(operation) == preserved
    plan = aggregate_remote_operations(circuit, arch)
    assert [block.gate_indices for block in plan.blocks] == [(0, 2)]
    assert plan.epr_pairs == 1
    assert verify_telegate_equivalence(circuit, arch, plan, seed=426)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("replacement", [False, True])
def test_executed_pauli_evolution_breaks_the_cat_copy(
    wrapped: bool, replacement: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Operator, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.protocol import build_telegate_circuit

    if replacement:
        evolution = PauliEvolutionGate(
            SparsePauliOp("Z"), time=0.61, synthesis=MatrixExponential()
        )
        evolution.definition = QuantumCircuit(1)
        evolution.definition.x(0)
    else:
        # The X terms cancel in the generator but conjugate the Z term in
        # the executed product formula.
        evolution = PauliEvolutionGate(
            SparsePauliOp.from_list([("X", 1.0), ("Z", 0.5), ("X", -1.0)]), time=0.61
        )
    assert abs(Operator(evolution.definition).data[1, 0]) > 0.2
    operation = evolution
    if wrapped:
        body = QuantumCircuit(1)
        body.append(evolution, [0])
        operation = body.to_gate()

    nominal_matrix = PauliEvolutionGate.to_matrix
    matrix_calls = 0

    def count_nominal_matrix(gate: PauliEvolutionGate) -> np.ndarray:
        nonlocal matrix_calls
        matrix_calls += 1
        return nominal_matrix(gate)

    monkeypatch.setattr(PauliEvolutionGate, "to_matrix", count_nominal_matrix)
    arch = _arch(compute=1)
    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(0, 2)
    circuit.append(operation, [0])
    circuit.cx(0, 2)

    plan = aggregate_remote_operations(circuit, arch)
    assert plan.epr_pairs == 2
    supplied = replace(
        plan,
        blocks=(replace(plan.blocks[0], gate_indices=(0, 2)),),
        epr_pairs=1,
    )
    with pytest.raises(ValueError, match="instruction 1 .*not diagonal"):
        build_telegate_circuit(circuit, arch, supplied)
    assert matrix_calls == 0


def test_local_gates_do_not_disturb_an_unrelated_cat_copy() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)
    qc.x(1)  # a non-diagonal gate, but on a qubit that roots nothing
    qc.cx(4, 5)  # local on QPU 1, unrelated to the copy of qubit 0
    qc.cx(0, 4)

    plan = aggregate_remote_operations(qc, arch)

    assert len(plan.blocks) == 1
    assert plan.blocks[0].gate_indices == (0, 3)
    assert plan.epr_pairs == 1


def test_port_pressure_evicts_a_live_copy_and_costs_extra_pairs() -> None:
    arch = _arch(comm=1)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)
    qc.cx(1, 5)
    qc.cx(0, 4)
    qc.cx(1, 5)

    scarce = aggregate_remote_operations(qc, arch)
    roomy = aggregate_remote_operations(qc, arch, ports_per_qpu=UNBOUNDED_PORTS)

    # One port on QPU 1 cannot hold both cat copies, so they thrash.
    assert scarce.epr_pairs == 4
    assert scarce.evictions > 0
    assert scarce.peak_cat_copies == (0, 1)
    # With ports to spare both copies stay live and each root pays once.
    assert roomy.epr_pairs == 2
    assert roomy.evictions == 0
    assert roomy.peak_cat_copies == (0, 2)


def test_max_block_gates_caps_how_long_a_port_stays_pinned() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    for _ in range(4):
        qc.cx(0, 4)

    uncapped = aggregate_remote_operations(qc, arch)
    capped = aggregate_remote_operations(qc, arch, max_block_gates=2)

    assert [block.size() for block in uncapped.blocks] == [4]
    assert [block.size() for block in capped.blocks] == [2, 2]
    assert capped.epr_pairs == 2


@pytest.mark.parametrize(
    ("cap", "windows", "peak"),
    [(1, [(0,), (1,), (2,), (3,), (4,)], 1), (2, [(0, 4), (1, 2), (3,)], 2)],
)
def test_capped_copy_releases_its_port_for_a_different_root(
    cap: int, windows: list[tuple[int, ...]], peak: int
) -> None:
    from quport.protocol import verify_telegate_equivalence

    arch = _arch(comm=2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 5)
    mapped.cx(1, 6)
    mapped.cx(1, 6)
    mapped.cx(2, 7)
    mapped.cx(0, 5)

    plan = aggregate_remote_operations(mapped, arch, max_block_gates=cap)

    assert [block.gate_indices for block in plan.blocks] == windows
    assert plan.epr_pairs == len(windows)
    assert plan.evictions == 0
    assert plan.peak_cat_copies == (0, peak)
    assert verify_telegate_equivalence(mapped, arch, plan)


def test_a_capped_copy_releases_its_port_before_symmetric_root_selection() -> None:
    from quport.protocol import verify_telegate_equivalence

    arch = _arch(n_qpus=3, compute=2, comm=2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(8, 0)
    mapped.cx(4, 1)
    mapped.cx(4, 1)
    mapped.cz(1, 4)
    mapped.cx(8, 0)

    plan = aggregate_remote_operations(mapped, arch, max_block_gates=2)

    # With the capped block released, both orientations of the CZ have room.
    # The smaller root wins the tie.
    assert [(block.root_phys, block.gate_indices) for block in plan.blocks] == [
        (8, (0, 4)),
        (4, (1, 2)),
        (1, (3,)),
    ]
    assert plan.epr_pairs == 3
    assert plan.evictions == 0
    assert verify_telegate_equivalence(mapped, arch, plan)


def test_non_diagonal_cross_qpu_gate_uses_a_teleport_round_trip() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.swap(0, 4)

    plan = aggregate_remote_operations(qc, arch)

    assert len(plan.blocks) == 1
    block = plan.blocks[0]
    assert block.protocol == "teleport"
    assert block.epr_pairs == 2
    # The host is the QPU of the first operand; the second operand travels.
    assert block.root_phys == 4
    assert block.root_qpu == 1
    assert block.remote_qpu == 0
    assert plan.epr_pairs == 2


def test_three_qubit_gate_spanning_three_qpus_gathers_both_operands() -> None:
    arch = _arch(n_qpus=3, comm=2)
    qc = QuantumCircuit(arch.n_phys)
    qc.ccx(0, 5, 10)

    plan = aggregate_remote_operations(qc, arch)

    assert len(plan.blocks) == 2
    assert {block.protocol for block in plan.blocks} == {"teleport"}
    assert {block.remote_qpu for block in plan.blocks} == {0}
    assert plan.epr_pairs == 4
    assert plan.blocks_by_gate_index()[0] == plan.blocks


def test_three_qubit_gate_teleports_both_operands_sharing_a_foreign_qpu() -> None:
    """Every operand off the host travels, even two from the same QPU.

    Gathering only the first of them -- one teleport per foreign *QPU* -- left
    the emitted gate acting on a qubit that never left its QPU, so the
    "executable" protocol still contained a cross-QPU Toffoli, and the plan
    charged two EPR pairs for what needs four.
    """
    from quport.protocol import build_telegate_circuit, verify_telegate_equivalence

    arch = _arch(comm=2)  # QPU0 holds 0..4, QPU1 holds 5..9
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.h(5)
    qc.h(6)
    qc.ccx(0, 5, 6)

    plan = aggregate_remote_operations(qc, arch)

    assert [block.protocol for block in plan.blocks] == ["teleport", "teleport"]
    assert sorted(block.root_phys for block in plan.blocks) == [5, 6]
    assert {block.remote_qpu for block in plan.blocks} == {0}
    assert plan.epr_pairs == plan.baseline_epr_pairs == 4
    assert plan.remote_gates == 1
    assert plan.unschedulable_gates == 0

    # The partition-time model prices the same gate identically.
    part = [arch.qpu_of_phys(phys) for phys in range(arch.n_phys)]
    assert ebit_cost(build_distributable_packets(qc), part, arch.cfg.n_qpus) == 4

    # In the emitted protocol the Toffoli touches only QPU0's own qubits and
    # the ancillas the operands were teleported into -- nothing left on QPU1.
    program = build_telegate_circuit(qc, arch, plan)
    index_of = {q: i for i, q in enumerate(program.circuit.qubits)}
    (toffoli,) = [inst for inst in program.circuit.data if inst.operation.name == "ccx"]
    operands = [index_of[q] for q in toffoli.qubits]
    assert all(
        position in program.ancillas or arch.qpu_of_phys(position) == 0
        for position in operands
    )
    assert verify_telegate_equivalence(qc, arch, plan)

    # QPU0 cannot hold both incoming operands, and QPU1 has no ports to
    # host the gate or send its operands.
    narrow = aggregate_remote_operations(qc, arch, ports_per_qpu=[1, 0])
    assert narrow.unschedulable_gates == 1
    assert narrow.blocks == ()


def test_zero_ports_makes_every_remote_gate_unschedulable() -> None:
    arch = _arch(comm=0)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 3)
    qc.cx(0, 4)

    plan = aggregate_remote_operations(qc, arch)

    assert plan.blocks == ()
    assert plan.epr_pairs == 0
    assert plan.baseline_epr_pairs == 0
    assert plan.unschedulable_gates == 2
    assert plan.reduction == 0.0


def test_local_only_circuit_needs_no_entanglement() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 1)
    qc.cx(4, 5)

    plan = aggregate_remote_operations(qc, arch)

    assert plan.blocks == ()
    assert plan.remote_gates == 0
    assert plan.epr_pairs == 0
    assert plan.reduction == 0.0


def test_blocks_are_sorted_and_cover_every_served_gate_once() -> None:
    arch = _arch(n_qpus=3, comm=2)
    qc = random_benchmark_circuit(8, 10, 5)
    from qiskit import transpile

    mapped = transpile(
        qc,
        basis_gates=["rz", "sx", "x", "cx"],
        initial_layout=list(range(8)),
        optimization_level=0,
        seed_transpiler=5,
    )

    plan = aggregate_remote_operations(mapped, arch)

    starts = [
        (block.start_index, block.remote_qpu, block.root_phys) for block in plan.blocks
    ]
    assert starts == sorted(starts)
    for block in plan.blocks:
        assert block.gate_indices == tuple(sorted(block.gate_indices))
        assert len(set(block.gate_indices)) == len(block.gate_indices)
    served = [index for block in plan.blocks for index in block.gate_indices]
    assert len(served) == len(set(served))


@pytest.mark.parametrize("seed", range(6))
def test_unbounded_ports_match_hypergraph_ebits(seed: int) -> None:
    """The compile-time planner and the partition-time model must agree.

    :mod:`quport.aggregation` walks a mapped circuit and allocates real ports;
    :mod:`quport.hypergraph` evaluates a closed-form lambda-1 metric over
    packets. With ports unconstrained they are two independent computations of
    the same quantity whenever each cross-QPU gate's root is forced -- which is
    the case here, and in every compile, because the default basis leaves ``cx``
    as the only two-qubit gate and only its control is diagonal. Any divergence
    on such a circuit is a bug in one of them.

    Symmetric gates leave the root free and the two choose it from different
    information; see
    ``test_symmetric_gates_leave_the_two_e_bit_models_free_to_differ``.
    """
    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(
        n_qpus=3 + (seed % 2),
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1 + (seed % 2),
        inter_topology="switch",
    )
    qc = random_benchmark_circuit(9, 8, seed)
    result = compile_distributed(qc, cfg, seed=seed)
    arch = MultiQPUArchitecture(cfg)
    mapped = result.physical_circuit

    assert all(
        len(instruction.qubits) < 2 or instruction.operation.name == "cx"
        for instruction in mapped.data
    ), "the fixture must only hold gates whose root is forced"

    plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=UNBOUNDED_PORTS)
    decomposition = build_distributable_packets(mapped)
    physical_part = [arch.qpu_of_phys(phys) for phys in range(mapped.num_qubits)]

    assert plan.epr_pairs == ebit_cost(decomposition, physical_part, cfg.n_qpus)
    assert plan.epr_pairs <= plan.baseline_epr_pairs


@pytest.mark.parametrize("seed", range(4))
def test_more_ports_never_increase_epr_demand(seed: int) -> None:
    from quport.compiler import compile_distributed

    cfg = MultiQPUConfig(
        n_qpus=4, compute_qubits_per_qpu=3, comm_qubits_per_qpu=1, inter_topology="ring"
    )
    qc = random_benchmark_circuit(10, 10, seed)
    result = compile_distributed(qc, cfg, seed=seed)
    arch = MultiQPUArchitecture(cfg)

    previous = None
    for ports in (1, 2, 4, UNBOUNDED_PORTS):
        plan = aggregate_remote_operations(
            result.physical_circuit, arch, ports_per_qpu=ports
        )
        assert all(peak <= ports for peak in plan.peak_cat_copies)
        if previous is not None:
            assert plan.epr_pairs <= previous
        previous = plan.epr_pairs


def test_plan_serializes_to_standards_compliant_json() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)
    qc.cx(0, 5)

    payload = aggregate_remote_operations(qc, arch).to_dict()
    text = json.dumps(payload, allow_nan=False)

    assert json.loads(text)["epr_pairs"] == 1
    assert payload["blocks"][0]["gates"] == 2


def test_per_qpu_port_budget_is_honoured() -> None:
    arch = _arch(n_qpus=2, comm=2)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 5)
    qc.cx(1, 6)
    qc.cx(0, 5)
    qc.cx(1, 6)

    plan = aggregate_remote_operations(qc, arch, ports_per_qpu=[2, 1])

    # QPU 1 may host only one copy, so the two roots evict each other.
    assert plan.peak_cat_copies[1] == 1
    assert plan.epr_pairs == 4


def test_default_port_budget_follows_custom_communication_ranges() -> None:
    from quport.protocol import build_telegate_circuit

    class AsymmetricPorts(MultiQPUArchitecture):
        def _block_ranges(self, qpu_id: int) -> tuple[range, range]:
            compute, comm = super()._block_ranges(qpu_id)
            if qpu_id == 0:
                return range(compute.start, compute.stop + 1), range(
                    comm.start + 1, comm.stop
                )
            return compute, comm

    arch = AsymmetricPorts(
        MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    )
    circuit = QuantumCircuit(arch.n_phys)
    circuit.cx(arch.block, 0)
    circuit.cx(2 * arch.block, 1)
    circuit.cx(arch.block, 0)

    plan = aggregate_remote_operations(circuit, arch)
    assert plan.peak_cat_copies == (1, 0, 0)
    assert plan.epr_pairs == build_telegate_circuit(circuit, arch).epr_pairs == 3

    virtual = aggregate_remote_operations(circuit, arch, ports_per_qpu=2)
    assert virtual.peak_cat_copies == (2, 0, 0)
    with pytest.raises(ValueError, match="exceeds the protocol's comm-port budget"):
        build_telegate_circuit(circuit, arch, virtual)
    assert (
        build_telegate_circuit(circuit, arch, virtual, ports_per_qpu=2).epr_pairs == 2
    )


@pytest.mark.parametrize(
    ("ports", "message"),
    [
        (-1, "ports_per_qpu must be non-negative"),
        ("2", "must be an integer or a sequence"),
        ([1], "length must match n_qpus"),
        (range(2**70), "length must match n_qpus"),
        ([1, True], r"ports_per_qpu\[1\] must be an integer"),
        ([1, -2], r"ports_per_qpu\[1\] must be non-negative"),
    ],
)
def test_aggregate_rejects_invalid_port_budgets(ports: object, message: str) -> None:
    arch = _arch()
    with pytest.raises(ValueError, match=message):
        aggregate_remote_operations(QuantumCircuit(arch.n_phys), arch, ports_per_qpu=ports)  # type: ignore[arg-type]


@pytest.mark.parametrize("cap", [0, -1, True, 1.5])
def test_aggregate_rejects_invalid_block_caps(cap: object) -> None:
    arch = _arch()
    with pytest.raises(ValueError, match="max_block_gates must be"):
        aggregate_remote_operations(QuantumCircuit(arch.n_phys), arch, max_block_gates=cap)  # type: ignore[arg-type]


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_aggregate_rejects_durations_in_port_and_block_counts(unit: str) -> None:
    import numpy as np

    arch = _arch()
    circuit = QuantumCircuit(arch.n_phys)
    duration = np.timedelta64(1, unit)
    for budget in (duration, [1, duration]):
        with pytest.raises(ValueError, match="ports_per_qpu.*must be an integer"):
            aggregate_remote_operations(circuit, arch, ports_per_qpu=budget)
    with pytest.raises(ValueError, match="max_block_gates must be an integer"):
        aggregate_remote_operations(circuit, arch, max_block_gates=duration)
    assert not aggregate_remote_operations(
        circuit, arch, ports_per_qpu=np.int64(1), max_block_gates=np.int64(1)
    ).blocks


def test_aggregate_rejects_wrong_argument_types() -> None:
    arch = _arch()
    with pytest.raises(ValueError, match="mapped must be a QuantumCircuit"):
        aggregate_remote_operations(object(), arch)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="arch must be a MultiQPUArchitecture"):
        aggregate_remote_operations(QuantumCircuit(1), object())  # type: ignore[arg-type]


def test_a_wide_gate_no_one_can_gather_counts_as_one_unschedulable_gate() -> None:
    """``unschedulable_gates`` counts gates, not the teleports they would take.

    An operation on three qubits spanning three QPUs needs two teleports. When
    no port can serve it, that is still one gate the machine cannot run --
    counting it twice would put the figure above ``remote_gates``, which
    :func:`quport.schedule.audit_entanglement_schedule` reports as impossible.
    """
    arch = _arch(n_qpus=3, compute=1, comm=0)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.ccx(0, 1, 2)

    plan = aggregate_remote_operations(mapped, arch)

    assert plan.remote_gates == 1
    assert plan.unschedulable_gates == 1
    assert plan.blocks == ()
    assert plan.epr_pairs == 0


def test_a_wide_gate_is_served_or_not_served_as_a_whole() -> None:
    """Gathering some operands and not others would leave the gate unrunnable.

    The host needs a free port for every foreign operand at once, so a budget
    that covers only one of two teleports serves neither.
    """
    arch = _arch(n_qpus=3, compute=1, comm=1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.ccx(0, 2, 4)

    plan = aggregate_remote_operations(mapped, arch)

    # One port on the host cannot hold both foreign operands.
    assert plan.unschedulable_gates == 1
    assert plan.blocks == ()

    roomier = aggregate_remote_operations(mapped, arch, ports_per_qpu=2)
    assert roomier.unschedulable_gates == 0
    assert [block.protocol for block in roomier.blocks] == ["teleport", "teleport"]
    assert roomier.epr_pairs == 4


def test_a_wide_gate_can_use_another_operands_qpu_as_host() -> None:
    from quport.config import LatencyModel
    from quport.protocol import verify_telegate_equivalence
    from quport.schedule import (
        audit_entanglement_schedule,
        estimate_entanglement_schedule,
    )

    arch = _arch(compute=2, comm=1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.ccx(0, 3, 4)

    plan = aggregate_remote_operations(mapped, arch)
    assert plan.unschedulable_gates == 0
    (transfer,) = plan.blocks
    assert (transfer.protocol, transfer.root_phys, transfer.remote_qpu) == (
        "teleport",
        0,
        1,
    )
    assert plan.epr_pairs == 2
    assert verify_telegate_equivalence(mapped, arch, plan)

    model = LatencyModel()
    summary = estimate_entanglement_schedule(mapped, arch, model, plan=plan)
    assert summary.unschedulable_gates == 0
    assert audit_entanglement_schedule(summary, mapped, arch, model, plan=plan) == ()


def test_symmetric_gates_leave_the_two_e_bit_models_free_to_differ() -> None:
    """Both models are upper bounds, and neither dominates on symmetric gates.

    The agreement pinned by ``test_unbounded_ports_match_hypergraph_ebits`` holds
    when each gate's root is forced. A ``cz`` leaves it free, and the two make
    that choice from different information: packets are built without knowing
    the placement, aggregation knows every operand's QPU. What must still hold
    is that each is a real plan -- no more than the per-gate baseline.
    """
    arch = _arch(n_qpus=3, compute=1, comm=1)
    part = [arch.qpu_of_phys(phys) for phys in range(arch.n_phys)]

    mapped = QuantumCircuit(arch.n_phys)
    mapped.cz(0, 2)
    mapped.cz(2, 4)
    mapped.cz(0, 4)
    mapped.cz(0, 2)

    plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=UNBOUNDED_PORTS)
    hypergraph = ebit_cost(build_distributable_packets(mapped), part, 3)

    assert plan.epr_pairs <= plan.baseline_epr_pairs
    assert hypergraph <= plan.baseline_epr_pairs
