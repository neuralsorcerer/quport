# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from contextlib import nullcontext
from threading import Lock
from typing import cast

import pytest

pytest.importorskip("qiskit")

from qiskit import QuantumCircuit

from quport.architecture import MultiQPUArchitecture
from quport.config import MultiQPUConfig
from quport.metrics import CircuitMetrics, compute_metrics


def _two_qpu_arch() -> MultiQPUArchitecture:
    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    return MultiQPUArchitecture(cfg)


def test_compute_metrics_counts_local_and_remote_operations() -> None:
    arch = _two_qpu_arch()

    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.cx(0, 1)  # local 2q on QPU 0
    qc.cx(0, 3)  # remote 2q across QPU 0 -> QPU 1
    qc.swap(1, 2)  # local swap on QPU 0

    metrics = compute_metrics(qc, arch)

    assert metrics.n_1q == 1
    assert metrics.n_2q == 3
    assert metrics.swaps == 1
    assert metrics.remote_2q == 1


def test_compute_metrics_ignores_barrier_directives() -> None:
    arch = _two_qpu_arch()

    qc = QuantumCircuit(arch.n_phys)
    qc.barrier(0)
    qc.barrier(0, 3)  # spans both QPUs but is a directive, not a remote op
    qc.barrier()

    metrics = compute_metrics(qc, arch)

    assert metrics == CircuitMetrics(
        swaps=0, depth=0, size=0, n_1q=0, n_2q=0, remote_2q=0
    )


def test_compute_metrics_counts_gates_but_not_barriers_in_mixed_circuit() -> None:
    arch = _two_qpu_arch()

    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 1)
    qc.barrier(0, 3)

    metrics = compute_metrics(qc, arch)

    assert metrics.n_2q == 1
    assert metrics.remote_2q == 0


@pytest.mark.parametrize("boxed", [False, True])
def test_compute_metrics_rejects_operations_on_nonphysical_qubits(boxed: bool) -> None:
    arch = _two_qpu_arch()
    circuit = QuantumCircuit(arch.n_phys + 1)
    circuit.x(0)
    assert compute_metrics(circuit, arch).n_1q == 1

    missing_qubit = arch.n_phys
    if boxed:
        with circuit.box():
            circuit.x(missing_qubit)
    else:
        circuit.x(missing_qubit)

    with pytest.raises(ValueError, match="physical qubit index out of range"):
        compute_metrics(circuit, arch)


def test_compute_metrics_accepts_idle_nonphysical_operands_in_a_box() -> None:
    from qiskit.circuit import BoxOp

    arch = _two_qpu_arch()
    body = QuantumCircuit(2)
    body.x(0)
    body.barrier(1)
    circuit = QuantumCircuit(arch.n_phys + 1)
    circuit.append(BoxOp(body), [0, arch.n_phys])

    metrics = compute_metrics(circuit, arch)

    assert metrics.n_1q == 1
    assert metrics.n_2q == metrics.remote_2q == 0


def test_compute_metrics_normalizes_custom_integer_qpu_owners() -> None:
    from quport.config import LatencyModel
    from quport.cost import estimate_cost

    class ScopedQPU(int):
        def __eq__(self, other: object) -> bool:
            return isinstance(other, ScopedQPU) and int(self) == int(other)

        def __ne__(self, other: object) -> bool:
            return not self == other

        __hash__ = int.__hash__

    class CustomArchitecture(MultiQPUArchitecture):
        def qpu_of_phys(self, physical: int) -> int:
            if physical == 1:
                return ScopedQPU(0)
            return super().qpu_of_phys(physical)

    arch = CustomArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cx(1, 2)

    metrics = compute_metrics(circuit, arch)

    assert (metrics.n_2q, metrics.remote_2q) == (2, 1)
    model = LatencyModel(epr_gen=2.0, classical_rtt=3.0, remote_gate_overhead=5.0)
    assert estimate_cost(metrics, model).remote == 10.0


@pytest.mark.parametrize(
    ("owner", "message"),
    [(False, "must return an integer"), (2, "out-of-range QPU 2")],
)
@pytest.mark.parametrize("two_qubit", [False, True])
def test_compute_metrics_checks_active_custom_qpu_owners(
    owner: object, message: str, two_qubit: bool
) -> None:
    class CustomArchitecture(MultiQPUArchitecture):
        def qpu_of_phys(self, physical: int) -> int:
            return cast(int, owner) if physical == 1 else super().qpu_of_phys(physical)

    arch = CustomArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    circuit = QuantumCircuit(2)
    if two_qubit:
        circuit.cx(0, 1)
    else:
        circuit.x(1)

    with pytest.raises(ValueError, match=message):
        compute_metrics(circuit, arch)


def test_deeply_nested_boxes_preserve_counts_and_physical_operands() -> None:
    from sys import getrecursionlimit, setrecursionlimit

    from qiskit.circuit import BoxOp

    from quport.interaction import extract_temporal_twoq_weights, extract_twoq_weights
    from quport.metrics import count_ops

    arch = _two_qpu_arch()
    body = QuantumCircuit(2)
    body.cx(0, 1)
    depth = 160
    for _ in range(depth):
        parent = QuantumCircuit(2)
        parent.append(BoxOp(body), [0, 1], copy=False)
        body = parent
    circuit = QuantumCircuit(arch.n_phys)
    circuit.append(BoxOp(body), [3, 0], copy=False)

    previous_limit = getrecursionlimit()
    try:
        setrecursionlimit(depth)
        counts = count_ops(circuit)
        metrics = compute_metrics(circuit, arch)
        weights = extract_twoq_weights(circuit)
        decayed = extract_temporal_twoq_weights(circuit, decay=0.5, block_operands=True)
    except RecursionError:
        # Formatting the full recursive traceback can compare nested Qiskit
        # circuits, which itself may exhaust the native stack.
        pytest.fail(
            "circuit analysis exceeded the Python recursion limit", pytrace=False
        )
    finally:
        setrecursionlimit(previous_limit)

    assert counts == {"box": depth + 1, "cx": 1}
    assert metrics == CircuitMetrics(
        swaps=0, depth=1, size=1, n_1q=0, n_2q=1, remote_2q=1
    )
    assert weights == {(0, 3): 1}
    assert decayed == {(0, 3): 1.5}


def test_count_ops_tallies_each_instruction_once() -> None:
    from qiskit import QuantumCircuit

    from quport.metrics import count_ops

    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.barrier()
    circuit.h(0)

    assert dict(count_ops(circuit)) == {"h": 2, "cx": 2, "barrier": 1}


def test_compute_cut_sums_only_cross_partition_weight() -> None:
    """`compute_cut` is exported but was never called by the suite.

    It must count an edge exactly when its endpoints sit on different QPUs.
    """
    from quport.metrics import compute_cut

    weights = {(0, 1): 2.0, (1, 2): 5.0, (0, 2): 7.0}

    assert compute_cut(weights, [0, 1, 1]) == pytest.approx(9.0)
    assert compute_cut(weights, [0, 0, 0]) == pytest.approx(0.0)
    assert compute_cut(weights, [0, 1, 2]) == pytest.approx(14.0)
    assert compute_cut({}, [0, 1]) == pytest.approx(0.0)


def test_swaps_is_basis_dependent_and_reads_zero_under_the_default_basis() -> None:
    """Pin the documented `swaps` semantics, which the published numbers rest on.

    The `swaps` metric counts standard SWAP instructions, so the default basis
    -- which has no `swap` -- rewrites
    every routing SWAP into CX gates and leaves `swaps` reading 0. Nothing tested
    that, so adding `swap` to the default basis, or changing how `n_2q` treats it,
    would silently make the documentation false.

    The claim is only meaningful if routing really does insert SWAPs, so this
    transpiles the same circuit twice and compares.
    """
    from qiskit import transpile

    from quport.pipeline import map_and_transpile, random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=5,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        inter_topology="switch",
        optimization_level=1,
    )
    assert "swap" not in cfg.basis_gates

    arch = MultiQPUArchitecture(cfg)
    circuit = random_benchmark_circuit(n_logical=8, depth=8, seed=0)

    result = map_and_transpile(circuit, cfg, seed=0, strategy="balanced")

    # the same routing, but with `swap` kept in the basis so the SWAPs survive
    keeping_swaps = transpile(
        transpile(
            circuit,
            basis_gates=["rz", "sx", "x", "cx"],
            optimization_level=0,
            seed_transpiler=0,
        ),
        coupling_map=arch.build_coupling_map(),
        basis_gates=["rz", "sx", "x", "cx", "swap"],
        optimization_level=cfg.optimization_level,
        layout_method=cfg.layout_method,
        routing_method=cfg.routing_method,
        seed_transpiler=0,
    )
    routing_swaps = sum(
        1 for inst in keeping_swaps.data if inst.operation.name == "swap"
    )

    assert routing_swaps > 0, "expected this circuit to need routing"
    assert result.metrics.swaps == 0
    # the routing cost is not lost: it lands in n_2q as three CX per SWAP
    assert result.metrics.n_2q > 0


@pytest.mark.parametrize("name", ["swap", "logical_swap"])
def test_a_swap_instruction_counts_toward_both_swaps_and_two_qubit_gates(
    name: str,
) -> None:
    """`n_2q` counts every two-qubit instruction, SWAPs included.

    That makes `LatencyModel.swap` an increment over the two-qubit cost rather
    than the total cost of a SWAP, which is what `estimate_cost` assumes. The
    two definitions have to agree, so pin the counting side here.
    """
    from qiskit.circuit.library import SwapGate

    arch = _two_qpu_arch()

    qc = QuantumCircuit(arch.n_phys)
    qc.append(SwapGate().copy(name=name), [0, 1])

    metrics = compute_metrics(qc, arch)

    assert metrics.swaps == 1
    assert metrics.n_2q == 1
    assert metrics.n_1q == 0


def test_custom_gates_named_swap_do_not_add_swap_cost() -> None:
    from quport.config import LatencyModel
    from quport.cost import estimate_cost

    arch = _two_qpu_arch()
    circuit = QuantumCircuit(arch.n_phys)
    one_qubit = QuantumCircuit(1, name="swap")
    one_qubit.x(0)
    two_qubit = QuantumCircuit(2, name="swap")
    two_qubit.cx(0, 1)
    circuit.append(one_qubit.to_gate(), [0])
    circuit.append(two_qubit.to_gate(), [0, 1])
    circuit.swap(0, 1)

    metrics = compute_metrics(circuit, arch)
    assert (metrics.swaps, metrics.n_1q, metrics.n_2q) == (1, 1, 2)
    model = LatencyModel(oneq=1.0, twoq=2.0, swap=4.0)
    assert estimate_cost(metrics, model).local == 9.0


@pytest.mark.parametrize("matrix_hook", ["array", "to_matrix"])
def test_swap_subclass_with_a_custom_matrix_uses_two_qubit_cost(
    matrix_hook: str,
) -> None:
    import numpy as np
    from qiskit.circuit.library import CXGate, SwapGate
    from qiskit.quantum_info import Operator

    from quport.config import LatencyModel
    from quport.cost import estimate_cost

    class AuthoredArray(SwapGate):
        def __array__(self, dtype=None, copy=None):
            return CXGate().__array__(dtype=dtype, copy=copy)

    class AuthoredMatrix(SwapGate):
        def to_matrix(self) -> np.ndarray:
            return CXGate().to_matrix()

    gate_type = AuthoredArray if matrix_hook == "array" else AuthoredMatrix
    gate = gate_type().to_mutable()
    gate.name = "authored_swap"
    gate.label = "authored label"
    arch = _two_qpu_arch()
    circuit = QuantumCircuit(arch.n_phys, metadata={"source": "authored"})
    circuit.append(gate, [0, 1])
    operation = circuit.data[0].operation
    cx_matrix = np.eye(4)[:, [0, 3, 2, 1]]
    np.testing.assert_array_equal(operation.to_matrix(), cx_matrix)
    if matrix_hook == "array":
        np.testing.assert_array_equal(Operator(operation).data, cx_matrix)
    else:
        # The bare Operator lookup still reads the inherited native array.
        np.testing.assert_array_equal(
            Operator(operation).data, np.eye(4)[:, [0, 2, 1, 3]]
        )

    metrics = compute_metrics(circuit, arch)

    assert (metrics.swaps, metrics.n_2q) == (0, 1)
    assert estimate_cost(metrics, LatencyModel(twoq=2.0, swap=4.0)).local == 2.0
    assert (operation.name, operation.label) == ("authored_swap", "authored label")
    assert circuit.metadata == {"source": "authored"}


@pytest.mark.parametrize(("matrix_available", "swaps"), [(True, 1), (False, 0)])
def test_swap_subclass_requires_matching_available_matrices(
    matrix_available: bool, swaps: int
) -> None:
    import numpy as np
    from qiskit.circuit.library import SwapGate
    from qiskit.quantum_info import Operator

    from quport.config import LatencyModel
    from quport.cost import estimate_cost

    class MatrixAdapter(SwapGate):
        def __array__(self, dtype=None, copy=None):
            if not matrix_available:
                raise NotImplementedError("no matrix available")
            return super().__array__(dtype=dtype, copy=copy)

    gate = MatrixAdapter().to_mutable()
    gate.name = "adapted_swap"
    arch = _two_qpu_arch()
    circuit = QuantumCircuit(arch.n_phys)
    circuit.append(gate, [0, 1])
    if matrix_available:
        operation = circuit.data[0].operation
        np.testing.assert_array_equal(
            Operator(operation).data, np.eye(4)[:, [0, 2, 1, 3]]
        )

    metrics = compute_metrics(circuit, arch)

    assert (metrics.swaps, metrics.n_2q) == (swaps, 1)
    assert estimate_cost(metrics, LatencyModel(twoq=2.0, swap=4.0)).local == (
        2.0 + swaps * 4.0
    )


def test_metrics_count_the_gates_inside_control_flow() -> None:
    """Wrapping gates in a ``box`` took remote_2q from 3 to 0, and SWAPs that
    routing placed inside a branch were not counted."""
    from qiskit import QuantumCircuit

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.metrics import compute_metrics, count_ops

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    plain = QuantumCircuit(arch.n_phys, 1)
    boxed = QuantumCircuit(arch.n_phys, 1)
    for _ in range(3):
        plain.cx(2, 5)
        plain.swap(1, 2)
    with boxed.box():
        for _ in range(3):
            boxed.cx(2, 5)
    boxed.measure(0, 0)
    with boxed.if_test((boxed.clbits[0], 1)) as orelse:
        boxed.swap(1, 2)
        boxed.swap(1, 2)
    with orelse:
        boxed.swap(1, 2)

    expected = compute_metrics(plain, arch)
    got = compute_metrics(boxed, arch)

    assert (got.remote_2q, got.n_2q, got.swaps) == (3, 6, 3)
    assert (expected.remote_2q, expected.n_2q, expected.swaps) == (3, 6, 3)
    assert got.n_1q == 1
    assert count_ops(boxed)["swap"] == 3
    assert count_ops(boxed)["if_else"] == 1


@pytest.mark.parametrize(
    ("selector", "counts"),
    [(0, (0, 0, 1)), (2, (1, 0, 3)), (3, (0, 1, 2)), (None, (1, 1, 3))],
)
@pytest.mark.parametrize("computed", [False, True])
def test_constant_switch_selects_work_and_loop_exits(
    selector: int | None, counts: tuple[int, int, int], computed: bool
) -> None:
    from qiskit.circuit.classical import expr, types

    from quport.interaction import extract_twoq_weights
    from quport.metrics import count_ops

    arch = _two_qpu_arch()
    target = arch.block_of_qpu(1).compute[0]
    circuit = QuantumCircuit(arch.n_phys, 2)
    selector_expr = (
        expr.lift(circuit.cregs[0])
        if selector is None
        else expr.Value((selector - int(computed)) % 4, types.Uint(2))
    )
    if computed:
        selector_expr = expr.add(selector_expr, expr.Value(1, types.Uint(2)))
    with circuit.for_loop(range(1)):
        circuit.cx(0, target)
        with circuit.switch(selector_expr) as case:
            with case(0):
                circuit.break_loop()
            with case(1, 2):
                circuit.swap(0, target)
            with case(case.DEFAULT):
                circuit.x(target)
        circuit.cz(0, target)

    metrics = compute_metrics(circuit, arch)
    assert (metrics.swaps, metrics.n_1q, metrics.n_2q) == counts
    assert metrics.remote_2q == counts[-1]
    assert extract_twoq_weights(circuit) == {(0, target): counts[-1]}
    assert count_ops(circuit)["swap"] == count_ops(circuit)["cz"] == 1


def test_a_loop_break_is_not_counted_as_a_gate() -> None:
    """``break_loop`` spans the loop's qubits; it was counted as a remote 2q gate."""
    from qiskit import QuantumCircuit

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.metrics import compute_metrics

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    counts = []
    for jump in (None, "break", "continue"):
        qc = QuantumCircuit(arch.n_phys, 1)
        with qc.for_loop(range(3)):
            qc.x(0)
            qc.x(3)
            qc.measure(0, 0)
            if jump is not None:
                with qc.if_test((qc.clbits[0], 1)):
                    qc.break_loop() if jump == "break" else qc.continue_loop()
        metrics = compute_metrics(qc, arch)
        counts.append((metrics.n_1q, metrics.n_2q, metrics.remote_2q))
    assert counts == [(3, 0, 0)] * 3


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_gate_cost_excludes_unreachable_instructions_after_a_loop_exit(
    jump: str,
) -> None:
    from quport.config import LatencyModel
    from quport.cost import estimate_cost
    from quport.metrics import count_ops

    arch = _two_qpu_arch()

    def build(tail: bool) -> QuantumCircuit:
        circuit = QuantumCircuit(arch.n_phys)
        circuit.cx(0, 1)
        with circuit.for_loop(range(2)):
            circuit.cx(1, 3)
            getattr(circuit, jump)()
            if tail:
                circuit.swap(1, 3)
                circuit.x(3)
        circuit.cx(3, 4)
        return circuit

    plain, padded = build(False), build(True)
    expected = compute_metrics(plain, arch)
    actual = compute_metrics(padded, arch)
    assert (
        actual
        == expected
        == CircuitMetrics(swaps=0, depth=3, size=3, n_1q=0, n_2q=3, remote_2q=1)
    )
    model = LatencyModel(twoq=3, epr_gen=7, swap=5)
    assert estimate_cost(actual, model) == estimate_cost(expected, model)
    assert count_ops(padded)["swap"] == count_ops(padded)["x"] == 1


@pytest.mark.parametrize("boxed", [False, True])
@pytest.mark.parametrize("loop_kind", ["for", "while"])
def test_zero_iteration_loops_do_not_add_gates_or_cost(
    boxed: bool, loop_kind: str
) -> None:
    from qiskit.circuit.classical import expr

    from quport.config import LatencyModel
    from quport.cost import estimate_cost
    from quport.metrics import count_ops

    arch = _two_qpu_arch()
    context = Lock()

    def build(iterations: int | None) -> QuantumCircuit:
        circuit = QuantumCircuit(arch.n_phys, metadata={"context": context})
        circuit.cx(0, 1)
        with circuit.box() if boxed else nullcontext():
            if boxed:
                circuit.x(1)
                circuit.x(3)
            if iterations is not None:
                loop = (
                    circuit.for_loop(range(iterations))
                    if loop_kind == "for"
                    else circuit.while_loop(expr.lift(bool(iterations)))
                )
                with loop:
                    circuit.x(1)
                    circuit.swap(1, 3)
                    circuit.cx(3, 1)
                    if loop_kind == "while":
                        circuit.break_loop()
        circuit.cx(3, 4)
        return circuit

    absent, empty, live = map(build, (None, 0, 1))
    expected = compute_metrics(absent, arch)
    actual = compute_metrics(empty, arch)
    active = compute_metrics(live, arch)

    assert actual == expected
    assert (actual.depth, actual.size) == ((3, 3) if boxed else (1, 2))
    model = LatencyModel(twoq=3, epr_gen=7, swap=5)
    assert estimate_cost(actual, model) == estimate_cost(expected, model)
    assert active.n_1q == expected.n_1q + 1
    assert active.n_2q == expected.n_2q + 2
    assert active.swaps == 1
    assert active.remote_2q == 2
    assert count_ops(empty)[f"{loop_kind}_loop"] == count_ops(empty)["swap"] == 1
    assert empty.metadata["context"] is context


@pytest.mark.parametrize(
    "scope",
    [
        "break_loop",
        "continue_loop",
        "empty_loop",
        "false_while",
        "exhaustive_if",
        "exhaustive_switch",
        "literal_if",
    ],
)
@pytest.mark.parametrize("operands", ["quantum", "classical", "both"])
def test_inactive_operands_do_not_add_depth(scope: str, operands: str) -> None:
    from qiskit.circuit.classical import expr

    from quport.config import LatencyModel
    from quport.cost import estimate_cost
    from quport.metrics import count_ops

    arch = _two_qpu_arch()
    context = Lock()

    def circuit(include_inactive: bool) -> QuantumCircuit:
        qc = QuantumCircuit(arch.n_phys, 2, metadata={"context": context})
        qc.h(0)
        qc.h(0)
        qc.measure(0, 0)

        def inactive_instruction() -> None:
            if operands == "quantum":
                qc.x(0)
            else:
                qc.measure(0 if operands == "both" else 1, 0)

        if scope in ("empty_loop", "false_while"):
            with qc.box():
                qc.x(1)
                if include_inactive:
                    loop = (
                        qc.for_loop(range(0))
                        if scope == "empty_loop"
                        else qc.while_loop(expr.lift(False))
                    )
                    with loop:
                        inactive_instruction()
        elif scope == "literal_if":
            with qc.if_test(expr.lift(True)) as otherwise:
                qc.x(1)
            if include_inactive:
                with otherwise:
                    inactive_instruction()
        else:
            with qc.for_loop(range(2)):
                qc.x(1)
                if scope == "exhaustive_if":
                    with qc.if_test((qc.clbits[1], True)) as otherwise:
                        qc.break_loop()
                    with otherwise:
                        qc.continue_loop()
                elif scope == "exhaustive_switch":
                    with qc.switch(qc.clbits[1]) as case:
                        with case(0):
                            qc.break_loop()
                        with case(1):
                            qc.continue_loop()
                else:
                    getattr(qc, scope)()
                if include_inactive:
                    inactive_instruction()
        qc.x(1)
        return qc

    reference, authored = circuit(False), circuit(True)
    assert (reference.depth(), authored.depth()) == (3, 5)
    authored_block = authored.data[3]
    assert (authored.qubits[0] in authored_block.qubits) is (operands != "classical")
    assert (authored.clbits[0] in authored_block.clbits) is (operands != "quantum")
    inactive_name = "x" if operands == "quantum" else "measure"
    assert count_ops(authored)[inactive_name] == count_ops(reference)[inactive_name] + 1
    actual = compute_metrics(authored, arch)
    expected = compute_metrics(reference, arch)
    assert actual == expected == CircuitMetrics(0, 3, 5, 5, 0, 0)
    model = LatencyModel()
    assert estimate_cost(actual, model) == estimate_cost(expected, model)
    assert authored.metadata["context"] is context
    assert authored.data[3] == authored_block


@pytest.mark.parametrize(
    "preserved", ["gate", "barrier", "unused_formal", "custom_box"]
)
def test_depth_retains_other_quantum_operands(preserved: str) -> None:
    from qiskit.circuit import BoxOp

    class AuthoredBox(BoxOp):
        pass

    arch = _two_qpu_arch()
    circuit = QuantumCircuit(arch.n_phys)
    for _ in range(3):
        circuit.h(0)
    body = QuantumCircuit(2)
    body.x(1)
    if preserved == "gate":
        body.x(0)
    elif preserved == "barrier":
        body.barrier(0)
    if preserved != "unused_formal":
        with body.for_loop(range(0)):
            body.x(0)
    operation = (AuthoredBox if preserved == "custom_box" else BoxOp)(body)
    circuit.append(operation, [0, 1])
    circuit.x(1)

    assert compute_metrics(circuit, arch).depth == circuit.depth() == 5


@pytest.mark.parametrize(
    "preserved", ["predicate", "indexed_predicate", "unused_formal", "custom_box"]
)
def test_depth_retains_other_classical_operands(preserved: str) -> None:
    from qiskit.circuit import BoxOp
    from qiskit.circuit.classical import expr

    class AuthoredBox(BoxOp):
        pass

    arch = _two_qpu_arch()
    qc = QuantumCircuit(arch.n_phys, 2)
    qc.h(0)
    qc.h(0)
    high = int(preserved in ("indexed_predicate", "unused_formal"))
    qc.measure(0, high)
    if preserved in ("predicate", "indexed_predicate"):
        condition = (
            expr.index(qc.cregs[0], 0)
            if preserved == "indexed_predicate"
            else (qc.clbits[0], True)
        )
        with qc.if_test(condition):
            qc.x(1)
            with qc.for_loop(range(0)):
                qc.measure(1, high)
    else:
        body = QuantumCircuit(1, 2)
        body.x(0)
        with body.for_loop(range(0)):
            body.measure(0, 0)
        operation = (AuthoredBox if preserved == "custom_box" else BoxOp)(body)
        qc.append(operation, [1], qc.clbits)
    qc.x(1)

    assert compute_metrics(qc, arch).depth == qc.depth() == 5
