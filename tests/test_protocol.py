# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("qiskit")

from qiskit import QuantumCircuit, qasm3

from quport.aggregation import AggregationPlan, RemoteBlock, aggregate_remote_operations
from quport.architecture import MultiQPUArchitecture
from quport.compiler import compile_distributed
from quport.config import MultiQPUConfig
from quport.pipeline import random_benchmark_circuit
from quport.protocol import (
    MAX_VERIFIABLE_QUBITS,
    build_telegate_circuit,
    verify_telegate_equivalence,
)


def _arch(*, n_qpus: int = 2, compute: int = 3, comm: int = 1) -> MultiQPUArchitecture:
    return MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=n_qpus,
            compute_qubits_per_qpu=compute,
            comm_qubits_per_qpu=comm,
            intra_topology="clique",
            inter_topology="switch",
        )
    )


def test_expansion_of_a_single_block_has_the_expected_shape() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.cx(0, 4)
    qc.rz(0.4, 0)  # diagonal on the root: the copy survives
    qc.cx(0, 5)

    program = build_telegate_circuit(qc, arch)

    assert program.blocks == 1
    assert program.epr_pairs == 1
    assert program.n_data == arch.n_phys
    assert program.n_ancillas == 2  # one cat copy plus one recycled EPR helper
    assert program.measured is False
    assert program.unschedulable_gates == 0

    counts = program.circuit.count_ops()
    # entangler h(a) + reset h(a) + disentangler h(b) + reset h(b), plus the
    # circuit's own h on the root.
    assert counts["h"] == 5
    assert counts["cz"] == 1
    assert "measure" not in counts


@pytest.mark.parametrize("cached_definition", [False, True])
def test_native_pauli_word_reuses_a_cat_copy(cached_definition: bool) -> None:
    from qiskit.circuit.library import PauliGate

    arch = _arch(compute=1)
    circuit = QuantumCircuit(arch.n_phys)
    gate = PauliGate("XZ")
    if cached_definition:
        assert gate.definition is not None
    circuit.append(gate, [0, 2])
    circuit.cx(0, 2)

    plan = aggregate_remote_operations(circuit, arch)
    assert plan.epr_pairs == 1
    assert len(plan.blocks) == 1
    assert plan.blocks[0].protocol == "cat"
    assert plan.blocks[0].gate_indices == (0, 1)
    assert verify_telegate_equivalence(circuit, arch, plan)


def test_native_pauli_word_with_a_replaced_definition_refuses_a_cat_plan() -> None:
    from qiskit.circuit.library import PauliGate

    arch = _arch(compute=1)
    circuit = QuantumCircuit(arch.n_phys)
    circuit.append(PauliGate("XZ"), [0, 2])
    circuit.cx(0, 2)
    plan = aggregate_remote_operations(circuit, arch)

    gate = PauliGate("XZ")
    replacement = QuantumCircuit(2)
    replacement.x(0)
    gate.definition = replacement
    circuit.data[0] = circuit.data[0].replace(operation=gate)

    with pytest.raises(ValueError, match="not diagonal"):
        build_telegate_circuit(circuit, arch, plan)


@pytest.mark.parametrize("form", ["single", "anticommuting", "controlled"])
def test_both_verifiers_use_stable_large_matrix_evolution(form: str) -> None:
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys)
    words = ["X", "Z"] if form == "single" else ["XX", "ZI"]
    evolution = PauliEvolutionGate(
        SparsePauliOp(words), time=1e16, synthesis=MatrixExponential()
    )
    if form == "single":
        mapped.append(evolution, [0])
    elif form == "anticommuting":
        mapped.append(evolution, [0, 3])
    else:
        mapped.append(
            AnnotatedOperation(evolution, [ControlModifier(1, 0), InverseModifier()]),
            [1, 0, 3],
        )
    mapped.cx(0, 3)

    program = split_into_qpus(mapped, arch)
    assert verify_telegate_equivalence(mapped, arch)
    assert verify_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )


def test_verification_respects_sdk_semantics_for_a_replaced_evolution_definition() -> (
    None
):
    from qiskit.circuit import Gate
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=1, comm=0)
    actual = QuantumCircuit(1)
    actual.x(0)
    evolution = PauliEvolutionGate(
        SparsePauliOp(["X", "Z"]), time=1e16, synthesis=MatrixExponential()
    )
    evolution.definition = actual
    mapped = QuantumCircuit(1)
    mapped.append(evolution, [0])

    assert verify_distributed_program(mapped, {0: actual}, [], arch) is (
        PauliEvolutionGate.to_matrix is Gate.to_matrix
    )


def test_verification_keeps_stable_angles_after_the_sdk_caches_a_definition() -> None:
    from fractions import Fraction
    from math import cos, sin

    import numpy as np
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=2, comm=0)
    time, weight = 1e16, 0.3
    evolution = PauliEvolutionGate(
        SparsePauliOp.from_list([("ZZ", weight)]), time, synthesis=MatrixExponential()
    )
    assert evolution.definition.data[0].operation.name == "hamiltonian"
    mapped = QuantumCircuit(2)
    mapped.append(evolution, mapped.qubits)

    rounded = time * weight
    correction = float(Fraction(time) * Fraction(weight) - Fraction(rounded))
    phase = complex(cos(rounded), -sin(rounded)) * complex(
        cos(correction), -sin(correction)
    )
    expected = QuantumCircuit(2)
    expected.unitary(
        np.diag([phase, phase.conjugate(), phase.conjugate(), phase]), expected.qubits
    )
    assert verify_distributed_program(mapped, {0: expected}, [], arch, atol=1e-12)


@pytest.mark.parametrize("change", ["generator", "time"])
def test_verification_checks_that_a_cached_hamiltonian_matches_the_evolution(
    change: str,
) -> None:
    from math import nextafter

    from qiskit.circuit import Gate
    from qiskit.circuit.library import HamiltonianGate, PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=2, comm=0)
    time, weight = 1e16, 0.3
    evolution = PauliEvolutionGate(
        SparsePauliOp.from_list([("ZZ", weight)]), time, synthesis=MatrixExponential()
    )
    shifted = nextafter(weight, 1.0) if change == "generator" else weight
    new_time = time if change == "generator" else nextafter(time, 0.0)
    actual = QuantumCircuit(2)
    actual.append(
        HamiltonianGate(
            SparsePauliOp.from_list([("ZZ", shifted)]).to_matrix(), new_time
        ),
        actual.qubits,
    )
    evolution.definition = actual
    mapped = QuantumCircuit(2)
    mapped.append(evolution, mapped.qubits)

    assert verify_distributed_program(mapped, {0: actual}, [], arch, atol=1e-12) is (
        PauliEvolutionGate.to_matrix is Gate.to_matrix
    )


@pytest.mark.parametrize("form", ["direct", "gate_definition", "nested_annotation"])
def test_verification_checks_the_phase_of_a_large_controlled_matrix_evolution(
    form: str,
) -> None:
    import math

    import numpy as np
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        Gate,
        InverseModifier,
    )
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=3, comm=0)
    time = 1e16
    evolution = PauliEvolutionGate(
        SparsePauliOp.from_list([("XX", 3.0), ("ZI", 4.0), ("II", 0.125)]),
        time=time,
        synthesis=MatrixExponential(),
    )
    added_phase = 0.0
    base: Gate = evolution
    if form != "direct":
        added_phase = 0.3125
        body = QuantumCircuit(2, global_phase=added_phase)
        body.append(evolution, body.qubits)
        base = body.to_gate()
    if form == "nested_annotation":
        controlled = AnnotatedOperation(base, ControlModifier(1, 0))
        operation = AnnotatedOperation(controlled, InverseModifier())
    else:
        operation = AnnotatedOperation(base, [ControlModifier(1, 0), InverseModifier()])
    mapped = QuantumCircuit(3)
    mapped.append(operation, mapped.qubits)

    # XX and ZI anticommute, so the exact norm is 5. A dense reference is
    # easy to build without asking the SDK to exponentiate a large matrix.
    normalized = (3 * Pauli("XX").to_matrix() + 4 * Pauli("ZI").to_matrix()) / 5
    angle = 5 * time
    inverse = math.cos(angle) * np.eye(4) + 1j * math.sin(angle) * normalized
    phase_angle = time / 8
    phase = complex(math.cos(phase_angle), math.sin(phase_angle))
    phase *= complex(math.cos(added_phase), -math.sin(added_phase))
    matrix = np.eye(8, dtype=complex)
    matrix[::2, ::2] = phase * inverse
    actual = QuantumCircuit(3)
    actual.unitary(matrix, [0, 1, 2])
    assert verify_distributed_program(mapped, {0: actual}, [], arch)

    matrix[::2, ::2] = inverse
    missing_phase = QuantumCircuit(3)
    missing_phase.unitary(matrix, [0, 1, 2])
    assert not verify_distributed_program(mapped, {0: missing_phase}, [], arch)


def test_integer_power_verification_respects_the_sdk_matrix_and_definition_order() -> (
    None
):
    from qiskit.circuit import AnnotatedOperation, ControlModifier, Gate, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.protocol import verify_distributed_program

    evolution = PauliEvolutionGate(
        SparsePauliOp(["Z"]), time=0.2, synthesis=MatrixExponential()
    )
    replacement = QuantumCircuit(1)
    replacement.x(0)
    evolution.definition = replacement
    operation = AnnotatedOperation(
        evolution, [ControlModifier(1, 0), PowerModifier(47)]
    )

    mapped = QuantumCircuit(2)
    mapped.append(operation, mapped.qubits)
    expected = mapped.copy_empty_like()
    if PauliEvolutionGate.to_matrix is Gate.to_matrix:
        # The definition supplies X; the odd power preserves it.
        expected.cx(0, 1, ctrl_state=0)
    else:
        # Z evolution is an RZ rotation with twice the evolution time.
        expected.crz(2 * 0.2 * 47, 0, 1, ctrl_state=0)
    arch = _arch(n_qpus=1, compute=2, comm=0)
    assert verify_distributed_program(mapped, {0: expected}, [], arch)


def test_small_annotation_keeps_a_custom_matrix_over_its_definition() -> None:
    from qiskit.circuit import AnnotatedOperation, ControlModifier, Gate
    from qiskit.circuit.library import PauliEvolutionGate, ZGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.protocol import verify_distributed_program

    class CustomMatrixGate(Gate):
        def to_matrix(self):
            return ZGate().to_matrix()

    arch = _arch(n_qpus=1, compute=2, comm=0)
    base = CustomMatrixGate("custom", 1, [])
    definition = QuantumCircuit(1)
    definition.append(
        PauliEvolutionGate(
            SparsePauliOp(["X", "Z"]), time=1e16, synthesis=MatrixExponential()
        ),
        definition.qubits,
    )
    base.definition = definition
    mapped = QuantumCircuit(2)
    mapped.append(AnnotatedOperation(base, ControlModifier(1)), mapped.qubits)
    expected = QuantumCircuit(2)
    expected.cz(0, 1)
    assert verify_distributed_program(mapped, {0: expected}, [], arch)


@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("matrix_kind", ["method", "bare-array", "fallback"])
def test_verifiers_check_a_fallback_only_when_the_matrix_is_unavailable(
    annotated: bool, matrix_kind: str
) -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, ControlModifier, Gate
    from qiskit.circuit.library import XGate
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info import Operator

    from quport.protocol import verify_distributed_program

    class MatrixGate(Gate):
        def to_matrix(self):
            if matrix_kind == "method":
                return XGate().to_matrix()
            raise QiskitError("use the fallback definition")

    class ArrayGate(MatrixGate):
        def __array__(self, dtype=None, copy=None):
            return np.asarray(XGate(), dtype=dtype)

    width = 2 if annotated else 1
    arch = _arch(n_qpus=1, compute=width, comm=0)
    gate_type = ArrayGate if matrix_kind == "bare-array" else MatrixGate
    gate = gate_type("matrix_or_reset", 1, [])
    fallback = QuantumCircuit(1)
    fallback.reset(0)
    gate.definition = fallback
    mapped = QuantumCircuit(width)
    expected = mapped.copy_empty_like()
    if annotated:
        mapped.append(AnnotatedOperation(gate, ControlModifier(1)), mapped.qubits)
        expected.cx(0, 1)
    else:
        mapped.append(gate, [0])
        expected.x(0)

    if matrix_kind == "method" or (matrix_kind == "bare-array" and annotated):
        np.testing.assert_array_equal(Operator(mapped).data, Operator(expected).data)
        assert verify_telegate_equivalence(mapped, arch)
        assert verify_distributed_program(mapped, {0: expected}, (), arch)
        different = expected.copy_empty_like()
        assert not verify_distributed_program(mapped, {0: different}, (), arch)
    else:
        with pytest.raises(ValueError, match="mid-circuit reset"):
            verify_telegate_equivalence(mapped, arch)
        with pytest.raises(ValueError, match="mid-circuit reset"):
            verify_distributed_program(mapped, {0: expected}, (), arch)


@pytest.mark.parametrize("renamed", [False, True])
def test_verifiers_check_the_fallback_of_a_renamed_unitary(renamed: bool) -> None:
    from qiskit.circuit.library import UnitaryGate, XGate
    from qiskit.exceptions import QiskitError

    from quport.protocol import verify_distributed_program

    class FallbackUnitary(UnitaryGate):
        def to_matrix(self):
            raise QiskitError("use the fallback definition")

    arch = _arch(n_qpus=1, compute=1, comm=0)
    gate = FallbackUnitary(XGate().to_matrix())
    fallback = QuantumCircuit(1)
    fallback.reset(0)
    gate.definition = fallback
    if renamed:
        gate.name = "renamed_with_reset"
    mapped = QuantumCircuit(1)
    mapped.append(gate, [0])
    expected = QuantumCircuit(1)
    expected.x(0)
    if renamed:
        with pytest.raises(ValueError, match="mid-circuit reset"):
            verify_telegate_equivalence(mapped, arch)
        with pytest.raises(ValueError, match="program containing reset"):
            verify_distributed_program(expected, {0: mapped}, (), arch)
    else:
        assert verify_telegate_equivalence(mapped, arch)
        assert verify_distributed_program(expected, {0: mapped}, (), arch)


@pytest.mark.parametrize("annotated", [False, True])
def test_matrix_only_gate_does_not_need_to_build_a_definition(annotated: bool) -> None:
    from qiskit.circuit import AnnotatedOperation, ControlModifier, Gate
    from qiskit.circuit.library import XGate
    from qiskit.exceptions import QiskitError

    from quport.protocol import verify_distributed_program

    class MatrixOnlyGate(Gate):
        def to_matrix(self):
            return XGate().to_matrix()

        def _define(self):
            raise QiskitError("this operation only implements a matrix")

    width = 2 if annotated else 1
    arch = _arch(n_qpus=1, compute=width, comm=0)
    mapped, expected = QuantumCircuit(width), QuantumCircuit(width)
    gate = MatrixOnlyGate("matrix_only", 1, [])
    if annotated:
        mapped.append(AnnotatedOperation(gate, ControlModifier(1)), mapped.qubits)
        expected.cx(0, 1)
    else:
        mapped.append(gate, [0])
        expected.x(0)

    assert verify_telegate_equivalence(mapped, arch)
    assert verify_distributed_program(expected, {0: mapped}, (), arch)


@pytest.mark.parametrize("source", ["ordinary", "marked-array", "stored-array"])
def test_verifiers_reject_a_nonunitary_matrix_before_comparing_fidelity(
    source: str,
) -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, Gate, InverseModifier
    from qiskit.circuit.library import SGate, UnitaryGate, XGate

    from quport.protocol import verify_distributed_program

    class NonunitaryGate(Gate):
        def to_matrix(self):
            return 2 * XGate().to_matrix()

    def nonunitary_array(self, dtype=None, copy=None):
        return np.array(2 * XGate().to_matrix(), dtype=dtype)

    class MarkedArray(SGate):
        __array__ = nonunitary_array

    class StoredArray(UnitaryGate):
        __array__ = nonunitary_array

    arch = _arch(n_qpus=1, compute=1, comm=0)
    mapped, expected = QuantumCircuit(1), QuantumCircuit(1)
    if source == "ordinary":
        mapped.append(NonunitaryGate("scaled_matrix", 1, []), [0])
    else:
        base = (
            MarkedArray()
            if source == "marked-array"
            else StoredArray(XGate().to_matrix())
        )
        mapped.append(AnnotatedOperation(base, InverseModifier()), [0])
    expected.x(0)

    with pytest.raises(ValueError, match="not unitary"):
        verify_telegate_equivalence(mapped, arch)
    with pytest.raises(ValueError, match="not unitary"):
        verify_distributed_program(expected, {0: mapped}, (), arch)


@pytest.mark.parametrize("raises", [False, True])
def test_small_annotation_lowers_a_definition_when_a_custom_matrix_is_unavailable(
    raises: bool,
) -> None:
    from fractions import Fraction
    from math import cos, sin

    import numpy as np
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        Gate,
        InverseModifier,
    )
    from qiskit.circuit.library import HamiltonianGate
    from qiskit.exceptions import QiskitError

    from quport.protocol import verify_distributed_program

    class DefinitionMatrixGate(Gate):
        def to_matrix(self):
            if raises:
                raise QiskitError("use the gate definition")
            return None

    time = 1e16
    eigenvalues = [0.3, -0.45]
    body = QuantumCircuit(1)
    body.append(HamiltonianGate(np.diag(eigenvalues), time), [0])
    base = DefinitionMatrixGate("evolution_wrapper", 1, [])
    base.definition = body
    mapped = QuantumCircuit(2)
    mapped.append(
        AnnotatedOperation(base, [ControlModifier(1, 0), InverseModifier()]),
        mapped.qubits,
    )

    phases = []
    for value in eigenvalues:
        rounded = time * value
        residual = float(Fraction(time) * Fraction(value) - Fraction(rounded))
        phases.append(
            complex(cos(rounded), sin(rounded)) * complex(cos(residual), sin(residual))
        )
    matrix = np.eye(4, dtype=complex)
    matrix[::2, ::2] = np.diag(phases)
    expected = QuantumCircuit(2)
    expected.unitary(matrix, expected.qubits)

    arch = _arch(n_qpus=1, compute=2, comm=0)
    assert verify_distributed_program(mapped, {0: expected}, [], arch, atol=1e-12)
    assert not verify_distributed_program(mapped, {0: QuantumCircuit(2)}, [], arch)


@pytest.mark.parametrize(
    "control_state, overflow, cached",
    [(None, False, False), (0, False, False), (1, True, False), (0, False, True)],
)
def test_large_diagonal_hamiltonian_reduces_each_eigenvalue_before_rounding(
    control_state: int | None, overflow: bool, cached: bool
) -> None:
    from fractions import Fraction
    from math import cos, ldexp, sin

    import numpy as np
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import HamiltonianGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    if overflow:
        time = ldexp(1.0, 1023)
        eigenvalues = [2.0, -2.0, 1.0, 0.5]
        half_phase = complex(cos(time / 2), -sin(time / 2))
        phases = [half_phase**exponent for exponent in (4, -4, 2, 1)]
    else:
        time = 1e16
        eigenvalues = [0.3, -0.45, 0.1, -0.2]
        phases = []
        for value in eigenvalues:
            rounded = time * value
            correction = float(Fraction(time) * Fraction(value) - Fraction(rounded))
            phases.append(
                complex(cos(rounded), -sin(rounded))
                * complex(cos(correction), -sin(correction))
            )

    evolution = HamiltonianGate(np.diag(eigenvalues), time)
    if cached:
        assert evolution.definition.data[0].operation.name == "unitary"
    if control_state is None:
        mapped = QuantumCircuit(2)
        mapped.append(evolution, mapped.qubits)
        matrix = np.diag(phases)
    else:
        mapped = QuantumCircuit(3)
        mapped.append(
            AnnotatedOperation(
                evolution, [ControlModifier(1, control_state), InverseModifier()]
            ),
            mapped.qubits,
        )
        matrix = np.eye(8, dtype=complex)
        active = slice(control_state, None, 2)
        matrix[active, active] = np.diag(np.conjugate(phases))

    compiled = _translate_to_basis(mapped, ("u", "cx"), seed=0)
    np.testing.assert_allclose(Operator(compiled).data, matrix, rtol=0, atol=1e-13)

    arch = _arch(n_qpus=1, compute=mapped.num_qubits, comm=0)
    expected = QuantumCircuit(mapped.num_qubits)
    expected.unitary(matrix, expected.qubits)
    assert verify_distributed_program(mapped, {0: expected}, [], arch, atol=1e-12)
    assert verify_telegate_equivalence(mapped, arch, atol=1e-12)


def test_large_diagonal_hamiltonian_keeps_a_custom_compiler_definition() -> None:
    import numpy as np
    from qiskit.circuit.library import HamiltonianGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis

    evolution = HamiltonianGate(np.diag([0.3, -0.45]), 1e16)
    definition = QuantumCircuit(1)
    definition.unitary([[1, 0], [0, -1]], [0])
    evolution.definition = definition
    circuit = QuantumCircuit(1)
    circuit.append(evolution, [0])

    lowered = _translate_to_basis(circuit, ("u", "cx"), seed=0)
    np.testing.assert_allclose(
        Operator(lowered).data, Operator(definition).data, atol=1e-14
    )


@pytest.mark.parametrize("sector_split", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_verification_of_a_wide_matrix_evolution_avoids_dense_rotations(
    monkeypatch: pytest.MonkeyPatch, sector_split: bool, wrapped: bool
) -> None:
    from math import cos, sin, sqrt

    import numpy as np
    from qiskit.circuit import AnnotatedOperation, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=12, comm=0)
    mapped = QuantumCircuit(12)
    words = ["IZX", "ZZX", "IIZ"] if sector_split else ["IXX", "IZI"]
    evolution = PauliEvolutionGate(
        SparsePauliOp(["I" * 9 + word for word in words]),
        time=1e16,
        synthesis=MatrixExponential(),
    )
    operation = evolution
    if wrapped:
        definition = mapped.copy_empty_like()
        definition.append(operation, definition.qubits)
        operation = definition.to_gate()
    mapped.append(operation, mapped.qubits)

    def unexpected_matrix(self: PauliEvolutionGate) -> None:
        raise AssertionError("verification formed a full-width evolution matrix")

    monkeypatch.setattr(PauliEvolutionGate, "to_matrix", unexpected_matrix)
    monkeypatch.setattr(AnnotatedOperation, "to_matrix", unexpected_matrix)
    assert verify_telegate_equivalence(mapped, arch)

    mapped.data[0] = mapped.data[0].replace(
        operation=AnnotatedOperation(operation, [PowerModifier(0.5)])
    )
    if wrapped:
        with pytest.raises(ValueError, match="without building a dense matrix"):
            verify_telegate_equivalence(mapped, arch)
        return

    if sector_split:
        expected = np.zeros((8, 8), dtype=complex)
        x, z = Pauli("X").to_matrix(), Pauli("Z").to_matrix()
        for state in range(4):
            # Z on qubit 2 selects the X coefficient, whose sign comes
            # from qubit 1. The two half-arguments were reduced independently.
            weight = 2 * (-1) ** state if state < 2 else 0
            phase = 0.91855084014952 if weight else 1.1237126245811833
            axis = (weight * x + z) / sqrt(1 + weight**2)
            pair = slice(2 * state, 2 * state + 2)
            expected[pair, pair] = cos(phase) * np.eye(2) - 1j * sin(phase) * axis
    else:
        # Half the principal argument of exp(i * 10**16 * sqrt(2)), evaluated
        # independently at 120 decimal digits. The two Pauli terms anticommute.
        phase = 0.5462852569936038
        axis = (Pauli("XX").to_matrix() + Pauli("ZI").to_matrix()) / sqrt(2)
        expected = cos(phase) * np.eye(4) - 1j * sin(phase) * axis
    reference = mapped.copy_empty_like()
    reference.unitary(expected, [0, 1, 2] if sector_split else [0, 1])

    assert verify_telegate_equivalence(mapped, arch)
    assert verify_distributed_program(mapped, {0: reference}, (), arch, atol=1e-12)
    assert not verify_distributed_program(
        mapped, {0: reference.inverse()}, (), arch, atol=1e-12
    )


@pytest.mark.parametrize(
    ("coefficient", "duration", "integer_power", "phase"),
    [
        (8e16, 0.125, None, 0.8544602842014353 - 0.519516720349213j),
        (1e5, 1.0, 10**4 + 1, 0.9862639310580547 + 0.1651770513537305j),
    ],
)
def test_wide_fractional_pauli_evolution_uses_the_generator_scale(
    monkeypatch: pytest.MonkeyPatch,
    coefficient: float,
    duration: float,
    integer_power: int | None,
    phase: complex,
) -> None:
    from math import sqrt

    import numpy as np
    from qiskit.circuit import AnnotatedOperation, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Pauli, SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=12, comm=0)
    mapped = QuantumCircuit(12)
    terms = [("I" * 10 + word, coefficient) for word in ("XX", "ZI")]
    if integer_power is None:
        generator = SparsePauliOp.from_list(terms)
        modifiers = []
    else:
        generator = [SparsePauliOp.from_list([term]) for term in terms]
        modifiers = [PowerModifier(integer_power)]
    evolution = PauliEvolutionGate(
        generator, time=duration, synthesis=MatrixExponential()
    )
    modifiers.append(PowerModifier(0.5))
    mapped.append(AnnotatedOperation(evolution, modifiers), mapped.qubits)

    # Independent 150-digit references for the ordered powers of the two
    # eigenvalues of an anticommuting sum, restricted to the active wires.
    axis = (Pauli("XX").to_matrix() + Pauli("ZI").to_matrix()) / sqrt(2)
    reference = mapped.copy_empty_like()
    reference.unitary(phase.real * np.eye(4) + 1j * phase.imag * axis, [0, 1])

    def unexpected_matrix(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("verification formed a full-width evolution matrix")

    monkeypatch.setattr(PauliEvolutionGate, "to_matrix", unexpected_matrix)
    monkeypatch.setattr(AnnotatedOperation, "to_matrix", unexpected_matrix)
    monkeypatch.setattr(SparsePauliOp, "to_matrix", unexpected_matrix)

    assert verify_distributed_program(mapped, {0: reference}, (), arch, atol=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_expansion_reproduces_the_mapped_circuit(seed: int) -> None:
    """The emitted protocol must compute exactly what the mapped circuit does.

    This is the empirical check behind the whole entanglement stack: the data
    qubits must come out right and the ancillas must be returned to |0>.
    """
    cfg = MultiQPUConfig(
        n_qpus=2 + seed % 2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        optimization_level=0,
    )
    qc = random_benchmark_circuit(min(cfg.total_physical_qubits(), 5), 6, seed)
    result = compile_distributed(qc, cfg, seed=seed)
    arch = MultiQPUArchitecture(cfg)

    assert verify_telegate_equivalence(result.physical_circuit, arch, seed=seed)


def test_verification_fails_when_a_block_spans_a_non_diagonal_root_gate() -> None:
    """The diagonality rule is load-bearing, not a conservative guess.

    A hand-built plan that keeps one cat copy live across an ``X`` on its root
    is exactly what :mod:`quport.aggregation` refuses to emit. Feeding it in
    anyway leaves the cat copy in |1>, giving zero joint fidelity.
    """
    arch = _arch(compute=2)
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.cx(0, 3)
    qc.x(0)
    qc.cx(0, 3)

    honest = aggregate_remote_operations(qc, arch)
    assert [block.gate_indices for block in honest.blocks] == [(1,), (3,)]
    assert verify_telegate_equivalence(qc, arch, honest)

    forced = AggregationPlan(
        blocks=(
            RemoteBlock(
                protocol="cat",
                root_phys=0,
                root_qpu=0,
                remote_qpu=1,
                gate_indices=(1, 3),
                epr_pairs=1,
            ),
        ),
        remote_gates=2,
        epr_pairs=1,
        baseline_epr_pairs=2,
        unschedulable_gates=0,
        evictions=0,
        peak_cat_copies=(0, 1),
    )
    assert not verify_telegate_equivalence(qc, arch, forced)
    assert not verify_telegate_equivalence(qc, arch, forced, atol=0.99)
    for coherent in (False, True):
        with pytest.raises(ValueError, match=r"cat copy.*instruction 2 \(x\)"):
            build_telegate_circuit(qc, arch, forced, coherent=coherent)


@pytest.mark.parametrize("global_barrier", [False, True])
def test_diagonal_root_gates_inside_a_block_are_safe(global_barrier: bool) -> None:
    """Rz/T/S/CZ-control traffic on the root must not disturb the copy."""
    from qiskit.circuit import Barrier

    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.h(1)
    qc.cx(0, 4)
    qc.rz(0.7, 0)
    qc.t(0)
    qc.cz(0, 1)  # the root acts as a control: still diagonal
    if global_barrier:
        qc.append(Barrier(0, label="sync root"), [])
    else:
        qc.barrier(0, label="sync root")
    qc.cx(0, 5)

    plan = aggregate_remote_operations(qc, arch)

    assert len(plan.blocks) == 1
    assert plan.blocks[0].gate_indices == (2, 7)
    assert verify_telegate_equivalence(qc, arch, plan)

    expanded = build_telegate_circuit(qc, arch, plan).circuit
    barrier = next(inst for inst in expanded.data if inst.operation.name == "barrier")
    assert barrier.operation.label == "sync root"
    data_operands = list(range(arch.n_phys)) if global_barrier else [0]
    assert [expanded.find_bit(qubit).index for qubit in barrier.qubits] == [
        *data_operands,
        arch.n_phys,
    ]
    written_barrier = next(
        line
        for line in qasm3.dumps(expanded).splitlines()
        if line.startswith("barrier ")
    )
    assert "cat[0]" in written_barrier


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.parametrize(("duration", "delay_qubit"), [(17, 0), (0, 0), (17, 1)])
@pytest.mark.parametrize("derived", [False, True])
def test_protocol_delay_orders_every_live_copy_of_the_delayed_root(
    coherent: bool, duration: int, delay_qubit: int, derived: bool
) -> None:
    from qiskit.circuit import Delay
    from qiskit.converters import circuit_to_dag

    class AuthoredDelay(Delay):
        pass

    arch = _arch(n_qpus=3, compute=2, comm=2)
    targets = [arch.block_of_qpu(qpu).compute[0] for qpu in (1, 2)]
    mapped = QuantumCircuit(arch.n_phys)
    for target in targets:
        mapped.cx(0, target)
    delay_type = AuthoredDelay if derived else Delay
    mapped.append(delay_type(duration), [delay_qubit])
    for target in targets:
        mapped.cx(0, target)

    plan = aggregate_remote_operations(mapped, arch)
    assert {block.gate_indices for block in plan.blocks} == {(0, 3), (1, 4)}
    assert all(
        block.protocol == "cat" and block.root_phys == 0 for block in plan.blocks
    )
    circuit = build_telegate_circuit(mapped, arch, plan, coherent=coherent).circuit
    dag = circuit_to_dag(circuit)
    (delay,) = dag.op_nodes(Delay)
    assert delay.qargs == (circuit.qubits[delay_qubit],)
    assert delay.op.duration == duration

    waits_for_copies = bool(duration) and delay_qubit == 0
    gates = tuple(dag.topological_op_nodes())
    for target in targets:
        earlier, later = (
            gate
            for gate in gates
            if gate.name == "cx" and gate.qargs[1] == circuit.qubits[target]
        )
        assert (earlier in dag.ancestors(delay)) is waits_for_copies
        assert (delay in dag.ancestors(later)) is waits_for_copies


def test_teleport_block_round_trips_the_operand() -> None:
    arch = _arch(compute=2)
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.h(3)
    qc.swap(0, 3)  # no diagonal operand: served by a teleport round trip

    plan = aggregate_remote_operations(qc, arch)

    assert [block.protocol for block in plan.blocks] == ["teleport"]
    program = build_telegate_circuit(qc, arch, plan)
    assert program.epr_pairs == 2
    assert verify_telegate_equivalence(qc, arch, plan)


@pytest.mark.parametrize("coherent", [False, True])
def test_multiple_concurrent_blocks_recycle_ancillas(coherent: bool) -> None:
    arch = _arch(comm=2)
    qc = QuantumCircuit(arch.n_phys)
    for _ in range(3):
        qc.cx(0, 5)
        qc.cx(1, 6)
        qc.cx(0, 5)
        qc.cx(1, 6)
        qc.x(0)
        qc.x(1)

    plan = aggregate_remote_operations(qc, arch)
    program = build_telegate_circuit(qc, arch, plan, coherent=coherent)

    # Six blocks, but never more than two copies live at once, so the expansion
    # stays narrow instead of allocating one ancilla per block.
    assert program.blocks == 6
    assert program.n_ancillas == 3
    assert program.circuit.num_qubits == arch.n_phys + program.n_ancillas
    assert verify_telegate_equivalence(qc, arch, plan)


def test_local_only_circuit_is_emitted_unchanged() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(4, 5)

    program = build_telegate_circuit(qc, arch)

    assert program.blocks == 0
    assert program.n_ancillas == 0
    assert program.circuit.num_qubits == arch.n_phys
    assert verify_telegate_equivalence(qc, arch)


def test_classical_bits_and_measurements_survive_the_expansion() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys, 2)
    qc.h(0)
    qc.cx(0, 4)
    qc.measure(0, 0)  # closes the block, and must land on the same clbit
    qc.measure(4, 1)

    program = build_telegate_circuit(qc, arch)

    assert program.circuit.num_clbits == 2
    counts = program.circuit.count_ops()
    assert counts["measure"] == 2


def test_measured_form_uses_feedforward_and_exports_to_qasm3() -> None:
    arch = _arch(compute=2)
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.cx(0, 3)
    qc.x(0)
    qc.cx(0, 3)

    program = build_telegate_circuit(qc, arch, coherent=False)

    assert program.measured is True
    counts = program.circuit.count_ops()
    # Two blocks, each with an entangler and a disentangler measurement.
    assert counts["measure"] == 4
    assert counts["if_else"] == 4
    assert counts["reset"] == 4

    source = qasm3.dumps(program.circuit)
    assert "if (" in source


def test_measured_form_is_the_deferred_measurement_image_of_the_coherent_one() -> None:
    """Each feedforward branch must carry exactly the right Pauli correction.

    The measured form is the coherent form with ``cx(a, copy)`` replaced by
    ``measure a`` plus a conditional ``X``, and ``cz(copy, root)`` replaced by
    ``measure copy`` plus a conditional ``Z``. The coherent form is verified
    numerically elsewhere, so checking that substitution is what carries the
    result across; a conditional body with the wrong Pauli, the wrong target, or
    the wrong trigger value would break the protocol silently.
    """
    arch = _arch(compute=2)
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.cx(0, 3)

    program = build_telegate_circuit(qc, arch, coherent=False)
    circuit = program.circuit
    root = circuit.qubits[0]
    copy = circuit.qubits[program.n_data]

    conditionals = [
        instruction
        for instruction in circuit.data
        if instruction.operation.name == "if_else"
    ]
    assert len(conditionals) == 2

    corrections = []
    for instruction in conditionals:
        body = instruction.operation.blocks[0]
        assert body.size() == 1
        inner = body.data[0]
        # The body acts on the operation's own qubits, so position 0 of the
        # body maps to instruction.qubits[0].
        assert len(instruction.qubits) == 1
        corrections.append((inner.operation.name, instruction.qubits[0]))

    # Entangler correction lands on the cat copy; disentangler correction on the
    # root. Every branch fires on outcome 1.
    assert corrections == [("x", copy), ("z", root)]
    for instruction in conditionals:
        assert instruction.operation.condition[1] == 1


def test_verification_refuses_a_plan_with_unschedulable_gates() -> None:
    arch = _arch(comm=0)
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 3)

    with pytest.raises(ValueError, match="unschedulable gates"):
        verify_telegate_equivalence(qc, arch)


def test_verification_refuses_circuits_too_wide_to_simulate() -> None:
    arch = _arch(n_qpus=4, compute=MAX_VERIFIABLE_QUBITS, comm=1)
    qc = QuantumCircuit(arch.n_phys)
    qc.h(range(MAX_VERIFIABLE_QUBITS + 1))

    with pytest.raises(ValueError, match="state-vector verification limit"):
        verify_telegate_equivalence(qc, arch)


def test_telegate_verification_uses_only_active_data_and_protocol_ancillas() -> None:
    arch = MultiQPUArchitecture(MultiQPUConfig())
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, arch.block)
    mapped.barrier()

    assert arch.n_phys > MAX_VERIFIABLE_QUBITS
    assert verify_telegate_equivalence(mapped, arch)


def test_build_telegate_circuit_validates_arguments() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)

    with pytest.raises(ValueError, match="mapped must be a QuantumCircuit"):
        build_telegate_circuit(object(), arch)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="arch must be a MultiQPUArchitecture"):
        build_telegate_circuit(qc, object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="coherent must be a boolean"):
        build_telegate_circuit(qc, arch, coherent="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="plan must be an AggregationPlan"):
        build_telegate_circuit(qc, arch, object())  # type: ignore[arg-type]


@pytest.mark.parametrize("budget", [True, -1, (0, 0)])
def test_protocol_validates_ports_for_an_explicit_empty_plan(budget) -> None:
    arch = _arch(n_qpus=1, compute=1, comm=0)
    mapped = QuantumCircuit(1)
    mapped.h(0)
    plan = aggregate_remote_operations(mapped, arch)
    assert not plan.blocks
    with pytest.raises(ValueError, match="ports_per_qpu"):
        build_telegate_circuit(mapped, arch, plan, ports_per_qpu=budget)
    with pytest.raises(ValueError, match="ports_per_qpu"):
        verify_telegate_equivalence(mapped, arch, plan, ports_per_qpu=budget)
    assert verify_telegate_equivalence(mapped, arch, plan, ports_per_qpu=(0,))


def test_verification_seed_must_be_an_integer() -> None:
    arch = _arch()
    qc = QuantumCircuit(arch.n_phys)
    qc.cx(0, 4)

    with pytest.raises(ValueError, match="seed must be an integer"):
        verify_telegate_equivalence(qc, arch, seed=True)


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_verification_rejects_numpy_durations_as_seeds(unit: str) -> None:
    import numpy as np

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=1, comm=0)
    circuit = QuantumCircuit(1)
    circuit.h(0)
    duration = np.timedelta64(1, unit)
    with pytest.raises(ValueError, match="seed must be an integer"):
        verify_telegate_equivalence(circuit, arch, seed=duration)
    with pytest.raises(ValueError, match="seed must be an integer"):
        verify_distributed_program(circuit, {0: circuit}, (), arch, seed=duration)
    assert verify_telegate_equivalence(circuit, arch, seed=np.int64(-1))


# ---------------------------------------------------------------------------
# Distributed-program reassembly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("intra", ["clique", "line", "ring", "grid2d"])
@pytest.mark.parametrize("optimization_level", [0, 1, 2, 3])
def test_compiled_artifacts_still_compute_their_circuit(
    intra: str, optimization_level: int
) -> None:
    """The central claim of distributed compilation, checked by simulation.

    The per-QPU programs and the remote-operation manifest are merged back into
    one circuit and compared against the mapped circuit they were split from.
    Every non-clique intra topology makes routing permute qubits inside a QPU,
    so this exercises the manifest remapping as well as the split itself.
    """
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology=intra,  # type: ignore[arg-type]
        optimization_level=optimization_level,
    )
    arch = MultiQPUArchitecture(cfg)
    result = compile_distributed(random_benchmark_circuit(5, 6, 2), cfg, seed=2)

    assert result.routed_remote_ops, "the fixture must produce remote operations"
    assert verify_distributed_program(
        result.physical_circuit, result.local_routed, result.routed_remote_ops, arch
    )


def test_reassembly_recovers_the_unrouted_split_too() -> None:
    """`split_into_qpus` alone must also be reversible, with its own manifest."""
    from quport.distributed import reassemble_distributed_program, split_into_qpus
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.cx(3, 6)
    mapped.cx(0, 1)
    mapped.cx(6, 0)

    program = split_into_qpus(mapped, arch)
    merged = reassemble_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch, restore_layout=False
    )

    assert merged.size() == mapped.size()
    assert verify_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )


def test_reassembly_follows_qubit_dataflow_not_program_order() -> None:
    """A local gate may be listed either side of a marker on another qubit.

    Routing rebuilds each program from its DAG, so a gate that touches none of a
    remote operation's qubits can come out before or after that operation's
    marker. Both orders describe the same computation; merging by qubit dataflow
    accepts either, while reading the program linearly against the manifest
    would not.
    """
    from quport.distributed import reassemble_distributed_program, split_into_qpus
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)  # remote op 0, on qubits 0 and 3
    mapped.h(1)  # local to QPU 0, on a qubit the remote operation never touches

    program = split_into_qpus(mapped, arch)

    # Hand QPU 0 its local gate before the marker instead of after it.
    reordered = QuantumCircuit(arch.n_phys)
    instructions = list(program.local_circuits[0].data)
    for instruction in sorted(
        instructions, key=lambda item: item.operation.name != "h"
    ):
        reordered.append(instruction.operation, instruction.qubits, [])

    merged = reassemble_distributed_program(
        mapped,
        {0: reordered, 1: program.local_circuits[1]},
        program.remote_ops,
        arch,
        restore_layout=False,
    )

    assert sorted(instruction.operation.name for instruction in merged.data) == [
        "cx",
        "h",
    ]
    assert verify_distributed_program(
        mapped, {0: reordered, 1: program.local_circuits[1]}, program.remote_ops, arch
    )


@pytest.mark.parametrize("intra", ["clique", "line", "ring", "grid2d"])
def test_routing_cannot_reorder_a_qpus_remote_markers(intra: str) -> None:
    """Remote operations are synchronization points; their order is not routing's.

    A marker naming only its own operand does not order itself against the
    QPU's other markers, so the transpiler used to be free to emit two of them
    the other way round -- and the local gates it interleaves then tie them
    together in that order, leaving two QPUs demanding opposite orders and no
    execution satisfying both. Each marker therefore also names the previous
    marker's qubit.
    """
    from quport.distributed import _remote_barrier_ordinal
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology=intra,  # type: ignore[arg-type]
        optimization_level=0,
    )
    arch = MultiQPUArchitecture(cfg)
    result = compile_distributed(random_benchmark_circuit(5, 8, 7), cfg, seed=7)
    assert len(result.routed_remote_ops) > 2, "the fixture must exercise ordering"

    for circuit in result.local_routed.values():
        ordinals = [
            ordinal
            for instruction in circuit.data
            if (ordinal := _remote_barrier_ordinal(instruction.operation)) is not None
        ]
        assert ordinals == sorted(ordinals)

    assert verify_distributed_program(
        result.physical_circuit, result.local_routed, result.routed_remote_ops, arch
    )


def test_reassembly_reports_contradictory_orderings() -> None:
    """A genuine ordering conflict must be reported, not silently reordered."""
    import dataclasses

    from quport.distributed import reassemble_distributed_program, split_into_qpus

    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    arch = MultiQPUArchitecture(cfg)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)  # remote op 0
    mapped.cx(0, 3)  # remote op 1, on the *same* qubits, so the order is fixed

    program = split_into_qpus(mapped, arch)

    # Reverse QPU 1's markers. Now QPU 0 insists on 0 then 1 and QPU 1 insists
    # on 1 then 0, on the same qubits: no execution order satisfies both.
    reversed_qpu1 = QuantumCircuit(arch.n_phys)
    markers = [
        instruction
        for instruction in program.local_circuits[1].data
        if instruction.operation.name == "barrier"
    ]
    for instruction in reversed(markers):
        reversed_qpu1.append(instruction.operation, instruction.qubits, [])
    # The manifest follows QPU 1's new barrier order, so only the orders clash.
    remote_ops = [
        dataclasses.replace(
            op,
            qpu1_marker=1 - op.qpu1_marker,
            markers=((0, op.qpu0_marker), (1, 1 - op.qpu1_marker)),
        )
        for op in program.remote_ops
    ]

    with pytest.raises(ValueError, match="contradictory orders"):
        reassemble_distributed_program(
            mapped,
            {0: program.local_circuits[0], 1: reversed_qpu1},
            remote_ops,
            arch,
            restore_layout=False,
        )


def test_reassembly_validates_its_arguments() -> None:
    from quport.distributed import reassemble_distributed_program

    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    arch = MultiQPUArchitecture(cfg)
    qc = QuantumCircuit(arch.n_phys)

    with pytest.raises(ValueError, match="mapped must be a QuantumCircuit"):
        reassemble_distributed_program(object(), {}, [], arch)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="local_routed must be a mapping"):
        reassemble_distributed_program(qc, [], [], arch)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="arch must be a MultiQPUArchitecture"):
        reassemble_distributed_program(qc, {}, [], object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be a QuantumCircuit"):
        reassemble_distributed_program(qc, {0: object()}, [], arch)  # type: ignore[dict-item]


# ---------------------------------------------------------------------------
# Circuit shapes beyond the random benchmark
# ---------------------------------------------------------------------------


def _ghz(n_qubits: int) -> QuantumCircuit:
    circuit = QuantumCircuit(n_qubits)
    circuit.h(0)
    for target in range(1, n_qubits):
        circuit.cx(0, target)
    return circuit


def _qft(n_qubits: int) -> QuantumCircuit:
    import math

    circuit = QuantumCircuit(n_qubits)
    for control in range(n_qubits):
        circuit.h(control)
        for target in range(control + 1, n_qubits):
            circuit.cp(math.pi / 2 ** (target - control), target, control)
    return circuit


def _measured_ghz(n_qubits: int) -> QuantumCircuit:
    circuit = _ghz(n_qubits)
    measured = QuantumCircuit(n_qubits, n_qubits)
    measured.compose(circuit, inplace=True)
    measured.barrier()
    for qubit in range(n_qubits):
        measured.measure(qubit, qubit)
    return measured


def _cz_chain(n_qubits: int) -> QuantumCircuit:
    circuit = QuantumCircuit(n_qubits)
    for qubit in range(n_qubits):
        circuit.h(qubit)
    for qubit in range(n_qubits - 1):
        circuit.cz(qubit, qubit + 1)
    for qubit in range(n_qubits - 1):
        circuit.cx(qubit, qubit + 1)
    return circuit


@pytest.mark.parametrize(
    "builder",
    [_ghz, _qft, _measured_ghz, _cz_chain],
    ids=["ghz", "qft", "measured", "cz"],
)
@pytest.mark.parametrize("intra", ["clique", "line"])
@pytest.mark.parametrize(
    "basis", [("rz", "sx", "x", "cx"), ("rz", "sx", "x", "cz")], ids=["cx", "cz"]
)
def test_structured_circuits_survive_the_whole_pipeline(
    builder: object, intra: str, basis: tuple[str, ...]
) -> None:
    """Shapes the random benchmark never produces, end to end.

    A shared control (`ghz`), a controlled-phase ladder (`qft`), terminating
    measurement with a classical register, and symmetric two-qubit gates whose
    root the aggregator has to choose (`cz`). A CZ basis matters because it is
    the only way the symmetric-root path is reached at all.
    """
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology=intra,  # type: ignore[arg-type]
        basis_gates=basis,
        optimization_level=0,
    )
    arch = MultiQPUArchitecture(cfg)
    result = compile_distributed(builder(5), cfg, seed=1, strategy="ebit")  # type: ignore[operator]

    assert verify_distributed_program(
        result.physical_circuit, result.local_routed, result.routed_remote_ops, arch
    )
    if result.aggregation.unschedulable_gates == 0:
        assert verify_telegate_equivalence(
            result.physical_circuit, arch, result.aggregation
        )


def test_terminating_measurements_and_classical_bits_round_trip() -> None:
    """Reassembly has to carry classical arguments, or `measure` cannot be rebuilt."""
    from quport.distributed import reassemble_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1, optimization_level=0
    )
    arch = MultiQPUArchitecture(cfg)
    result = compile_distributed(_measured_ghz(5), cfg, seed=1)

    merged = reassemble_distributed_program(
        result.physical_circuit,
        result.local_routed,
        result.routed_remote_ops,
        arch,
        restore_layout=False,
    )

    assert merged.num_clbits == result.physical_circuit.num_clbits
    assert merged.count_ops()["measure"] == 5


@pytest.mark.parametrize("optimization_level", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "basis", [("rz", "sx", "x", "cx"), ("rz", "sx", "x", "cx", "swap")]
)
def test_measurement_aware_optimizations_still_verify(
    optimization_level: int, basis: tuple[str, ...]
) -> None:
    """Local routing may change the state a measurement reads, not its outcome.

    From level 2 Qiskit drops diagonal gates right before a measurement, and,
    when ``swap`` is a basis gate, removes a ``swap`` before measurements by
    re-targeting their classical bits. Both keep every outcome, so a correct
    compile must verify; comparing raw pre-measurement state vectors rejected
    it. No barrier precedes the measurements here -- one would block both
    passes.
    """
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        basis_gates=basis,
        optimization_level=optimization_level,
    )
    arch = MultiQPUArchitecture(cfg)
    circuit = QuantumCircuit(4, 4)
    circuit.h(0)
    circuit.ry(0.4, 1)
    circuit.cx(0, 1)
    circuit.h(2)
    circuit.cx(2, 3)
    circuit.cx(1, 2)
    circuit.swap(0, 1)  # directly before measurement: re-targeted at level 2+
    circuit.rz(0.7, 2)  # diagonal directly before measurement: dropped at 2+
    circuit.t(3)
    circuit.measure(range(4), range(4))
    result = compile_distributed(circuit, cfg, seed=1, strategy="balanced")
    assert result.routed_remote_ops, "the fixture must span both QPUs"

    assert verify_distributed_program(
        result.physical_circuit, result.local_routed, result.routed_remote_ops, arch
    )


def test_verification_checks_which_classical_bit_a_measurement_writes() -> None:
    """Outcomes are compared per classical bit, so swapped targets are caught.

    Dropping the measurements before comparing states, as verification used
    to, could not see a program that writes the right values to the wrong bits.
    """
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 2)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.x(1)
    mapped.measure(0, 0)
    mapped.measure(1, 1)
    program = split_into_qpus(mapped, arch)

    original = program.local_circuits[0]
    crossed = original.copy_empty_like()
    for instruction in original.data:
        clbits = instruction.clbits
        if instruction.operation.name == "measure":
            index = original.find_bit(clbits[0]).index
            clbits = (crossed.clbits[1 - index],)
        crossed.append(instruction.operation, instruction.qubits, clbits)

    assert verify_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )
    assert not verify_distributed_program(
        mapped,
        {0: crossed, 1: program.local_circuits[1]},
        program.remote_ops,
        arch,
    )


def test_verification_still_rejects_a_changed_outcome() -> None:
    """Dephasing measured qubits forgives phases, never a flipped outcome."""
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.x(1)
    mapped.measure(1, 0)
    program = split_into_qpus(mapped, arch)

    original = program.local_circuits[0]
    without_x = original.copy_empty_like()
    for instruction in original.data:
        if instruction.operation.name != "x":
            without_x.append(instruction)

    assert not verify_distributed_program(
        mapped,
        {0: without_x, 1: program.local_circuits[1]},
        program.remote_ops,
        arch,
    )


def test_verification_width_counts_the_measured_classical_bits() -> None:
    """Each measured bit costs one simulated ancilla, so it counts to the limit."""
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=MAX_VERIFIABLE_QUBITS // 2 - 1)
    assert arch.n_phys == MAX_VERIFIABLE_QUBITS
    measured = 1
    mapped = QuantumCircuit(arch.n_phys, measured)
    mapped.h(range(arch.n_phys))
    mapped.measure(0, 0)
    program = split_into_qpus(mapped, arch)

    with pytest.raises(ValueError, match="1 measured classical bits"):
        verify_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )


def test_verification_refuses_mid_circuit_measurement() -> None:
    """State-vector comparison cannot represent a measurement others depend on."""
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1, optimization_level=0
    )
    arch = MultiQPUArchitecture(cfg)
    circuit = QuantumCircuit(4, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    circuit.cx(0, 2)
    result = compile_distributed(circuit, cfg, seed=0)

    with pytest.raises(ValueError, match="mid-circuit measure"):
        verify_distributed_program(
            result.physical_circuit, result.local_routed, result.routed_remote_ops, arch
        )


def test_verification_refuses_classical_control_with_a_clear_error() -> None:
    """An ``if`` block has no state vector; say so instead of crashing in Qiskit.

    The condition here reads a bit nothing has measured yet, so the mid-circuit
    measurement check does not fire. Without a check of its own the control-flow
    block reached the simulator and surfaced as a Qiskit error that callers
    catching ``ValueError`` -- the command line among them -- do not expect.
    """
    from qiskit import ClassicalRegister, QuantumRegister

    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    creg = ClassicalRegister(1, "c")
    circuit = QuantumCircuit(QuantumRegister(arch.n_phys, "q"), creg)
    circuit.h(0)
    circuit.cx(0, 3)
    with circuit.if_test((creg, 0)):
        circuit.x(1)
    circuit.measure(0, 0)
    program = split_into_qpus(circuit, arch)

    with pytest.raises(ValueError, match="classically controlled if_else"):
        verify_distributed_program(
            circuit, program.local_circuits, program.remote_ops, arch
        )
    with pytest.raises(ValueError, match="classically controlled if_else"):
        verify_telegate_equivalence(circuit, arch)


def test_symmetric_cz_across_qpus_is_served_and_correct() -> None:
    """Both operands of a CZ are diagonal, so the aggregator picks a root."""
    arch = _arch(compute=2)
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.h(3)
    qc.cz(0, 3)
    qc.cz(0, 3)

    plan = aggregate_remote_operations(qc, arch)

    # One cat copy serves both gates: a CZ leaves its root diagonal.
    assert len(plan.blocks) == 1
    assert plan.blocks[0].protocol == "cat"
    assert plan.epr_pairs == 1
    assert plan.baseline_epr_pairs == 2
    assert verify_telegate_equivalence(qc, arch, plan)


_ONE_QUBIT = ("h", "x", "y", "z", "s", "sdg", "t", "sx")
_ONE_QUBIT_ROTATIONS = ("rz", "rx", "ry", "p")
_TWO_QUBIT = (
    "cx",
    "cy",
    "cz",
    "ch",
    "csx",
    "cs",
    "csdg",
    "swap",
    "iswap",
    "ecr",
    "dcx",
)
_TWO_QUBIT_ROTATIONS = ("cp", "crz", "crx", "cry", "rzz", "rzx", "rxx", "ryy")
_THREE_QUBIT = ("ccx", "cswap", "ccz")


@pytest.mark.parametrize("seed", range(16))
def test_plans_over_the_full_standard_gate_set_compute_their_circuit(
    seed: int,
) -> None:
    """Aggregation is only as sound as the diagonality rule under it.

    Compiled circuits reach the aggregator in the ``cx`` basis, which never
    exercises a gate diagonal on one operand only (``rzx``, ``ch``), a
    symmetric one with a free root (``cp``, ``rzz``), a gate diagonal on
    neither (``iswap``, ``ecr``) or a three-qubit gate. Here random physical
    circuits drawn from all of them are aggregated under several port budgets
    and every plan is checked by simulation: a cat copy kept alive across an
    operation that disturbs its root sends the fidelity to zero.
    """
    import math
    import random

    rng = random.Random(seed)
    arch = _arch(
        n_qpus=rng.randint(2, 3), compute=rng.randint(1, 2), comm=rng.randint(2, 3)
    )
    n = arch.n_phys
    qc = QuantumCircuit(n)
    for _ in range(rng.randint(6, 20)):
        kind = rng.random()
        if kind < 0.3:
            if rng.random() < 0.5:
                getattr(qc, rng.choice(_ONE_QUBIT))(rng.randrange(n))
            else:
                angle = rng.uniform(0.0, 2 * math.pi)
                getattr(qc, rng.choice(_ONE_QUBIT_ROTATIONS))(angle, rng.randrange(n))
        elif kind < 0.9:
            a, b = rng.sample(range(n), 2)
            if rng.random() < 0.5:
                getattr(qc, rng.choice(_TWO_QUBIT))(a, b)
            else:
                angle = rng.uniform(0.0, 2 * math.pi)
                getattr(qc, rng.choice(_TWO_QUBIT_ROTATIONS))(angle, a, b)
        else:
            getattr(qc, rng.choice(_THREE_QUBIT))(*rng.sample(range(n), 3))

    verified = 0
    for ports in (None, 2, 1):
        plan = aggregate_remote_operations(qc, arch, ports_per_qpu=ports)
        if plan.unschedulable_gates:
            # Too few ports for this plan to run at all; nothing to check.
            continue
        assert verify_telegate_equivalence(qc, arch, plan, seed=seed), ports
        verified += 1
    assert verified, "the fixture must produce at least one runnable plan"


def test_verification_fits_in_memory_well_below_the_width_limit() -> None:
    """Sixteen data qubits must verify; the state vector is only 2**18 long.

    Tracing the ancillas out into a reduced density matrix would need 4**16
    entries -- 64 GiB -- for the data alone, which ran out of memory long
    before the advertised 24-qubit limit. The verifier uses state-vector
    amplitudes directly.
    """
    arch = _arch(n_qpus=2, compute=7, comm=1)
    assert arch.n_phys == 16
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.cx(0, 8)
    qc.cx(0, 9)

    plan = aggregate_remote_operations(qc, arch)
    assert plan.blocks, "the fixture must cross QPUs"
    assert verify_telegate_equivalence(qc, arch, plan)


def test_telegate_verification_removes_norm_drift_from_long_circuits() -> None:
    from quport.protocol import MIN_VERIFICATION_ATOL

    arch = _arch(compute=1)
    mapped = QuantumCircuit(arch.n_phys)
    for _ in range(2000):
        mapped.cx(0, 2)
        mapped.x(0)

    assert verify_telegate_equivalence(mapped, arch, atol=MIN_VERIFICATION_ATOL)


def test_verification_refuses_a_qubit_measured_twice() -> None:
    """The reference circuit must measure each qubit at most once."""
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 2)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.measure(0, 0)
    mapped.measure(0, 1)
    program = split_into_qpus(mapped, arch)

    with pytest.raises(ValueError, match="measures qubit 0 more than once"):
        verify_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )


def test_verification_refuses_two_measurements_into_one_bit() -> None:
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.measure(0, 0)
    mapped.measure(1, 0)
    program = split_into_qpus(mapped, arch)

    with pytest.raises(ValueError, match="writes classical bit 0 with more than one"):
        verify_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )


def test_verification_rejects_a_program_that_drops_a_measurement() -> None:
    """A program recording fewer bits than its circuit does not compute it."""
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 2)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.measure(0, 0)
    mapped.measure(1, 1)  # qubit 1 is always 0, so its outcome is predictable
    program = split_into_qpus(mapped, arch)

    original = program.local_circuits[0]
    dropped = original.copy_empty_like()
    for instruction in original.data:
        if not (
            instruction.operation.name == "measure"
            and original.find_bit(instruction.clbits[0]).index == 1
        ):
            dropped.append(instruction)

    assert not verify_distributed_program(
        mapped, {0: dropped, 1: program.local_circuits[1]}, program.remote_ops, arch
    )


def test_both_verifiers_refuse_a_classical_store_with_a_value_error() -> None:
    """A store names its target inside the operation, so the clbit check missed it."""
    from qiskit.circuit.classical import expr

    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.store(mapped.clbits[0], expr.lift(True))

    with pytest.raises(ValueError, match="classical store"):
        verify_telegate_equivalence(mapped, arch)
    with pytest.raises(ValueError, match="store"):
        verify_distributed_program(mapped, {}, [], arch)


@pytest.mark.parametrize("name", ["cat", "cat_c", "q"])
@pytest.mark.parametrize("coherent", [True, False])
def test_telegate_registers_do_not_collide_with_the_circuits_own(
    name: str, coherent: bool
) -> None:
    """A classical register called ``cat`` is a natural name for a cat readout."""
    from qiskit import ClassicalRegister, QuantumRegister

    arch = _arch(compute=2)
    mapped = QuantumCircuit(
        QuantumRegister(arch.n_phys, "data"), ClassicalRegister(2, name)
    )
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.cx(0, 4)
    mapped.measure(0, 0)
    mapped.measure(3, 1)

    program = build_telegate_circuit(mapped, arch, coherent=coherent)

    names = [register.name for register in program.circuit.qregs]
    names += [register.name for register in program.circuit.cregs]
    assert len(names) == len(set(names))
    assert name in [register.name for register in program.circuit.cregs]
    if coherent:
        assert verify_telegate_equivalence(mapped, arch)
    else:
        qasm3.dumps(program.circuit)


def test_telegate_preserves_a_variable_initialized_from_measurement() -> None:
    from qiskit.circuit import IfElseOp, Measure, Store
    from qiskit.circuit.classical import expr
    from qiskit.converters import circuit_to_dag, dag_to_circuit

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.measure(0, 0)
    flag = mapped.add_var("flag", expr.lift(mapped.clbits[0]))
    with mapped.if_test(flag):
        mapped.x(4)

    program = build_telegate_circuit(mapped, arch)
    assert tuple(program.circuit.iter_declared_vars()) == (flag,)
    reordered = dag_to_circuit(circuit_to_dag(program.circuit))
    measure, store, condition = (
        item
        for item in reordered.data
        if isinstance(item.operation, (Measure, Store, IfElseOp))
    )
    assert isinstance(measure.operation, Measure)
    assert isinstance(store.operation, Store)
    assert isinstance(condition.operation, IfElseOp)
    assert store.operation.lvalue == flag
    assert store.operation.rvalue == expr.lift(measure.clbits[0])
    assert condition.operation.condition == flag
    assert reordered.find_bit(condition.qubits[0]).index == 4


def test_a_wide_gate_acting_diagonally_on_a_root_keeps_its_cat_copy() -> None:
    """A Toffoli control commutes with Z, so the copy survives it.

    Closing the root's packet anyway charged a second EPR pair the protocol
    never needs; the single-block plan below verifies by simulation.
    """
    from quport.hypergraph import build_distributable_packets, ebit_cost

    arch = _arch(compute=3)
    qc = QuantumCircuit(arch.n_phys)
    qc.h(0)
    qc.cx(0, 4)
    qc.ccx(0, 1, 2)  # local to QPU 0, root 0 as a control
    qc.cx(0, 4)

    part = [arch.qpu_of_phys(phys) for phys in range(arch.n_phys)]
    plan = aggregate_remote_operations(qc, arch)

    assert ebit_cost(build_distributable_packets(qc), part, 2) == 1
    assert plan.epr_pairs == 1
    assert [block.gate_indices for block in plan.blocks] == [(1, 3)]
    assert verify_telegate_equivalence(qc, arch, plan)

    # The root as the Toffoli's target is non-diagonal: the copy must close.
    target = QuantumCircuit(arch.n_phys)
    target.h(0)
    target.cx(0, 4)
    target.ccx(1, 2, 0)
    target.cx(0, 4)
    assert aggregate_remote_operations(target, arch).epr_pairs == 2
    assert verify_telegate_equivalence(target, arch)


@pytest.mark.parametrize(
    "form, expected_pairs",
    [
        ("diagonal", 1),
        ("acts_diagonally_on_root", 1),
        ("flips_root", 2),
        ("replacement", 2),
    ],
)
def test_hamiltonian_generator_controls_cat_copy_lifetime(
    form: str, expected_pairs: int
) -> None:
    import numpy as np
    from qiskit.circuit.library import HamiltonianGate, XGate, ZGate

    from quport.entanglement import diagonal_positions
    from quport.hypergraph import build_distributable_packets, ebit_cost

    arch = _arch(compute=2)
    target = arch.block_of_qpu(1).compute[0]
    x, z = XGate().to_matrix(), ZGate().to_matrix()
    if form in ("diagonal", "replacement"):
        gate = HamiltonianGate(
            np.diag([2.0, -2.0, 1.0, 0.5]), float.fromhex("0x1p+1023")
        )
        positions = {0, 1}
    elif form == "acts_diagonally_on_root":
        gate = HamiltonianGate(np.kron(x, z), 0.5)
        positions = {0}
    else:
        gate = HamiltonianGate(np.kron(z, x), 0.5)
        positions = {1}

    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, target)
    mapped.append(gate, [0, 1])
    mapped.cx(0, target)
    if form == "replacement":
        native_plan = aggregate_remote_operations(mapped, arch)
        assert native_plan.epr_pairs == 1
        definition = QuantumCircuit(2)
        definition.x(0)
        gate.definition = definition
        mapped.data[2] = mapped.data[2].replace(operation=gate)
        positions.remove(0)
        with pytest.raises(ValueError, match="not diagonal"):
            build_telegate_circuit(mapped, arch, native_plan)

    plan = aggregate_remote_operations(mapped, arch)
    assert diagonal_positions(gate) == positions
    assert plan.epr_pairs == expected_pairs
    part = [arch.qpu_of_phys(phys) for phys in range(arch.n_phys)]
    assert ebit_cost(build_distributable_packets(mapped), part, 2) == expected_pairs
    assert verify_telegate_equivalence(mapped, arch, plan)


@pytest.mark.parametrize("flips_root", [False, True])
def test_a_wide_explicit_unitary_controls_cat_copy_lifetime(
    flips_root: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from qiskit.circuit.library import UnitaryGate

    from quport.entanglement import diagonal_positions
    from quport.hypergraph import build_distributable_packets, ebit_cost

    def unexpected_synthesis(_gate: UnitaryGate) -> None:
        pytest.fail("A stored unitary matrix does not need gate synthesis")

    monkeypatch.setattr(UnitaryGate, "_define", unexpected_synthesis)
    width = 7
    arch = _arch(compute=width)
    basis = np.arange(2**width)
    matrix = np.diag(np.exp(0.007j * basis))
    if flips_root:
        matrix = matrix[basis ^ 1]
    gate = UnitaryGate(matrix, label="wide unitary")
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, arch.block)
    mapped.append(gate, range(width))
    mapped.cx(0, arch.block)

    plan = aggregate_remote_operations(mapped, arch)
    part = [arch.qpu_of_phys(index) for index in range(arch.n_phys)]
    expected = 2 if flips_root else 1
    assert diagonal_positions(gate) == frozenset(range(int(flips_root), width))
    assert (
        plan.epr_pairs
        == ebit_cost(build_distributable_packets(mapped), part, 2)
        == expected
    )
    assert verify_telegate_equivalence(mapped, arch, plan)
    expanded = build_telegate_circuit(mapped, arch, plan).circuit
    assert any(
        instruction.operation.label == "wide unitary" for instruction in expanded.data
    )


@pytest.mark.parametrize(
    "atol", [True, False, float("inf"), float("nan"), 1.0, 2.0, -1e-9, "loose"]
)
def test_both_verifiers_refuse_a_tolerance_that_decides_the_answer(
    atol: object,
) -> None:
    """With ``atol >= 1`` every plan passed; with NaN every plan failed."""
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.x(0)
    mapped.cx(0, 3)
    # One copy held across the X on its root: provably wrong.
    forced = AggregationPlan(
        blocks=(
            RemoteBlock(
                protocol="cat",
                root_phys=0,
                root_qpu=0,
                remote_qpu=1,
                gate_indices=(1, 3),
                epr_pairs=1,
            ),
        ),
        remote_gates=2,
        epr_pairs=1,
        baseline_epr_pairs=2,
        unschedulable_gates=0,
        evictions=0,
        peak_cat_copies=(0, 1),
    )
    assert not verify_telegate_equivalence(mapped, arch, forced)

    with pytest.raises(ValueError, match="atol"):
        verify_telegate_equivalence(mapped, arch, forced, atol=atol)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="atol"):
        verify_distributed_program(mapped, {}, [], arch, atol=atol)  # type: ignore[arg-type]


def test_both_verifiers_require_a_real_unitless_tolerance() -> None:
    import numpy as np

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=1, comm=0)
    circuit = QuantumCircuit(1)
    for atol in (np.complex128(0.5 + 1j), np.array([0.5]), np.timedelta64(1, "ns")):
        with pytest.raises(ValueError, match="atol must be numeric"):
            verify_telegate_equivalence(circuit, arch, atol=atol)
        with pytest.raises(ValueError, match="atol must be numeric"):
            verify_distributed_program(circuit, {}, [], arch, atol=atol)


def test_a_numeric_tolerance_below_one_is_accepted() -> None:
    import numpy as np

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    for atol in (1e-9, 0.5, np.float64(1e-6)):
        assert verify_telegate_equivalence(mapped, arch, atol=atol)


def test_a_program_that_uses_a_qubit_after_measuring_it_fails() -> None:
    """Later gates still see the measured qubit's projected value."""
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.measure(0, 0)
    program = split_into_qpus(mapped, arch)
    assert verify_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )

    edited = program.local_circuits[0].copy()
    edited.cx(0, 1)
    assert not verify_distributed_program(
        mapped, {0: edited, 1: program.local_circuits[1]}, program.remote_ops, arch
    )


def test_verification_preserves_observed_state_when_a_measured_qubit_is_used() -> None:
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.measure(0, 0)
    program = split_into_qpus(mapped, arch)

    # With the old fixed post-measurement state, the inverse preparation
    # put qubit 0 into |0> and hid the extra controlled operation on qubit 1.
    edited = program.local_circuits[0].copy()
    edited.rz(-0.7, 0)
    edited.ry(-1.1, 0)
    edited.cx(0, 1)
    edited.ry(1.1, 0)
    edited.rz(0.7, 0)

    assert not verify_distributed_program(
        mapped, {0: edited, 1: program.local_circuits[1]}, program.remote_ops, arch
    )


@pytest.mark.parametrize("gate", ["x", "z"])
def test_verification_ignores_changes_to_a_discarded_readout_wire(gate: str) -> None:
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    mapped.cx(0, 1)
    mapped.measure(0, 0)
    program = split_into_qpus(mapped, arch)
    edited = program.local_circuits.copy()
    edited[0] = edited[0].copy()
    getattr(edited[0], gate)(0)

    assert verify_distributed_program(mapped, edited, program.remote_ops, arch)


def test_repeated_artifact_readout_preserves_correlation_between_its_outcomes() -> None:
    import math
    import random

    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    rng = random.Random(0)
    _, input_angles, old_placeholder = [
        (rng.uniform(math.pi / 6, 5 * math.pi / 6), rng.uniform(0, math.tau))
        for _ in range(3)
    ]
    mapped = QuantumCircuit(arch.n_phys, 2)
    mapped.h(0)
    mapped.rz(-input_angles[1], 1)
    mapped.ry(-input_angles[0], 1)
    mapped.ry(old_placeholder[0], 1)
    mapped.rz(old_placeholder[1], 1)
    mapped.measure([0, 1], [0, 1])
    program = split_into_qpus(mapped, arch)

    # Two reads of qubit 0 agree in every shot. Substituting the old
    # placeholder after the first read made the second look independent.
    edited = program.local_circuits.copy()
    edited[0] = edited[0].copy()
    edited[0].data.pop()
    edited[0].measure(0, 1)

    assert not verify_distributed_program(mapped, edited, program.remote_ops, arch)


@pytest.mark.parametrize("directive", ["barrier", "delay"])
def test_a_state_neutral_operation_after_measurement_is_supported(
    directive: str,
) -> None:
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, 2)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.measure(0, 0)
    if directive == "barrier":
        mapped.barrier()
    else:
        mapped.delay(10, 0)
    mapped.h(1)
    mapped.measure(1, 1)
    program = split_into_qpus(mapped, arch)

    assert verify_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )
    assert verify_telegate_equivalence(mapped, arch)

    # A gate on the measured qubit itself still makes it mid-circuit.
    mapped.x(0)
    with pytest.raises(ValueError, match="mid-circuit measure"):
        verify_telegate_equivalence(mapped, arch)


def test_both_verifiers_accept_a_numpy_integer_seed() -> None:
    import numpy as np

    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    program = split_into_qpus(mapped, arch)

    seed = np.int64(3)
    assert verify_telegate_equivalence(mapped, arch, seed=seed)  # type: ignore[arg-type]
    assert verify_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch, seed=seed  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="seed"):
        verify_telegate_equivalence(mapped, arch, seed=np.bool_(True))  # type: ignore[arg-type]


@pytest.mark.parametrize("atol", [0.0, -0.0, 1e-300, 1e-13])
def test_verifiers_refuse_a_tolerance_below_the_rounding_floor(atol: float) -> None:
    """At atol=0 even an empty circuit failed: the fidelity is never exactly 1."""
    from quport.protocol import MIN_VERIFICATION_ATOL, verify_distributed_program

    arch = _arch(compute=2)
    empty = QuantumCircuit(arch.n_phys)
    with pytest.raises(ValueError, match="rounding"):
        verify_telegate_equivalence(empty, arch, atol=atol)
    with pytest.raises(ValueError, match="rounding"):
        verify_distributed_program(empty, {}, [], arch, atol=atol)
    assert verify_telegate_equivalence(empty, arch, atol=MIN_VERIFICATION_ATOL)


def test_verifiers_check_the_supplied_tolerance_at_the_rounding_floor() -> None:
    from fractions import Fraction

    from quport.protocol import MIN_VERIFICATION_ATOL, verify_distributed_program

    arch = _arch(compute=2)
    empty = QuantumCircuit(arch.n_phys)
    minimum = Fraction(MIN_VERIFICATION_ATOL)
    below_minimum = minimum - Fraction(1, 2**100)
    assert float(below_minimum) == MIN_VERIFICATION_ATOL

    with pytest.raises(ValueError, match="rounding"):
        verify_telegate_equivalence(empty, arch, atol=below_minimum)
    with pytest.raises(ValueError, match="rounding"):
        verify_distributed_program(empty, {}, [], arch, atol=below_minimum)
    assert verify_telegate_equivalence(empty, arch, atol=minimum)


def test_verifiers_accept_decimal_tolerances_with_float_operations_trapped() -> None:
    from decimal import Decimal, FloatOperation, localcontext

    from quport.protocol import MIN_VERIFICATION_ATOL, verify_distributed_program

    arch = _arch(n_qpus=1, compute=1)
    empty = QuantumCircuit(arch.n_phys)
    minimum = Decimal.from_float(MIN_VERIFICATION_ATOL)
    below_minimum = minimum.next_minus()
    assert float(below_minimum) == MIN_VERIFICATION_ATOL

    with localcontext() as context:
        context.traps[FloatOperation] = True
        for value in (minimum, str(minimum)):
            assert verify_telegate_equivalence(empty, arch, atol=value)
            assert verify_distributed_program(empty, {0: empty}, [], arch, atol=value)
        for value in (below_minimum, str(below_minimum)):
            with pytest.raises(ValueError, match="rounding"):
                verify_telegate_equivalence(empty, arch, atol=value)
            with pytest.raises(ValueError, match="rounding"):
                verify_distributed_program(empty, {0: empty}, [], arch, atol=value)


def test_a_cross_qpu_gate_the_plan_never_serves_counts_as_unschedulable() -> None:
    """A stale plan used to certify a circuit with a gate left running across QPUs."""
    from quport.config import LatencyModel
    from quport.schedule import estimate_entanglement_schedule

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    plan = aggregate_remote_operations(mapped, arch)
    mapped.h(1)
    mapped.cx(1, 4)  # the plan was built before this gate existed

    program = build_telegate_circuit(mapped, arch, plan)
    assert program.unschedulable_gates == 1
    assert (
        estimate_entanglement_schedule(
            mapped, arch, LatencyModel(), plan=plan
        ).unschedulable_gates
        == 1
    )
    with pytest.raises(ValueError, match="unschedulable"):
        verify_telegate_equivalence(mapped, arch, plan)


@pytest.mark.parametrize(("degree", "capacity"), [(0, 1), (2, 0), (2, 1)])
def test_protocol_requires_a_network_route_for_each_remote_gate(
    degree: int, capacity: int
) -> None:
    from quport.config import LatencyModel
    from quport.schedule import estimate_entanglement_schedule

    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=4,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=1,
            inter_topology="degree_d",
            inter_degree=degree,
            link_capacity=capacity,
        )
    )
    mapped = QuantumCircuit(arch.n_phys)
    # On the ring the gate can use a multi-hop route.
    mapped.cx(0, 2 * arch.block)
    plan = aggregate_remote_operations(mapped, arch)
    assert len(plan.blocks) == 1
    schedule = estimate_entanglement_schedule(mapped, arch, LatencyModel(), plan=plan)
    for supplied in (None, plan):
        program = build_telegate_circuit(mapped, arch, supplied)
        assert program.unschedulable_gates == schedule.unschedulable_gates
        if degree and capacity:
            assert program.blocks == program.epr_pairs == 1
            assert verify_telegate_equivalence(mapped, arch, supplied)
        else:
            assert program.blocks == program.epr_pairs == program.n_ancillas == 0
            assert program.circuit == mapped
            with pytest.raises(ValueError, match="unschedulable gates"):
                verify_telegate_equivalence(mapped, arch, supplied)


def test_protocol_uses_the_same_custom_routes_as_entanglement_scheduling() -> None:
    from quport.config import LatencyModel
    from quport.network import QpuShortestPaths, all_pairs_shortest_paths
    from quport.schedule import estimate_entanglement_schedule

    class RestrictedRoutes(MultiQPUArchitecture):
        def qpu_shortest_paths(self) -> QpuShortestPaths:
            return all_pairs_shortest_paths([[1], [0], []])

    arch = RestrictedRoutes(
        MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    mapped.cx(0, 4)
    plan = aggregate_remote_operations(mapped, arch)
    schedule = estimate_entanglement_schedule(mapped, arch, LatencyModel(), plan=plan)
    assert schedule.unschedulable_gates == 1
    for supplied in (None, plan):
        program = build_telegate_circuit(mapped, arch, supplied)
        assert program.unschedulable_gates == schedule.unschedulable_gates
        assert program.blocks == program.epr_pairs == 1
        unserved = program.circuit.data[-1]
        assert unserved.operation.name == "cx"
        assert [program.circuit.find_bit(bit).index for bit in unserved.qubits] == [
            0,
            4,
        ]
        with pytest.raises(ValueError, match="unschedulable gates"):
            verify_telegate_equivalence(mapped, arch, supplied)


@pytest.mark.parametrize("exit_name", ["break_loop", "continue_loop"])
def test_protocol_releases_a_cat_copy_before_leaving_a_loop(exit_name: str) -> None:
    from dataclasses import replace

    import numpy as np
    from qiskit.circuit import BreakLoopOp, ContinueLoopOp
    from qiskit.quantum_info import Statevector

    from quport.hypergraph import build_distributable_packets, ebit_cost

    arch = _arch(compute=1)
    exit_type = BreakLoopOp if exit_name == "break_loop" else ContinueLoopOp
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, arch.block)
    mapped.append(exit_type(mapped.num_qubits, 0), mapped.qubits)
    mapped.cx(0, arch.block)

    plan = aggregate_remote_operations(mapped, arch)
    assert [block.gate_indices for block in plan.blocks] == [(0,), (2,)]
    packets = build_distributable_packets(mapped)
    owners = [arch.qpu_of_phys(i) for i in range(arch.n_phys)]
    assert ebit_cost(packets, owners, arch.cfg.n_qpus) == plan.epr_pairs == 2
    program = build_telegate_circuit(mapped, arch, plan)
    assert program.unschedulable_gates == 0

    prefix = program.circuit.copy_empty_like()
    prefix.h(0)
    for item in program.circuit.data:
        if isinstance(item.operation, exit_type):
            assert item.qubits == tuple(program.circuit.qubits)
            break
        prefix.append(item)
    else:
        pytest.fail("protocol dropped the loop exit")

    expected = prefix.copy_empty_like()
    expected.h(0)
    expected.cx(0, arch.block)
    np.testing.assert_allclose(
        Statevector(prefix).data, Statevector(expected).data, rtol=0, atol=1e-15
    )

    spanning = replace(
        plan, blocks=(replace(plan.blocks[0], gate_indices=(0, 2)),), epr_pairs=1
    )
    with pytest.raises(ValueError, match="possible loop exit"):
        build_telegate_circuit(mapped, arch, spanning)


@pytest.mark.parametrize("exit_name", ["break_loop", "continue_loop"])
@pytest.mark.parametrize(
    ("predicate", "exit_in_else", "can_exit"),
    [
        (False, False, False),
        (True, False, True),
        (True, True, False),
        (False, True, True),
        (None, False, True),
        (None, True, True),
    ],
)
@pytest.mark.parametrize("computed", [False, True])
def test_protocol_only_releases_cat_copies_for_reachable_loop_exits(
    exit_name: str,
    predicate: bool | None,
    exit_in_else: bool,
    can_exit: bool,
    computed: bool,
) -> None:
    import numpy as np
    from qiskit.circuit import BreakLoopOp, ContinueLoopOp, IfElseOp
    from qiskit.circuit.classical import expr
    from qiskit.quantum_info import Statevector

    from quport.config import LatencyModel
    from quport.hypergraph import build_distributable_packets, ebit_cost
    from quport.schedule import estimate_entanglement_schedule

    arch = _arch(compute=1)
    target = arch.block
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.cx(0, target)
    empty = QuantumCircuit(0)
    leaving = QuantumCircuit(0)
    exit_type = BreakLoopOp if exit_name == "break_loop" else ContinueLoopOp
    leaving.append(exit_type(0, 0), [])
    arms = (empty, leaving) if exit_in_else else (leaving, empty)
    condition = expr.lift(mapped.clbits[0] if predicate is None else predicate)
    if computed:
        condition = expr.logic_not(expr.logic_not(condition))
    mapped.append(IfElseOp(condition, *arms), [])
    mapped.cz(0, target)

    plan = aggregate_remote_operations(mapped, arch)
    expected_blocks = [(0,), (2,)] if can_exit else [(0, 2)]
    assert [block.gate_indices for block in plan.blocks] == expected_blocks
    assert plan.epr_pairs == len(expected_blocks)
    packets = build_distributable_packets(mapped)
    owners = [arch.qpu_of_phys(i) for i in range(arch.n_phys)]
    assert ebit_cost(packets, owners, arch.cfg.n_qpus) == plan.epr_pairs
    summary = estimate_entanglement_schedule(mapped, arch, LatencyModel(), plan=plan)
    assert summary.epr_pairs == plan.epr_pairs
    program = build_telegate_circuit(mapped, arch, plan)
    assert (program.epr_pairs, program.unschedulable_gates) == (plan.epr_pairs, 0)

    if not can_exit:
        # The selected arm is empty. Resolve it for Statevector so the test
        # checks both remote gates and the return of the shared ancilla to zero.
        actual = program.circuit.copy_empty_like()
        actual.h(0)
        actual.ry(0.33, target)
        expected = actual.copy()
        expected.cx(0, target)
        expected.cz(0, target)
        for item in program.circuit.data:
            if not isinstance(item.operation, IfElseOp):
                actual.append(item)
        np.testing.assert_allclose(
            Statevector(actual).data, Statevector(expected).data, rtol=0, atol=1e-15
        )


@pytest.mark.parametrize("can_exit", [False, True])
def test_protocol_can_teleport_a_literal_branch_with_no_reachable_loop_exit(
    can_exit: bool,
) -> None:
    from qiskit.circuit import BreakLoopOp, IfElseOp
    from qiskit.circuit.classical import expr

    arch = _arch(compute=1)
    mapped = QuantumCircuit(arch.n_phys)
    leaving = QuantumCircuit(2)
    leaving.append(BreakLoopOp(2, 0), leaving.qubits)
    working = QuantumCircuit(2)
    working.swap(0, 1)
    mapped.append(IfElseOp(expr.lift(can_exit), leaving, working), [0, arch.block])

    plan = aggregate_remote_operations(mapped, arch)
    assert plan.unschedulable_gates == int(can_exit)
    assert [block.protocol for block in plan.blocks] == (
        [] if can_exit else ["teleport"]
    )
    program = build_telegate_circuit(mapped, arch, plan)
    assert program.unschedulable_gates == int(can_exit)
    assert program.epr_pairs == (0 if can_exit else 2)


@pytest.mark.parametrize("selector", [False, True, None])
def test_protocol_only_releases_cat_copies_for_reachable_switch_exits(
    selector: bool | None,
) -> None:
    from qiskit.circuit import CASE_DEFAULT, BreakLoopOp, SwitchCaseOp
    from qiskit.circuit.classical import expr

    arch = _arch(compute=1)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.cx(0, arch.block)
    leaving = QuantumCircuit(0)
    leaving.append(BreakLoopOp(0, 0), [])
    condition = mapped.clbits[0] if selector is None else expr.lift(selector)
    mapped.append(
        SwitchCaseOp(condition, [(0, QuantumCircuit(0)), (CASE_DEFAULT, leaving)]), []
    )
    mapped.cx(0, arch.block)

    plan = aggregate_remote_operations(mapped, arch)
    expected = [(0, 2)] if selector is False else [(0,), (2,)]
    assert [block.gate_indices for block in plan.blocks] == expected
    assert (
        plan.epr_pairs
        == build_telegate_circuit(mapped, arch, plan).epr_pairs
        == len(expected)
    )


@pytest.mark.parametrize(
    ("branch_width", "nested"), [(0, False), (1, False), (1, True)]
)
@pytest.mark.parametrize("remote", [False, True])
def test_protocol_conditional_exit_orders_gates_after_compilation(
    branch_width: int, nested: bool, remote: bool
) -> None:
    import numpy as np
    from qiskit.circuit import BreakLoopOp, ForLoopOp, IfElseOp
    from qiskit.converters import circuit_to_dag, dag_to_circuit
    from qiskit.quantum_info import Statevector

    from quport.pipeline import transpile_baseline

    arch = _arch(compute=1) if remote else _arch(n_qpus=1, compute=3, comm=0)
    target = 2
    assert (arch.qpu_of_phys(target) != arch.qpu_of_phys(0)) == remote
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.cx(0, target)
    branch = QuantumCircuit(branch_width, 1)
    branch.append(BreakLoopOp(branch_width, 1), branch.qubits, branch.clbits)
    if nested:
        outer_branch = branch.copy_empty_like()
        outer_branch.append(
            IfElseOp((outer_branch.clbits[0], True), branch),
            outer_branch.qubits,
            outer_branch.clbits,
        )
        branch = outer_branch
    mapped.append(
        IfElseOp((mapped.clbits[0], True), branch),
        [1] if branch_width else [],
        mapped.clbits,
    )
    mapped.cx(0, target)
    program = build_telegate_circuit(mapped, arch)
    assert bool(program.n_ancillas) == remote
    reordered = dag_to_circuit(circuit_to_dag(program.circuit))
    wrapped = program.circuit.copy_empty_like()
    wrapped.append(
        ForLoopOp(range(2), None, program.circuit), wrapped.qubits, wrapped.clbits
    )
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=wrapped.num_qubits,
        comm_qubits_per_qpu=0,
        basis_gates=("u", "cx"),
        optimization_level=3,
    )
    compiled = transpile_baseline(wrapped, config, seed=0).mapped_circuit

    for body in (reordered, compiled.data[0].operation.blocks[0]):
        prefix = body.copy_empty_like()
        prefix.h(0)
        for item in body.data:
            if isinstance(item.operation, IfElseOp):
                break
            prefix.append(item)
        else:
            pytest.fail("protocol dropped the conditional loop exit")

        expected = prefix.copy_empty_like()
        expected.h(0)
        expected.cx(0, target)
        np.testing.assert_allclose(
            Statevector(prefix).data, Statevector(expected).data, rtol=0, atol=1e-15
        )


def test_protocol_conditional_exit_orders_classical_stores() -> None:
    from qiskit.circuit import BreakLoopOp, IfElseOp
    from qiskit.converters import circuit_to_dag, dag_to_circuit

    arch = _arch(compute=1)
    mapped = QuantumCircuit(arch.n_phys, 3)
    mapped.cx(0, arch.block)
    mapped.store(mapped.clbits[1], True)
    branch = QuantumCircuit(1, 1)
    branch.append(BreakLoopOp(1, 1), branch.qubits, branch.clbits)
    mapped.append(IfElseOp((mapped.clbits[0], True), branch), [1], mapped.clbits[:1])
    mapped.store(mapped.clbits[2], True)
    mapped.cx(0, arch.block)

    program = build_telegate_circuit(mapped, arch)
    reordered = dag_to_circuit(circuit_to_dag(program.circuit))

    def stores_and_exit(circuit: QuantumCircuit) -> list[object]:
        return [
            item.operation.lvalue if item.operation.name == "store" else "if_else"
            for item in circuit.data
            if item.operation.name in {"store", "if_else"}
        ]

    assert stores_and_exit(reordered) == stores_and_exit(mapped)


@pytest.mark.parametrize("coherent", [True, False])
@pytest.mark.parametrize("captures", [True, False])
def test_protocol_preserves_identifiers_and_their_dependencies(
    coherent: bool, captures: bool
) -> None:
    from qiskit.circuit import BreakLoopOp, Delay, IfElseOp, Store
    from qiskit.circuit.classical import expr, types
    from qiskit.converters import circuit_to_dag, dag_to_circuit

    arch = _arch(compute=1)
    flag = expr.Var.new("flag", types.Bool())
    target = expr.Var.new("cat_c", types.Bool())
    pause = expr.Stretch.new("cat")
    if captures:
        mapped = QuantumCircuit(arch.n_phys, captures=[flag, pause])
    else:
        mapped = QuantumCircuit(arch.n_phys, inputs=[flag])
        mapped.add_stretch(pause)
    mapped.add_var(target, False)
    mapped.cx(0, arch.block)
    mapped.delay(pause, 0)
    mapped.cx(0, arch.block)
    mapped.store(target, True)
    branch = QuantumCircuit(1, captures=[flag])
    branch.append(BreakLoopOp(1, 0), branch.qubits)
    mapped.append(IfElseOp(flag, branch), [1])
    mapped.store(target, False)
    mapped.cx(0, arch.block)

    program = build_telegate_circuit(mapped, arch, coherent=coherent)
    emitted = program.circuit
    assert (program.blocks, program.epr_pairs, program.unschedulable_gates) == (2, 2, 0)
    assert tuple(emitted.iter_input_vars()) == tuple(mapped.iter_input_vars())
    assert tuple(emitted.iter_captures()) == tuple(mapped.iter_captures())
    assert tuple(emitted.iter_declared_vars()) == (target,)
    assert tuple(emitted.iter_declared_stretches()) == tuple(
        mapped.iter_declared_stretches()
    )
    assert {register.name for register in (*emitted.qregs, *emitted.cregs)}.isdisjoint(
        {target.name, pause.name}
    )

    (delay,) = (
        index
        for index, item in enumerate(emitted.data)
        if isinstance(item.operation, Delay)
    )
    assert emitted.data[delay].operation.duration == pause
    before_delay, after_delay = emitted.data[delay - 1], emitted.data[delay + 1]
    assert before_delay.operation.name == after_delay.operation.name == "barrier"
    assert before_delay.qubits == after_delay.qubits
    assert len(before_delay.qubits) == 2

    reordered = dag_to_circuit(circuit_to_dag(emitted))
    (leave,) = (
        index
        for index, item in enumerate(reordered.data)
        if isinstance(item.operation, IfElseOp) and item.operation.condition == flag
    )
    stores_before, stores_after = (
        [
            item.operation.rvalue.value
            for item in items
            if isinstance(item.operation, Store)
        ]
        for items in (reordered.data[:leave], reordered.data[leave + 1 :])
    )
    assert (stores_before, stores_after) == ([False, True], [False])


def test_measured_protocol_qasm_round_trip_orders_stores_and_cleanup(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import BreakLoopOp, ForLoopOp, IfElseOp, Reset, Store
    from qiskit.converters import circuit_to_dag, dag_to_circuit

    from quport.cli import _load_qasm_circuit
    from quport.distributed import qasm3_text

    arch = _arch(compute=1)
    mapped = QuantumCircuit(arch.n_phys, 3)
    mapped.cx(0, arch.block)
    mapped.store(mapped.clbits[1], True)
    branch = QuantumCircuit(1, 1)
    branch.append(BreakLoopOp(1, 1), branch.qubits, branch.clbits)
    mapped.append(IfElseOp((mapped.clbits[0], True), branch), [1], mapped.clbits[:1])
    mapped.store(mapped.clbits[2], True)
    mapped.cx(0, arch.block)

    body = build_telegate_circuit(mapped, arch, coherent=False).circuit
    wrapped = body.copy_empty_like()
    wrapped.append(ForLoopOp(range(2), None, body), wrapped.qubits, wrapped.clbits)
    source = tmp_path / "measured.qasm"
    source.write_text(qasm3_text(wrapped), encoding="utf-8")
    loaded = _load_qasm_circuit(source)
    loop = loaded.data[0]
    restored = loop.operation.blocks[0]
    reordered = dag_to_circuit(circuit_to_dag(restored))
    register = next(reg for reg in loaded.cregs if reg.name == "c")
    before, after = (reordered.clbits[loop.clbits.index(register[i])] for i in (1, 2))

    operations = [item.operation for item in reordered.data]
    (leave,) = (
        index
        for index, op in enumerate(operations)
        if isinstance(op, IfElseOp)
        and any(isinstance(item.operation, BreakLoopOp) for item in op.blocks[0].data)
    )
    assert [op.lvalue.var for op in operations[:leave] if isinstance(op, Store)] == [
        before
    ]
    assert [op.lvalue.var for op in operations[leave:] if isinstance(op, Store)] == [
        after
    ]
    assert sum(isinstance(op, Reset) for op in operations[:leave]) == 2
    assert sum(isinstance(op, Reset) for op in operations[leave:]) == 2


def test_protocol_does_not_teleport_an_operation_that_can_exit_the_loop() -> None:
    from qiskit.circuit import BreakLoopOp, IfElseOp

    arch = _arch(compute=1)
    mapped = QuantumCircuit(arch.n_phys, 1)
    branch = QuantumCircuit(2, 1)
    branch.append(BreakLoopOp(2, 1), branch.qubits, branch.clbits)
    mapped.append(
        IfElseOp((mapped.clbits[0], True), branch), [0, arch.block], mapped.clbits
    )

    plan = aggregate_remote_operations(mapped, arch)
    assert plan.remote_gates == plan.unschedulable_gates == 1
    assert plan.blocks == ()
    program = build_telegate_circuit(mapped, arch, plan)
    assert program.unschedulable_gates == 1
    assert program.n_ancillas == 0
    assert isinstance(program.circuit.data[0].operation, IfElseOp)

    swap = mapped.copy_empty_like()
    swap.swap(0, arch.block)
    supplied = aggregate_remote_operations(swap, arch)
    assert len(supplied.blocks) == 1
    with pytest.raises(ValueError, match="may exit the loop before cleanup"):
        build_telegate_circuit(mapped, arch, supplied)


@pytest.mark.parametrize(
    ("graph", "error"),
    [
        ([[2], [2], [0, 1]], "3 rows for 2 configured QPUs"),
        ([[1], []], "symmetric for undirected graphs"),
        ([[-1], []], "contains invalid indices"),
    ],
)
def test_protocol_rejects_invalid_custom_interconnect(
    graph: list[list[int]], error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    arch = _arch(compute=1)
    monkeypatch.setattr(arch, "qpu_graph", lambda: graph)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, arch.block)

    for check in (build_telegate_circuit, verify_telegate_equivalence):
        with pytest.raises(ValueError, match=error):
            check(mapped, arch)


def test_unreachable_operand_drops_all_blocks_for_only_that_gate() -> None:
    arch = MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=4,
            compute_qubits_per_qpu=1,
            comm_qubits_per_qpu=2,
            inter_topology="degree_d",
            inter_degree=1,
        )
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cp(0.25, 0, 6)
    mapped.ccz(0, 3, 6)
    mapped.cp(0.5, 0, 6)
    plan = _plan_with(
        _cat(0, 0, 1, 2, remote_qpu=2),
        _cat(3, 1, root_qpu=1, remote_qpu=2),
    )
    program = build_telegate_circuit(mapped, arch, plan)
    assert program.blocks == program.epr_pairs == program.unschedulable_gates == 1
    gate_operands = [
        (
            item.operation.name,
            tuple(program.circuit.find_bit(bit).index for bit in item.qubits),
        )
        for item in program.circuit.data
        if item.operation.name in ("cp", "ccz")
    ]
    copy = program.ancillas[0]
    assert gate_operands == [("cp", (copy, 6)), ("ccz", (0, 3, 6)), ("cp", (copy, 6))]
    with pytest.raises(ValueError, match="unschedulable gates"):
        verify_telegate_equivalence(mapped, arch, plan)


@pytest.mark.parametrize(
    ("form", "shortage"),
    [("teleports", "host"), ("cat_copies", "host"), ("relay", "root")],
)
def test_supplied_protocol_plan_requires_enough_comm_ports(
    form: str, shortage: str
) -> None:
    from dataclasses import replace

    arch = _arch(n_qpus=3, compute=2, comm=1)
    mapped = QuantumCircuit(arch.n_phys)
    if form == "teleports":
        mapped.ccx(0, 3, 6)
    else:
        mapped.cx(0, 3)
        if form == "cat_copies":
            mapped.cx(1, 3)
        else:
            mapped.cx(3, 6)
        mapped.cx(0, 3)

    budget = (2, 2, 2)
    plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=budget)
    # The actual holds determine feasibility, including an understated summary.
    plan = replace(plan, peak_cat_copies=(0, 0, 0))
    pattern = f"comm-port budget .*needs a {shortage} port"
    with pytest.raises(ValueError, match=pattern):
        build_telegate_circuit(mapped, arch, plan)
    with pytest.raises(ValueError, match=pattern):
        verify_telegate_equivalence(mapped, arch, plan)

    assert not build_telegate_circuit(
        mapped, arch, plan, ports_per_qpu=budget
    ).unschedulable_gates
    assert verify_telegate_equivalence(mapped, arch, plan, ports_per_qpu=budget)


def _plan_with(*blocks: RemoteBlock) -> AggregationPlan:
    epr_pairs = sum(block.epr_pairs for block in blocks)
    return AggregationPlan(
        blocks=tuple(blocks),
        remote_gates=len(blocks),
        epr_pairs=epr_pairs,
        baseline_epr_pairs=epr_pairs,
        unschedulable_gates=0,
        evictions=0,
        peak_cat_copies=(0, 1),
    )


def _cat(
    root: int, *indices: int, root_qpu: int = 0, remote_qpu: int = 1
) -> RemoteBlock:
    return RemoteBlock(
        protocol="cat",
        root_phys=root,
        root_qpu=root_qpu,
        remote_qpu=remote_qpu,
        gate_indices=tuple(indices),
        epr_pairs=1,
    )


@pytest.mark.parametrize(
    "plan",
    [
        _plan_with(_cat(0, 0)),  # instruction 0 is the h, not a gate to QPU 1
        _plan_with(_cat(0, 1), _cat(0, 1)),  # the same block twice
        _plan_with(_cat(0, 1, 3), _cat(0, 1)),  # two blocks replace the same operand
        _plan_with(_cat(0, 1), _cat(3, 1, root_qpu=1, remote_qpu=0)),  # two hosts
        _plan_with(RemoteBlock("teleport", 0, 0, 1, (1, 3), 2)),  # spans two gates
        _plan_with(RemoteBlock("cat", 0, 0, 1, (1,), 2)),  # wrong EPR cost
        _plan_with(_cat(0, 3, 1)),  # out of order
        _plan_with(_cat(0)),  # serves nothing
        _plan_with(_cat(0, 1, 99)),  # past the circuit
        _plan_with(_cat(17, 1)),  # a root the circuit does not have
        _plan_with(_cat(0, 2)),  # the barrier
        _plan_with(_cat(0, 1, remote_qpu=0)),  # remote QPU is the root's own
    ],
)
def test_a_plan_that_does_not_describe_the_circuit_is_refused(
    plan: AggregationPlan,
) -> None:
    """These raised KeyError, IndexError or a Qiskit error from deep inside."""
    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.barrier()
    mapped.cx(0, 4)

    with pytest.raises(ValueError, match="plan block"):
        build_telegate_circuit(mapped, arch, plan)
    with pytest.raises(ValueError, match="plan block"):
        verify_telegate_equivalence(mapped, arch, plan)


def test_a_plan_must_gather_every_foreign_operand_of_a_wide_gate() -> None:
    arch = _arch(n_qpus=3, compute=1, comm=2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.ccx(0, 3, 6)
    partial = _plan_with(RemoteBlock("teleport", 3, 1, 0, (0,), 2))

    with pytest.raises(ValueError, match="gather instruction 0 on one QPU"):
        build_telegate_circuit(mapped, arch, partial)
    assert verify_telegate_equivalence(mapped, arch)


def test_verification_requires_clean_ancillas_even_if_the_data_match() -> None:
    arch = _arch(compute=1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cp(0, 0, 2)
    mapped.x(0)
    mapped.cp(0, 0, 2)
    forced = _plan_with(_cat(0, 0, 2))

    # The identity controlled phases leave the data correct either way. The
    # forced block's copy stays separable but comes back in |1>.
    assert verify_telegate_equivalence(mapped, arch)
    assert not verify_telegate_equivalence(mapped, arch, forced)


def test_a_supplied_plan_may_keep_a_copy_across_a_diagonal_custom_gate() -> None:
    arch = _arch(compute=1)
    body = QuantumCircuit(1)
    body.rz(0.7, 0)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    mapped.append(body.to_gate(), [0])
    mapped.cx(0, 2)
    supplied = _plan_with(_cat(0, 0, 2))

    assert build_telegate_circuit(mapped, arch, supplied).n_ancillas == 2
    assert verify_telegate_equivalence(mapped, arch, supplied)


def test_nested_symbolic_gates_preserve_the_packet_and_cat_copy() -> None:
    from qiskit.circuit import Parameter

    from quport.hypergraph import build_distributable_packets, ebit_cost, ebit_report

    arch = _arch(compute=1)
    theta = Parameter("theta")
    phase = QuantumCircuit(1)
    phase.p(theta, 0)
    wrapped_phase = QuantumCircuit(1)
    wrapped_phase.append(phase.to_gate(), [0])
    wrapped_phase.rz(0.4, 0)
    controlled_rotation = QuantumCircuit(2)
    controlled_rotation.crx(theta, 0, 1)

    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    mapped.append(wrapped_phase.to_gate(), [0])
    mapped.append(controlled_rotation.to_gate(), [0, 2])

    part = [0, 0, 1, 1]
    packets = build_distributable_packets(mapped)
    plan = aggregate_remote_operations(mapped, arch)
    assert ebit_cost(packets, part, 2) == ebit_report(packets, part, 2).ebits == 1
    assert [block.gate_indices for block in plan.blocks] == [(0, 2)]
    assert plan.epr_pairs == 1
    expanded = build_telegate_circuit(mapped, arch, plan)
    assert list(expanded.circuit.parameters) == [theta]
    assert verify_telegate_equivalence(
        mapped.assign_parameters({theta: 0.7}), arch, plan
    )


@pytest.mark.parametrize("coherent", [False, True])
def test_telegate_preserves_each_binding_of_a_nested_controlled_phase(
    coherent: bool,
) -> None:
    from qiskit.circuit import IfElseOp, Parameter
    from qiskit.circuit.library import CPhaseGate
    from qiskit.quantum_info import Operator

    arch = _arch(compute=1)
    theta = Parameter("theta")
    mapped = QuantumCircuit(arch.n_phys, 1)
    with mapped.if_test((mapped.clbits[0], True)):
        mapped.append(CPhaseGate(theta, ctrl_state=0), [0, 2])

    def body(circuit: QuantumCircuit) -> QuantumCircuit:
        return next(
            item.operation.blocks[0]
            for item in circuit.data
            if isinstance(item.operation, IfElseOp)
        )

    symbolic = build_telegate_circuit(mapped, arch, coherent=coherent).circuit
    bound = symbolic.assign_parameters({theta: 0.125})
    assert body(mapped).data[0].operation.params == [theta]
    assert Operator(body(bound)).data == pytest.approx(
        Operator(CPhaseGate(0.125, ctrl_state=0)).data, abs=1e-15
    )

    earlier = mapped.assign_parameters({theta: 0.25})
    later = mapped.assign_parameters({theta: 0.75})
    for source, angle in ((earlier, 0.25), (later, 0.75), (mapped, 0.5)):
        emitted = build_telegate_circuit(source, arch, coherent=coherent).circuit
        if emitted.parameters:
            emitted = emitted.assign_parameters({theta: angle})
        assert Operator(body(emitted)).data == pytest.approx(
            Operator(CPhaseGate(angle, ctrl_state=0)).data, abs=1e-15
        )


def test_detaching_parameterized_blocks_reuses_unchanged_definition_scans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections import Counter

    from qiskit.circuit import Gate, Parameter

    from quport._qiskit_compat import _detach_parameterized_blocks

    angle = Parameter("angle")
    circuit = QuantumCircuit(1)
    circuit.rz(angle, 0)
    for depth in range(8):
        gate = Gate(f"twice_{depth}", 1, [angle])
        gate.definition = circuit
        circuit = QuantumCircuit(1)
        circuit.append(gate, [0], copy=False)
        circuit.append(gate, [0], copy=False)

    scans: Counter[int] = Counter()
    data = QuantumCircuit.data

    def counted_data(source: QuantumCircuit):
        scans[id(source)] += 1
        return data.fget(source)

    monkeypatch.setattr(QuantumCircuit, "data", property(counted_data, data.fset))
    assert _detach_parameterized_blocks(circuit) is circuit
    assert len(scans) == 9
    assert max(scans.values()) == 1


def test_unrelated_binding_keeps_shared_static_boxes_in_place() -> None:
    from qiskit.circuit import BoxOp, Parameter

    from quport._qiskit_compat import (
        _assign_parameters_copy,
        _detach_parameterized_blocks,
    )

    source = QuantumCircuit(1)
    source.x(0)
    for _ in range(8):
        box = BoxOp(source)
        source = QuantumCircuit(1)
        source.append(box, [0], copy=False)
        source.append(box, [0], copy=False)

    angle = Parameter("angle")
    source.p(angle, 0)
    assert _detach_parameterized_blocks(source) is source
    bound = _assign_parameters_copy(source, {angle: 0.25})
    assert bound.data[-1].operation.params == [0.25]
    assert source.data[-1].operation.params == [angle]
    assert bound.data[0].operation.blocks == source.data[0].operation.blocks


@pytest.mark.parametrize("as_gate", [True, False])
@pytest.mark.parametrize("annotated", [True, False])
def test_telegate_detaches_boxes_inside_an_authored_definition(
    as_gate: bool, annotated: bool
) -> None:
    from qiskit.circuit import (
        AnnotatedOperation,
        Gate,
        Instruction,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import CPhaseGate
    from qiskit.quantum_info import Operator

    arch = _arch(compute=1)
    theta = Parameter("theta")
    definition = QuantumCircuit(2)
    with definition.box():
        definition.append(CPhaseGate(theta, ctrl_state=0), [0, 1])

    if as_gate:
        wrapped = Gate("boxed_rotation", 2, [theta])
    else:
        wrapped = Instruction("boxed_rotation", 2, 0, [theta])
    wrapped.definition = definition

    mapped = QuantumCircuit(arch.n_phys)
    operation = AnnotatedOperation(wrapped, InverseModifier()) if annotated else wrapped
    mapped.append(operation, [0, 2])

    def box(circuit: QuantumCircuit) -> QuantumCircuit:
        for item in circuit.data:
            operation = item.operation
            if type(operation) is AnnotatedOperation:
                assert operation.modifiers == [InverseModifier()]
                operation = operation.base_op
            if operation.name == "boxed_rotation":
                return operation.definition.data[0].operation.blocks[0]
        raise AssertionError("missing boxed rotation")

    expanded = build_telegate_circuit(mapped, arch).circuit
    bound = expanded.assign_parameters({theta: 0.125})
    assert box(mapped).data[0].operation.params == [theta]
    assert Operator(box(bound)).data == pytest.approx(
        Operator(CPhaseGate(0.125, ctrl_state=0)).data, abs=1e-15
    )


@pytest.mark.parametrize("coherent", [False, True])
def test_a_symbolic_annotated_control_can_use_a_cat_copy(coherent: bool) -> None:
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        Parameter,
    )
    from qiskit.circuit.library import RXGate

    arch = _arch(compute=1)
    theta = Parameter("theta")
    gate = AnnotatedOperation(RXGate(theta), [InverseModifier(), ControlModifier(1, 0)])
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.append(gate, [0, 2])

    plan = aggregate_remote_operations(mapped, arch)
    assert [block.protocol for block in plan.blocks] == ["cat"]
    assert plan.blocks[0].root_phys == 0
    expanded = build_telegate_circuit(mapped, arch, plan, coherent=coherent)
    assert list(expanded.circuit.parameters) == [theta]
    assert verify_telegate_equivalence(
        mapped.assign_parameters({theta: 0.7}), arch, plan
    )


@pytest.mark.parametrize("nested", [False, True])
def test_wide_annotated_controls_verify_without_a_dense_operator(
    nested: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qiskit.circuit import AnnotatedOperation, ControlModifier
    from qiskit.circuit.library import XGate

    from quport.distributed import split_into_qpus
    from quport.hypergraph import build_distributable_packets, ebit_cost
    from quport.protocol import verify_distributed_program

    width = 11
    arch = _arch(compute=width)
    annotation = AnnotatedOperation(XGate(), [ControlModifier(width - 1)])
    body = QuantumCircuit(width)
    body.append(annotation, range(width))

    def reject_dense_matrix(_gate: AnnotatedOperation) -> None:
        pytest.fail(
            "Wide annotations should be synthesized for state-vector simulation"
        )

    monkeypatch.setattr(AnnotatedOperation, "to_matrix", reject_dense_matrix)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, arch.block)
    mapped.append(body.to_gate() if nested else annotation, range(width))
    mapped.cx(0, arch.block)

    part = [arch.qpu_of_phys(qubit) for qubit in range(arch.n_phys)]
    plan = aggregate_remote_operations(mapped, arch)
    assert (
        plan.epr_pairs == ebit_cost(build_distributable_packets(mapped), part, 2) == 1
    )
    assert verify_telegate_equivalence(mapped, arch, plan)

    split = split_into_qpus(mapped, arch)
    assert verify_distributed_program(
        mapped, split.local_circuits, split.remote_ops, arch
    )


@pytest.mark.parametrize("outer_inverse", [False, True])
@pytest.mark.parametrize("array_base", [False, True])
def test_wide_inherited_annotation_does_not_materialize_its_matrix(
    monkeypatch: pytest.MonkeyPatch, outer_inverse: bool, array_base: bool
) -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import XGate, ZGate
    from qiskit.synthesis import synth_mcx_noaux_v24

    from quport.protocol import verify_distributed_program

    class InheritedAnnotation(AnnotatedOperation):
        def copy(self):
            return type(self)(self.base_op.copy(), self.modifiers.copy())

    class AnnotationWithArray(InheritedAnnotation):
        def __array__(self, dtype=None, copy=None):
            return np.asarray(ZGate().to_matrix(), dtype=dtype)

    width = 11
    controls = list(range(width - 1))
    arch = _arch(n_qpus=1, compute=width, comm=0)
    mapped = QuantumCircuit(width)
    base = AnnotationWithArray(XGate(), []) if array_base else XGate()
    operation = InheritedAnnotation(base, ControlModifier(width - 1, 0))
    if outer_inverse:
        operation = AnnotatedOperation(operation, InverseModifier())
    mapped.append(operation, range(width))

    reference = QuantumCircuit(width)
    reference.x(controls)
    if array_base:
        reference.h(width - 1)
    reference.compose(synth_mcx_noaux_v24(len(controls)), inplace=True)
    if array_base:
        reference.h(width - 1)
    reference.x(controls)
    wrong = reference.copy()
    wrong.x(width - 1)

    def no_dense_matrix(_operation: AnnotatedOperation) -> None:
        pytest.fail("wide inherited annotation tried to form a full matrix")

    monkeypatch.setattr(AnnotatedOperation, "to_matrix", no_dense_matrix)
    assert verify_telegate_equivalence(mapped, arch)
    assert verify_distributed_program(mapped, {0: reference}, (), arch, atol=1e-12)
    assert not verify_distributed_program(mapped, {0: wrong}, (), arch, atol=1e-12)


@pytest.mark.parametrize("array_base", [False, True])
def test_verifiers_preserve_ordered_powers_of_authored_scalar_annotations(
    monkeypatch: pytest.MonkeyPatch, array_base: bool
) -> None:
    from math import pi

    import numpy as np
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import GlobalPhaseGate

    from quport import protocol

    class ScalarAnnotation(AnnotatedOperation):
        def copy(self):
            return type(self)(self.base_op.copy(), self.modifiers.copy())

    class ScalarMatrix(ScalarAnnotation):
        def to_matrix(self):
            return np.asarray([[np.exp(0.75j * pi)]])

    class ScalarArray(ScalarAnnotation):
        def __array__(self, dtype=None, copy=None):
            return np.asarray([[np.exp(0.75j * pi)]], dtype=dtype)

    # Exercise compact lowering without building a large test reference.
    width = 4
    arch = _arch(n_qpus=1, compute=width, comm=0)
    base_type = ScalarArray if array_base else ScalarMatrix
    base = base_type(GlobalPhaseGate(0.13), [])
    inner = AnnotatedOperation(base, [PowerModifier(2), ControlModifier(2, 0)])
    operation = AnnotatedOperation(inner, [ControlModifier(2, 3), PowerModifier(0.5)])
    mapped = QuantumCircuit(width)
    mapped.append(operation, mapped.qubits)

    def readout(angle: float) -> QuantumCircuit:
        circuit = QuantumCircuit(width)
        circuit.x(range(2, width))
        circuit.mcp(angle, list(range(width - 1)), width - 1)
        circuit.x(range(2, width))
        return circuit

    sdk_matrix = AnnotatedOperation.to_matrix

    def bounded_matrix(annotation):
        assert annotation.num_qubits < width
        return sdk_matrix(annotation)

    monkeypatch.setattr(AnnotatedOperation, "to_matrix", bounded_matrix)
    monkeypatch.setattr(protocol, "_MAX_DENSE_SIMULATION_QUBITS", 2)
    assert verify_telegate_equivalence(mapped, arch)
    assert protocol.verify_distributed_program(mapped, {0: readout(-pi / 4)}, (), arch)
    assert not protocol.verify_distributed_program(
        mapped, {0: readout(3 * pi / 4)}, (), arch
    )


@pytest.mark.parametrize("native", [False, True])
def test_wide_control_of_a_definition_with_a_scalar_matrix(
    monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, ControlModifier
    from qiskit.circuit.library import GlobalPhaseGate, UnitaryGate
    from qiskit.synthesis import synth_mcx_noaux_v24

    from quport import protocol

    phase = 0.7
    matrix = np.asarray([[np.exp(1j * phase)]])

    class ScalarAnnotation(AnnotatedOperation):
        def copy(self):
            return type(self)(self.base_op.copy(), self.modifiers.copy())

        def to_matrix(self):
            return matrix

    scalar = UnitaryGate(matrix) if native else ScalarAnnotation(GlobalPhaseGate(0), [])
    body = QuantumCircuit(1)
    body.append(scalar, [])
    body.x(0)

    width = 4
    arch = _arch(n_qpus=1, compute=width, comm=0)
    controls = list(range(width - 1))
    mapped = QuantumCircuit(width)
    mapped.append(AnnotatedOperation(body.to_gate(), ControlModifier(3)), mapped.qubits)

    wrong = synth_mcx_noaux_v24(len(controls))
    reference = wrong.copy()
    reference.mcp(phase, controls[:-1], controls[-1])

    monkeypatch.setattr(protocol, "_MAX_DENSE_SIMULATION_QUBITS", 2)
    assert verify_telegate_equivalence(mapped, arch)
    assert protocol.verify_distributed_program(mapped, {0: reference}, (), arch)
    assert not protocol.verify_distributed_program(mapped, {0: wrong}, (), arch)


@pytest.mark.parametrize("powers", [(2.0,), (2, -3), (0,)])
def test_wide_integer_annotation_powers_match_an_independent_readout(
    powers: tuple[int | float, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from math import prod

    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier

    from quport.distributed import split_into_qpus
    from quport.hypergraph import build_distributable_packets, ebit_cost
    from quport.protocol import verify_distributed_program

    def reject_dense_matrix(_gate: AnnotatedOperation) -> None:
        pytest.fail(
            "These exact integer powers can be simulated without a dense matrix"
        )

    monkeypatch.setattr(AnnotatedOperation, "to_matrix", reject_dense_matrix)
    width = 11
    arch = _arch(compute=width)
    theta = 0.6
    phase = 0.23
    exponent = prod(powers)
    base = QuantumCircuit(1, global_phase=phase)
    base.ry(theta, 0)
    annotation = AnnotatedOperation(base.to_gate(), [ControlModifier(width - 1, 0)])
    for power in powers:
        annotation = AnnotatedOperation(annotation, [PowerModifier(power)])

    root = width - 1 if exponent == 0 else 0
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.cx(root, arch.block)
    mapped.append(annotation, range(width))
    mapped.cx(root, arch.block)
    mapped.measure(width - 1, 0)

    plan = aggregate_remote_operations(mapped, arch)
    part = [arch.qpu_of_phys(qubit) for qubit in range(arch.n_phys)]
    assert (
        plan.epr_pairs == ebit_cost(build_distributable_packets(mapped), part, 2) == 1
    )
    assert verify_telegate_equivalence(mapped, arch, plan)

    # Powering the base scales its rotation and global phase by the exponent.
    # On open controls, that phase becomes observable on the unmeasured data.
    split = split_into_qpus(mapped, arch)
    local = split.local_circuits[0]
    equivalent = local.copy_empty_like()
    controls = list(range(width - 1))
    for instruction in local.data:
        if isinstance(instruction.operation, AnnotatedOperation):
            if exponent:
                equivalent.x(controls)
                equivalent.mcp(phase * exponent, controls[:-1], controls[-1])
                equivalent.mcry(
                    theta * exponent,
                    controls,
                    width - 1,
                    mode="noancilla",
                    use_basis_gates=True,
                )
                equivalent.x(controls)
        else:
            equivalent.append(instruction)

    assert verify_distributed_program(
        mapped, {**split.local_circuits, 0: equivalent}, split.remote_ops, arch
    )


@pytest.mark.parametrize("power", [0.5, 47])
def test_wide_controlled_powers_only_synthesize_a_matrix_for_the_base(
    power: int | float, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.quantum_info import Operator

    from quport.distributed import split_into_qpus
    from quport.protocol import _synthesize_wide_annotation, verify_distributed_program

    body = QuantumCircuit(1, global_phase=0.31)
    body.rx(0.4, 0)
    body.rz(0.67, 0)
    gate = body.to_gate()

    def annotated(controls: int) -> AnnotatedOperation:
        inner = AnnotatedOperation(
            gate, [ControlModifier(controls, 0), PowerModifier(-3)]
        )
        return AnnotatedOperation(
            inner,
            [InverseModifier(), ControlModifier(controls, 1), PowerModifier(power)],
        )

    # Qiskit's direct matrix construction fits on three qubits. Check exact
    # observable phase and control-state ordering against the same modifiers.
    small = annotated(1)
    optimized = _synthesize_wide_annotation(small)
    assert optimized is not None
    np.testing.assert_allclose(
        Operator(optimized).data, Operator(small).data, atol=1e-10
    )

    to_matrix = AnnotatedOperation.to_matrix

    def only_base_matrix(operation: AnnotatedOperation):
        assert operation.num_qubits == 1
        return to_matrix(operation)

    monkeypatch.setattr(AnnotatedOperation, "to_matrix", only_base_matrix)
    arch = _arch(n_qpus=1, compute=11, comm=0)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(annotated(5), range(mapped.num_qubits))
    program = split_into_qpus(mapped, arch)
    assert verify_telegate_equivalence(mapped, arch)
    assert verify_distributed_program(
        mapped, program.local_circuits, program.remote_ops, arch
    )


@pytest.mark.parametrize("power", [0.5, 47])
def test_large_evolution_inside_the_base_of_a_wide_controlled_power(
    power: int | float, monkeypatch: pytest.MonkeyPatch
) -> None:
    from math import cos, sin

    import numpy as np
    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import MatrixExponential

    from quport import protocol

    # Trigger the wide path while retaining an independently checkable matrix.
    monkeypatch.setattr(protocol, "_MAX_DENSE_SIMULATION_QUBITS", 2)
    time = 1e16
    body = QuantumCircuit(1, global_phase=0.3125)
    body.append(
        PauliEvolutionGate(
            SparsePauliOp.from_list([("X", 3.0), ("Z", 4.0), ("I", 0.125)]),
            time=time,
            synthesis=MatrixExponential(),
        ),
        [0],
    )
    mapped = QuantumCircuit(3)
    mapped.append(
        AnnotatedOperation(
            body.to_gate(), [ControlModifier(2, 1), PowerModifier(power)]
        ),
        mapped.qubits,
    )

    angle = 5 * time
    eigenphase = complex(cos(angle), -sin(angle))
    scalar = complex(cos(time / 8), -sin(time / 8)) * complex(cos(0.3125), sin(0.3125))
    identity = np.eye(2)
    axis = np.array([[4, 3], [3, -4]]) / 5
    powered = (
        (scalar * eigenphase) ** power * (identity + axis)
        + (scalar * eigenphase.conjugate()) ** power * (identity - axis)
    ) / 2
    matrix = np.eye(8, dtype=complex)
    matrix[1::4, 1::4] = powered
    expected = QuantumCircuit(3)
    expected.unitary(matrix, expected.qubits)
    arch = _arch(n_qpus=1, compute=3, comm=0)
    assert protocol.verify_distributed_program(mapped, {0: expected}, [], arch)


@pytest.mark.parametrize("kind", ["clifford", "pauli", "permutation"])
def test_wide_builtin_operations_use_compact_statevector_synthesis(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qiskit.circuit.library import PauliGate, PermutationGate
    from qiskit.quantum_info import Clifford

    from quport.protocol import verify_distributed_program

    width = 11
    arch = _arch(n_qpus=1, compute=width, comm=0)
    primitive = QuantumCircuit(width)
    if kind == "clifford":
        primitive.h(0)
        primitive.cx(0, width - 1)
        primitive.s(2)
        operation = Clifford(primitive)
    elif kind == "pauli":
        primitive.x(0)
        primitive.y(2)
        primitive.z(width - 1)
        original = PauliGate("I" * width)
        assert not original.definition.data
        original.params = ["Z" + "I" * (width - 4) + "YIX"]
        body = QuantumCircuit(width, global_phase=0.25)
        body.append(original, body.qubits)
        operation = body.to_gate()
        primitive.global_phase = body.global_phase
    else:
        primitive.swap(0, 1)
        primitive.swap(1, 2)
        operation = PermutationGate([1, 2, 0, *range(3, width)])

    mapped = QuantumCircuit(width)
    operands = [*range(2, width), 0, 1]
    mapped.append(operation, operands)
    expected = QuantumCircuit(width)
    expected.compose(primitive, qubits=operands, inplace=True)

    def forbid_dense_matrix(self: object) -> None:
        raise AssertionError(f"wide {type(self).__name__} matrix allocation")

    for gate_type in (Clifford, PauliGate, PermutationGate):
        monkeypatch.setattr(gate_type, "to_matrix", forbid_dense_matrix)

    assert verify_telegate_equivalence(mapped, arch)
    assert verify_distributed_program(mapped, {0: expected}, (), arch)


@pytest.mark.parametrize("power", [33, -33, 34, -34])
@pytest.mark.parametrize("controlled", [False, True])
def test_wide_pauli_powers_verify_without_dense_matrices(
    power: int, controlled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.circuit.library import PauliGate, XGate, YGate, ZGate

    from quport.protocol import verify_distributed_program

    width = 11
    n_controls = 2 if controlled else 0
    arch = _arch(n_qpus=1, compute=width + n_controls, comm=0)
    pauli = PauliGate("I" * width)
    assert not pauli.definition.data
    pauli.params = ["Z" + "I" * (width - 4) + "YIX"]
    if controlled:
        inner = AnnotatedOperation(pauli, [ControlModifier(1, 0), InverseModifier()])
        operation = AnnotatedOperation(
            inner, [PowerModifier(power), ControlModifier(1)]
        )
    else:
        operation = AnnotatedOperation(pauli, PowerModifier(power))
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(operation, mapped.qubits)

    expected = QuantumCircuit(arch.n_phys)
    if power % 2:
        if controlled:
            expected.x(1)
        for gate, target in [(XGate(), 0), (YGate(), 2), (ZGate(), width - 1)]:
            if controlled:
                expected.append(
                    gate.control(2, annotated=False), [0, 1, target + n_controls]
                )
            else:
                expected.append(gate, [target])
        if controlled:
            expected.x(1)

    def forbid_dense_matrix(self: object) -> None:
        raise AssertionError(f"wide {type(self).__name__} matrix allocation")

    monkeypatch.setattr(AnnotatedOperation, "to_matrix", forbid_dense_matrix)
    monkeypatch.setattr(PauliGate, "to_matrix", forbid_dense_matrix)
    assert verify_telegate_equivalence(mapped, arch)
    assert verify_distributed_program(mapped, {0: expected}, (), arch)


@pytest.mark.parametrize("power", [None, -35, 34, -33, 36])
@pytest.mark.parametrize("controlled", [False, True])
def test_wide_fourier_transform_uses_exact_compact_synthesis(
    power: int | None, controlled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from math import pi

    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import QFTGate

    from quport.protocol import verify_distributed_program

    width = 11
    arch = _arch(n_qpus=1, compute=width + controlled, comm=0)
    transform = QFTGate(width)
    # Its direct matrix still represents the exact Fourier transform.
    transform.definition = QuantumCircuit(width)
    operation = transform
    modifiers = [ControlModifier(1, 0)] if controlled else []
    if power is not None:
        modifiers.append(PowerModifier(power))
    if modifiers:
        operation = AnnotatedOperation(transform, modifiers)

    mapped = QuantumCircuit(arch.n_phys)
    operands = [*range(1, arch.n_phys), 0]
    mapped.append(operation, operands)

    primitive = QuantumCircuit(width)
    for target in reversed(range(width)):
        primitive.h(target)
        for control in range(target):
            primitive.cp(pi / 2 ** (target - control), control, target)
    for low in range(width // 2):
        primitive.swap(low, width - low - 1)

    expected = QuantumCircuit(arch.n_phys)
    exponent = 1 if power is None else power % 4
    if exponent:
        primitive = primitive.repeat(exponent)
        if controlled:
            expected.append(
                primitive.to_gate().control(1, ctrl_state=0, annotated=False), operands
            )
        else:
            expected.compose(primitive, qubits=operands, inplace=True)

    def forbid_dense_matrix(self: object) -> None:
        raise AssertionError(f"wide {type(self).__name__} matrix allocation")

    monkeypatch.setattr(QFTGate, "to_matrix", forbid_dense_matrix)
    monkeypatch.setattr(AnnotatedOperation, "to_matrix", forbid_dense_matrix)
    assert verify_telegate_equivalence(mapped, arch)
    assert verify_distributed_program(mapped, {0: expected}, (), arch)


@pytest.mark.parametrize(
    ("kind", "exponent"),
    [
        ("hadamard", 1e16),
        ("hadamard", 10**50 + 1),
        ("fourier", 1e16),
        ("fourier", 10**50 + 2),
        ("fourier", -(10**50) - 3),
        ("fourier", -(10**50) - 1),
    ],
)
def test_compiler_and_verifier_reduce_exact_finite_order_powers(
    kind: str, exponent: int | float, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.circuit.library import HGate, QFTGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    if kind == "hadamard":
        base = HGate()
        primitive = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        period = 2
    else:
        base = QFTGate(2)
        indices = np.arange(4)
        primitive = np.exp(0.5j * np.pi * np.outer(indices, indices)) / 2
        period = 4
    # The outer control is wire zero, and the inner one is wire one. Only
    # control state 01 applies the inverse power of the primitive matrix.
    inner = AnnotatedOperation(base, [ControlModifier(1, 0), InverseModifier()])
    operation = AnnotatedOperation(inner, [PowerModifier(exponent), ControlModifier(1)])
    width = operation.num_qubits
    mapped = QuantumCircuit(width)
    mapped.append(operation, mapped.qubits)
    arch = _arch(n_qpus=1, compute=width, comm=0)
    matrix = np.eye(1 << width, dtype=complex)
    active = np.arange(1, 1 << width, 4)
    residue = -int(exponent) % period
    matrix[np.ix_(active, active)] = np.linalg.matrix_power(primitive, residue)
    expected = QuantumCircuit(width)
    expected.unitary(matrix, expected.qubits)

    assert verify_distributed_program(mapped, {0: expected}, (), arch)
    if residue:
        assert not verify_distributed_program(
            mapped, {0: QuantumCircuit(width)}, (), arch
        )

    original_power = QuantumCircuit.power

    def bounded_power(circuit, power, *args, **kwargs):
        assert abs(power) <= 4, "native synthesis received an unreduced power"
        return original_power(circuit, power, *args, **kwargs)

    monkeypatch.setattr(QuantumCircuit, "power", bounded_power)
    translated = _translate_to_basis(mapped, ("u", "cx"), 0)
    np.testing.assert_allclose(Operator(translated).data, matrix, atol=6e-13, rtol=0)


@pytest.mark.parametrize("power", [34, -33, 45, 10**60 + 3])
@pytest.mark.parametrize("controlled", [False, True])
def test_wide_integer_permutation_power_uses_compact_synthesis(
    power: int, controlled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.circuit.library import PermutationGate, SwapGate, UnitaryGate

    from quport.protocol import verify_distributed_program

    width = 11
    n_controls = 2 if controlled else 0
    arch = _arch(n_qpus=1, compute=width + n_controls, comm=0)
    permutation = PermutationGate([1, 2, 0, 4, 5, 6, 7, 3, 8, 9, 10])
    permutation.definition = QuantumCircuit(width)
    if controlled:
        inner = AnnotatedOperation(
            permutation, [ControlModifier(1, 0), InverseModifier()]
        )
        operation = AnnotatedOperation(
            inner, [PowerModifier(power), ControlModifier(1)]
        )
    else:
        operation = AnnotatedOperation(permutation, PowerModifier(power))
    mapped = QuantumCircuit(arch.n_phys)
    operands = [*range(2, arch.n_phys), 0, 1]
    mapped.append(operation, operands)

    expected = QuantumCircuit(arch.n_phys)
    exponent = -power if controlled else power
    if controlled:
        expected.x(operands[1])
        controlled_swap = AnnotatedOperation(SwapGate(), ControlModifier(2))
        swap = UnitaryGate(controlled_swap.to_matrix())
    else:
        swap = SwapGate()
    for start, length in [(0, 3), (3, 5)]:
        for _ in range(exponent % length):
            for index in range(start, start + length - 1):
                offset = index + n_controls
                expected.append(
                    swap,
                    [*operands[:n_controls], operands[offset], operands[offset + 1]],
                )
    if controlled:
        expected.x(operands[1])

    def forbid_dense_matrix(self: object) -> None:
        raise AssertionError(f"wide {type(self).__name__} matrix allocation")

    monkeypatch.setattr(PermutationGate, "to_matrix", forbid_dense_matrix)
    monkeypatch.setattr(AnnotatedOperation, "to_matrix", forbid_dense_matrix)
    assert verify_telegate_equivalence(mapped, arch)
    assert verify_distributed_program(mapped, {0: expected}, (), arch)


@pytest.mark.parametrize("power", [10**60 + 1, -(10**60) - 1])
@pytest.mark.parametrize("replacement", [False, True])
def test_wide_integer_linear_powers_preserve_the_executed_map(
    power: int, replacement: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )
    from qiskit.circuit.library import LinearFunction

    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    width = 11
    primitive = QuantumCircuit(width)
    primitive.cx(0, 1)
    primitive.cx(1, 0)
    primitive.swap(width - 2, width - 1)
    if replacement:
        base = LinearFunction(QuantumCircuit(width))
        base.definition = primitive
    else:
        base = LinearFunction(primitive)

    inner = AnnotatedOperation(base, [ControlModifier(1, 0), InverseModifier()])
    operation = AnnotatedOperation(inner, [PowerModifier(power), ControlModifier(1)])
    arch = _arch(n_qpus=1, compute=operation.num_qubits, comm=0)
    operands = [*range(2, operation.num_qubits), 0, 1]
    mapped = QuantumCircuit(operation.num_qubits)
    mapped.append(operation, operands)

    # The first two CX gates have order three together, and the independent
    # SWAP has order two. The inverse power therefore needs at most five runs.
    expected = mapped.copy_empty_like()
    expected.x(operands[1])
    for _ in range(-power % 6):
        for item in primitive.data:
            targets = [operands[primitive.find_bit(q).index + 2] for q in item.qubits]
            controlled = AnnotatedOperation(item.operation, ControlModifier(2))
            expected.unitary(controlled.to_matrix(), [*operands[:2], *targets])
    expected.x(operands[1])

    def forbid_dense_matrix(_gate: AnnotatedOperation) -> None:
        pytest.fail("the linear power should not use a dense matrix")

    original_power = QuantumCircuit.power

    def bounded_power(circuit, exponent, *args, **kwargs):
        assert abs(exponent) <= 6, "native synthesis received an unreduced power"
        return original_power(circuit, exponent, *args, **kwargs)

    monkeypatch.setattr(AnnotatedOperation, "to_matrix", forbid_dense_matrix)
    monkeypatch.setattr(QuantumCircuit, "power", bounded_power)
    assert verify_distributed_program(mapped, {0: expected}, (), arch)
    translated = _translate_to_basis(mapped, ("u", "cx"), 0)
    assert verify_distributed_program(translated, {0: expected}, (), arch)


def test_compact_synthesis_respects_custom_gate_subclasses() -> None:
    from qiskit.circuit import AnnotatedOperation, PowerModifier
    from qiskit.circuit.library import PauliGate, PermutationGate, QFTGate

    from quport.protocol import _lower_for_statevector

    class CustomPermutationGate(PermutationGate):
        def to_matrix(self) -> None:
            raise AssertionError("test only checks circuit rewriting")

    class CustomPauliGate(PauliGate):
        def to_matrix(self) -> None:
            raise AssertionError("test only checks circuit rewriting")

    class CustomQFTGate(QFTGate):
        def to_matrix(self) -> None:
            raise AssertionError("test only checks circuit rewriting")

    width = 11
    circuit = QuantumCircuit(width)
    custom_permutation = CustomPermutationGate(list(range(width)))
    circuit.append(custom_permutation, circuit.qubits)
    circuit.append(
        AnnotatedOperation(custom_permutation, PowerModifier(34)), circuit.qubits
    )
    custom_power = AnnotatedOperation(CustomPauliGate("X" * width), PowerModifier(34))
    circuit.append(custom_power, circuit.qubits)
    custom_transform = CustomQFTGate(width)
    circuit.append(custom_transform, circuit.qubits)
    circuit.append(
        AnnotatedOperation(custom_transform, PowerModifier(36)), circuit.qubits
    )

    assert _lower_for_statevector(circuit) is circuit


def test_compact_synthesis_preserves_a_custom_singleton_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qiskit.circuit.library import PauliGate
    from qiskit.circuit.singleton import SingletonGate

    from quport import protocol

    class SingletonPauli(SingletonGate):
        def __init__(self) -> None:
            super().__init__("singleton_pauli", 3, [])

        def _define(self) -> None:
            circuit = QuantumCircuit(3, global_phase=0.31)
            circuit.append(PauliGate("XYZ"), circuit.qubits)
            self.definition = circuit

    monkeypatch.setattr(protocol, "_MAX_DENSE_SIMULATION_QUBITS", 2)
    gate = SingletonPauli()
    original = gate.definition
    assert not gate.mutable
    arch = _arch(n_qpus=1, compute=3, comm=0)
    mapped = QuantumCircuit(3)
    mapped.append(gate, mapped.qubits)

    expected = QuantumCircuit(3, global_phase=0.31)
    expected.z(0)
    expected.y(1)
    expected.x(2)
    assert protocol.verify_telegate_equivalence(mapped, arch)
    assert protocol.verify_distributed_program(mapped, {0: expected}, (), arch)
    assert gate.definition is original


@pytest.mark.parametrize("nested", [False, True])
def test_verifier_uses_custom_annotations_matrix(
    nested: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import XGate
    from qiskit.quantum_info import Operator

    from quport import protocol

    class CustomAnnotation(AnnotatedOperation):
        def copy(self):
            return type(self)(self.base_op.copy(), self.modifiers.copy())

        def to_matrix(self):
            circuit = QuantumCircuit(self.num_qubits)
            circuit.z(0)
            return Operator(circuit)

    # Exercise wide lowering while the custom operator fits in an 8x8 matrix.
    monkeypatch.setattr(protocol, "_MAX_DENSE_SIMULATION_QUBITS", 2)
    arch = _arch(n_qpus=1, compute=3, comm=0)
    custom = CustomAnnotation(XGate(), ControlModifier(2))
    operation = AnnotatedOperation(custom, InverseModifier()) if nested else custom
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(operation, mapped.qubits)

    expected = mapped.copy_empty_like()
    expected.z(0)
    different = mapped.copy_empty_like()
    different.ccx(0, 1, 2)
    assert protocol.verify_distributed_program(mapped, {0: expected}, (), arch)
    assert not protocol.verify_distributed_program(mapped, {0: different}, (), arch)


def test_aggregation_uses_a_custom_annotation_actual_matrix() -> None:
    from qiskit.circuit import AnnotatedOperation, ControlModifier
    from qiskit.circuit.library import SwapGate, XGate

    class CustomAnnotation(AnnotatedOperation):
        def copy(self):
            return type(self)(self.base_op.copy(), self.modifiers.copy())

        def to_matrix(self):
            return SwapGate().to_matrix()

    arch = _arch(n_qpus=2, compute=1, comm=1)
    circuit = QuantumCircuit(arch.n_phys)
    operation = CustomAnnotation(XGate(), ControlModifier(1))
    circuit.append(operation, [0, arch.block_of_qpu(1).compute[0]])

    plan = aggregate_remote_operations(circuit, arch)
    (block,) = plan.blocks
    assert block.protocol == "teleport"
    assert verify_telegate_equivalence(circuit, arch, plan)


@pytest.mark.parametrize(
    ("base_width", "controlled"), [(1, True), (3, True), (3, False)]
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_verifier_uses_custom_base_matrix_for_control_and_inverse(
    base_width: int, controlled: bool, wrapped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        Gate,
        InverseModifier,
    )
    from qiskit.quantum_info import Operator

    from quport import protocol

    phase = 0.21

    class CustomMatrixGate(Gate):
        def __init__(self):
            super().__init__("custom", base_width, [])
            self.definition = QuantumCircuit(base_width)
            self.definition.x(0)

        def to_matrix(self):
            circuit = QuantumCircuit(self.num_qubits, global_phase=phase)
            circuit.z(0)
            return Operator(circuit).data

    # Both paths are exercised without allocating a large matrix. Two controls
    # widen the annotation enough to lower while the one-qubit base stays small.
    monkeypatch.setattr(protocol, "_MAX_DENSE_SIMULATION_QUBITS", 2)
    direct_matrix = AnnotatedOperation.to_matrix

    def only_wide_base_uses_full_matrix(operation: AnnotatedOperation):
        assert operation.base_op.num_qubits > 2
        return direct_matrix(operation)

    monkeypatch.setattr(
        AnnotatedOperation, "to_matrix", only_wide_base_uses_full_matrix
    )
    arch = _arch(n_qpus=1, compute=base_width + 2 * controlled, comm=0)
    modifier = ControlModifier(2) if controlled else InverseModifier()
    base = CustomMatrixGate()
    if wrapped:
        for _ in range(2):
            body = QuantumCircuit(base_width, global_phase=0.17)
            body.append(base, body.qubits)
            base = body.to_gate()
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(AnnotatedOperation(base, modifier), mapped.qubits)

    expected = mapped.copy_empty_like()
    different = mapped.copy_empty_like()
    if controlled:
        expected.cp(phase + (0.34 if wrapped else 0), 0, 1)
        expected.ccz(0, 1, 2)
        different.ccx(0, 1, 2)
    else:
        expected.z(0)
        different.x(0)
    assert protocol.verify_distributed_program(mapped, {0: expected}, (), arch)
    assert not protocol.verify_distributed_program(mapped, {0: different}, (), arch)


def test_annotation_synthesis_stops_at_a_cyclic_gate_definition() -> None:
    from qiskit.circuit import Gate

    from quport.protocol import _base_for_annotation_synthesis

    gate = Gate("cyclic", 1, [])
    definition = QuantumCircuit(1)
    definition.append(gate, [0], copy=False)
    gate.definition = definition

    assert _base_for_annotation_synthesis(gate) is None


@pytest.mark.parametrize(
    ("marked", "wrapped", "controls"),
    [
        (False, False, 2),
        (True, False, 2),
        (False, True, 2),
        (True, True, 2),
        (False, False, 10),
        (True, False, 10),
    ],
)
def test_wide_annotation_respects_bare_and_embedded_matrix_precedence(
    marked: bool, wrapped: bool, controls: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, ControlModifier, Gate
    from qiskit.circuit.library import SGate, XGate, ZGate
    from qiskit.quantum_info import Operator
    from qiskit.synthesis import synth_mcx_noaux_v24

    from quport import protocol

    def array_matrix(self, dtype=None, copy=None) -> np.ndarray:
        return np.array([[0, 1], [1, 0]], dtype=dtype)

    def method_matrix(self) -> np.ndarray:
        return np.array([[1, 0], [0, -1]], dtype=complex)

    class CustomGate(Gate):
        __array__ = array_matrix
        to_matrix = method_matrix

        def __init__(self):
            super().__init__("custom_precedence", 1, [])

    class MarkedGate(SGate):
        __array__ = array_matrix
        to_matrix = method_matrix

    base = MarkedGate() if marked else CustomGate()
    expected = XGate()
    if wrapped:
        body = QuantumCircuit(1)
        body.append(base, [0])
        base = body.to_gate()
        expected = SGate() if marked else ZGate()

    width = base.num_qubits + controls
    mapped = QuantumCircuit(width)
    mapped.append(AnnotatedOperation(base, ControlModifier(controls, 1)), mapped.qubits)

    def controlled(gate: Gate) -> QuantumCircuit:
        circuit = QuantumCircuit(width)
        if isinstance(gate, SGate):
            circuit.append(
                gate.control(controls, ctrl_state=1, annotated=False), circuit.qubits
            )
            return circuit
        # Use the controlled X circuit for Z too, avoiding a wide matrix.
        conjugate = isinstance(gate, ZGate)
        if conjugate:
            circuit.h(controls)
        open_controls = range(1, controls)
        circuit.x(open_controls)
        circuit.compose(synth_mcx_noaux_v24(controls), inplace=True)
        circuit.x(open_controls)
        if conjugate:
            circuit.h(controls)
        return circuit

    reference = controlled(expected)
    different = controlled(XGate() if wrapped else ZGate())
    if controls == 2:
        np.testing.assert_allclose(
            Operator(mapped).data, Operator(reference).data, atol=1e-14
        )
        monkeypatch.setattr(protocol, "_MAX_DENSE_SIMULATION_QUBITS", 2)

    def no_dense_annotation(_operation):
        pytest.fail("this annotation can be verified without its full matrix")

    monkeypatch.setattr(AnnotatedOperation, "to_matrix", no_dense_annotation)
    arch = _arch(n_qpus=1, compute=width, comm=0)
    assert protocol.verify_distributed_program(mapped, {0: reference}, (), arch)
    assert not protocol.verify_distributed_program(mapped, {0: different}, (), arch)


@pytest.mark.parametrize("stored_unitary", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_wide_annotation_of_a_manual_definition_uses_stored_instructions(
    stored_unitary: bool, wrapped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, ControlModifier, Gate
    from qiskit.circuit.library import SGate, UnitaryGate, XGate, ZGate
    from qiskit.quantum_info import Operator

    from quport import protocol

    class MarkedOverride(SGate):
        def to_matrix(self):
            return XGate().to_matrix()

        def __array__(self, dtype=None, copy=None):
            return np.asarray(XGate(), dtype=dtype)

    class StoredOverride(UnitaryGate):
        def to_matrix(self):
            return XGate().to_matrix()

        def __array__(self, dtype=None, copy=None):
            return np.asarray(XGate(), dtype=dtype)

    native = ZGate() if stored_unitary else SGate()
    base: Gate = (
        StoredOverride(native.to_matrix()) if stored_unitary else MarkedOverride()
    )
    if wrapped:
        body = QuantumCircuit(1)
        body.append(base, [0], copy=False)
        # Constructing the enclosing definition directly retains the Python
        # subclass in body.data, even when execution uses the packed gate.
        base = Gate("manual_wrapper", 1, [])
        base.definition = body

    arch = _arch(n_qpus=1, compute=3, comm=0)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(AnnotatedOperation(base, ControlModifier(2, 0)), mapped.qubits)
    expected, other = (native, XGate()) if wrapped else (XGate(), native)
    reference = mapped.copy_empty_like()
    reference.append(
        expected.control(2, ctrl_state=0, annotated=False), reference.qubits
    )
    different = mapped.copy_empty_like()
    different.append(other.control(2, ctrl_state=0, annotated=False), different.qubits)
    np.testing.assert_allclose(
        Operator(mapped).data, Operator(reference).data, atol=1e-14
    )

    def no_dense_annotation(_operation):
        pytest.fail("the wide annotation should use its small base circuit")

    monkeypatch.setattr(protocol, "_MAX_DENSE_SIMULATION_QUBITS", 2)
    monkeypatch.setattr(AnnotatedOperation, "to_matrix", no_dense_annotation)
    np.testing.assert_allclose(
        Operator(protocol._lower_for_statevector(mapped)).data,
        Operator(reference).data,
        atol=1e-14,
        rtol=0,
    )
    assert protocol.verify_distributed_program(mapped, {0: reference}, (), arch)
    assert not protocol.verify_distributed_program(mapped, {0: different}, (), arch)


@pytest.mark.parametrize("power", [1, 3])
def test_wide_uncontrolled_power_preserves_bare_array_override(
    power: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, PowerModifier
    from qiskit.circuit.library import UnitaryGate, XGate, ZGate

    from quport import protocol

    class ArrayOverride(UnitaryGate):
        def __array__(self, dtype=None, copy=None):
            matrix = np.kron(np.eye(4), XGate().to_matrix())
            return np.asarray(matrix, dtype=dtype)

    stored = np.kron(np.eye(4), ZGate().to_matrix())
    arch = _arch(n_qpus=1, compute=3, comm=0)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(
        AnnotatedOperation(ArrayOverride(stored), PowerModifier(power)), mapped.qubits
    )
    reference = mapped.copy_empty_like()
    reference.x(0)
    different = mapped.copy_empty_like()
    different.z(0)

    monkeypatch.setattr(protocol, "_MAX_DENSE_SIMULATION_QUBITS", 2)
    assert protocol.verify_distributed_program(mapped, {0: reference}, (), arch)
    assert not protocol.verify_distributed_program(mapped, {0: different}, (), arch)


@pytest.mark.parametrize(
    ("wrapper", "matrix_kind"),
    [
        ("bare", "method"),
        ("bare", "array"),
        ("bare", "definition"),
        ("gate", "method"),
        ("gate", "array"),
        ("gate", "definition"),
        ("annotation", "method"),
        ("annotation", "array"),
    ],
)
def test_compilation_uses_qiskits_matrix_precedence_for_custom_annotations(
    wrapper: str, matrix_kind: str
) -> None:
    import numpy as np
    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        Gate,
        InverseModifier,
    )
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info import Operator

    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    class MatrixGate(Gate):
        def __init__(self):
            super().__init__("custom_matrix", 1, [])
            self.definition = QuantumCircuit(1)
            self.definition.rz(0.8, 0)

        def to_matrix(self) -> np.ndarray:
            if matrix_kind == "definition":
                raise QiskitError("use the definition")
            return np.diag(np.exp(1j * np.array([-0.4, 1.1])))

    class ArrayGate(MatrixGate):
        def __array__(self, dtype=None, copy=None):
            phase = np.diag(np.exp(1j * np.array([0.2, 0.9])))
            return np.array(phase, dtype=dtype)

    base: Gate = ArrayGate() if matrix_kind == "array" else MatrixGate()
    angles = (-0.4, 0.4) if matrix_kind == "definition" else (-0.4, 1.1)
    if wrapper != "gate" and matrix_kind == "array":
        angles = (0.2, 0.9)
    header = 0.0
    if wrapper != "bare":
        header = 0.23
        body = QuantumCircuit(1, global_phase=header)
        if wrapper == "annotation":
            body.append(AnnotatedOperation(base, InverseModifier()), [0])
            angles = (-angles[0], -angles[1])
        else:
            body.append(base, [0])
        base = body.to_gate()

    operation = AnnotatedOperation(base, [ControlModifier(2, 1), InverseModifier()])
    mapped = QuantumCircuit(3)
    mapped.append(operation, [0, 1, 2])

    # Controls are active on little-endian state 01. The inverse applies to
    # both the active target phases and the header of a wrapped base.
    matrix = np.eye(8, dtype=complex)
    matrix[1, 1], matrix[5, 5] = np.exp(-1j * (np.array(angles) + header))
    np.testing.assert_allclose(Operator(mapped).data, matrix, atol=1e-14, rtol=0)
    translated = _translate_to_basis(mapped, ("u", "cx"), 0)
    np.testing.assert_allclose(Operator(translated).data, matrix, atol=1e-13, rtol=0)
    arch = _arch(n_qpus=1, compute=3, comm=0)
    assert verify_distributed_program(mapped, {0: translated}, (), arch)


def test_verifiers_reject_a_cyclic_definition_before_simulation() -> None:
    from qiskit.circuit import Gate

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=1, comm=0)
    gate = Gate("cyclic", 1, [])
    definition = QuantumCircuit(1)
    definition.append(gate, [0], copy=False)
    gate.definition = definition
    mapped = QuantumCircuit(1)
    mapped.append(gate, [0], copy=False)

    with pytest.raises(ValueError, match=r"cyclic definition \(cyclic\)"):
        verify_telegate_equivalence(mapped, arch)
    with pytest.raises(ValueError, match=r"cyclic definition \(cyclic\)"):
        verify_distributed_program(mapped, {0: mapped}, [], arch)
    with pytest.raises(ValueError, match=r"cyclic definition \(cyclic\)"):
        verify_distributed_program(QuantumCircuit(1), {0: mapped}, [], arch)


def test_a_wide_matrix_only_inverse_keeps_the_existing_simulation_path() -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, Gate, PowerModifier

    from quport.protocol import _lower_for_statevector

    class MatrixOnlyGate(Gate):
        def to_matrix(self) -> np.ndarray:
            return np.diag(np.exp(0.001j * np.arange(2**self.num_qubits)))

    width = 11
    circuit = QuantumCircuit(width)
    base = MatrixOnlyGate("matrix_only", width, [])
    circuit.append(AnnotatedOperation(base, PowerModifier(-2)), range(width))

    assert _lower_for_statevector(circuit) is circuit


def test_both_verifiers_refuse_unbound_parameters_with_a_value_error() -> None:
    from qiskit.circuit import Parameter

    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.rx(Parameter("theta"), 0)
    program = split_into_qpus(mapped, arch)

    with pytest.raises(ValueError, match="unbound parameters \\(theta\\)"):
        verify_telegate_equivalence(mapped, arch)
    with pytest.raises(ValueError, match="unbound parameters \\(theta\\)"):
        verify_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )


@pytest.mark.parametrize("blocks", [None, 5, "blocks", "generator"])
def test_a_plan_whose_blocks_are_not_a_sequence_is_refused(blocks: object) -> None:
    """These raised a bare TypeError, and a generator was used up by the check."""
    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    if blocks == "generator":
        blocks = (block for block in [_cat(0, 1)])
    plan = AggregationPlan(
        blocks=blocks,  # type: ignore[arg-type]
        remote_gates=1,
        epr_pairs=1,
        baseline_epr_pairs=1,
        unschedulable_gates=0,
        evictions=0,
        peak_cat_copies=(0, 1),
    )

    with pytest.raises(ValueError, match="plan.blocks must be a sequence"):
        build_telegate_circuit(mapped, arch, plan)
    with pytest.raises(ValueError, match="plan.blocks must be a sequence"):
        verify_telegate_equivalence(mapped, arch, plan)


def _unitary_named(name: str) -> object:
    """An ``X`` packaged as a custom gate called ``name``."""
    body = QuantumCircuit(1)
    body.x(0)
    gate = body.to_gate()
    gate.name = name
    return gate


def test_a_gate_named_barrier_is_not_dropped_from_the_comparison() -> None:
    """A custom X gate named barrier invalidates a live cat copy."""
    arch = _arch(compute=1)
    wrong = _plan_with(_cat(0, 1, 3))
    for name in ("myx", "barrier"):
        mapped = QuantumCircuit(arch.n_phys)
        mapped.h(0)
        mapped.cx(0, 2)
        mapped.append(_unitary_named(name), [0])
        mapped.cx(0, 2)

        assert not verify_telegate_equivalence(mapped, arch, wrong), name


@pytest.mark.parametrize("wrapped", [False, True])
def test_verification_uses_the_executed_pauli_product_formula(wrapped: bool) -> None:
    from dataclasses import replace

    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import LieTrotter

    arch = _arch(compute=1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 2)
    # The two X terms cancel in the generator, but the product formula
    # executes them on opposite sides of a noncommuting Z rotation.
    generator = SparsePauliOp.from_list([("X", 1.0), ("Z", 0.5), ("X", -1.0)])
    evolution = PauliEvolutionGate(
        generator, time=0.61, synthesis=LieTrotter(insert_barriers=True)
    )
    if wrapped:
        body = QuantumCircuit(1)
        body.append(evolution, [0])
        mapped.append(body.to_gate(), [0])
    else:
        mapped.append(evolution, [0])
    mapped.cx(0, 2)

    plan = _plan_with(_cat(0, 0), _cat(0, 2))
    stale = replace(
        plan, blocks=(replace(plan.blocks[0], gate_indices=(0, 2)),), epr_pairs=1
    )

    assert verify_telegate_equivalence(mapped, arch, plan)
    assert not verify_telegate_equivalence(mapped, arch, stale)


@pytest.mark.parametrize("formula", ["lie", "suzuki"])
def test_verification_uses_the_current_product_formula_duration(formula: str) -> None:
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis import LieTrotter, SuzukiTrotter

    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=1, comm=0)
    generator = SparsePauliOp.from_list([("X", 1.0), ("Z", 0.5)])
    synthesis = LieTrotter() if formula == "lie" else SuzukiTrotter()
    evolution = PauliEvolutionGate(generator, time=0.1, synthesis=synthesis)
    old = evolution.definition
    evolution.time = 0.7
    mapped = QuantumCircuit(1)
    mapped.append(evolution, [0])
    compiled = _translate_to_basis(mapped, ("u", "cx"), seed=0)

    assert verify_distributed_program(mapped, {0: compiled}, (), arch, atol=1e-12)
    assert not verify_distributed_program(mapped, {0: old}, (), arch, atol=1e-12)


@pytest.mark.parametrize("name", ["myx", "measure", "reset", "delay"])
def test_a_unitary_gate_is_verified_whatever_it_is_called(name: str) -> None:
    """A gate named ``measure`` crashed with IndexError or was refused as a
    mid-circuit measurement; one named ``reset`` was refused as a reset."""
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1, intra_topology="line"
    )
    arch = MultiQPUArchitecture(cfg)
    for last in (True, False):
        qc = QuantumCircuit(4)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.append(_unitary_named(name), [3])
        if not last:
            qc.cx(2, 3)
        res = compile_distributed(qc, cfg, seed=1, strategy="balanced")

        assert verify_distributed_program(
            res.physical_circuit, res.local_routed, res.routed_remote_ops, arch
        )
        assert verify_telegate_equivalence(res.physical_circuit, arch, res.aggregation)


@pytest.mark.parametrize("as_gate", [False, True])
def test_a_reset_hidden_in_a_custom_instruction_is_refused(as_gate: bool) -> None:
    """A nested reset would make the simulator sample an outcome."""
    from qiskit.circuit import Gate

    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=1)
    body = QuantumCircuit(1)
    body.reset(0)
    if as_gate:
        prep = Gate("prep", 1, [])
        prep.definition = body
    else:
        prep = body.to_instruction()
        prep.name = "prep"
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 2)
    mapped.append(prep, [0])
    mapped.cx(2, 3)
    program = split_into_qpus(mapped, arch)

    with pytest.raises(ValueError, match=r"reset \(inside prep\)"):
        verify_telegate_equivalence(mapped, arch)
    with pytest.raises(ValueError, match=r"reset \(inside prep\)"):
        verify_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )


@pytest.mark.parametrize("control", ["for_loop", "box"])
def test_both_verifiers_report_control_flow_hidden_in_a_definition(
    control: str,
) -> None:
    from qiskit.circuit import Instruction

    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=1)
    body = QuantumCircuit(1)
    if control == "for_loop":
        with body.for_loop(range(2)):
            body.x(0)
    else:
        with body.box():
            body.x(0)
    wrapper = Instruction("wrapper", 1, 0, [])
    wrapper.definition = body
    mapped = QuantumCircuit(arch.n_phys)
    mapped.append(wrapper, [0])
    program = split_into_qpus(mapped, arch)
    message = rf"{control} \(inside wrapper\)"

    with pytest.raises(ValueError, match=message):
        verify_telegate_equivalence(mapped, arch)
    with pytest.raises(ValueError, match=message):
        verify_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )

    # The artifacts can also contain unexpected control flow even when the
    # reference passes the verifier's first check.
    with pytest.raises(ValueError, match=message):
        verify_distributed_program(
            QuantumCircuit(arch.n_phys), program.local_circuits, [], arch
        )


@pytest.mark.parametrize("operation", ["rotation", "matrix", "remote_rotation"])
def test_verifiers_allow_harmless_subnormal_underflow(operation: str) -> None:
    import math

    import numpy as np
    from qiskit.circuit.library import UnitaryGate

    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(compute=1)
    mapped = QuantumCircuit(arch.n_phys, 1)
    mapped.h(0)
    tiny = math.ulp(0.0)
    if operation == "rotation":
        mapped.rx(2 * tiny, 0)
    elif operation == "matrix":
        mapped.append(UnitaryGate([[1.0, -tiny], [tiny, 1.0]]), [0])
    else:
        mapped.rxx(2 * tiny, 0, arch.block)
    mapped.measure(0, 0)
    program = split_into_qpus(mapped, arch)

    with np.errstate(under="raise"):
        assert verify_telegate_equivalence(mapped, arch)
        assert np.geterr()["under"] == "raise"
        assert verify_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )
        assert np.geterr()["under"] == "raise"


@pytest.mark.parametrize("measured", [False, True])
@pytest.mark.parametrize("scale", [0.5, 2.0, 1.0 + 2e-8])
@pytest.mark.parametrize("native", [False, True])
def test_verifiers_require_normalized_outputs(
    monkeypatch: pytest.MonkeyPatch, measured: bool, scale: float, native: bool
) -> None:
    import numpy as np
    from qiskit.circuit import Gate
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Statevector

    from quport import protocol

    width = 2
    matrix = scale * np.eye(2**width)
    monkeypatch.setattr(protocol, "_MAX_DENSE_SIMULATION_QUBITS", 1)
    if native:
        gate = UnitaryGate(matrix, check_input=False)
    else:

        class OpaqueGate(Gate):
            def to_matrix(self):
                return matrix

        gate = OpaqueGate("opaque_scaled_identity", width, [])

    arch = _arch(n_qpus=1, compute=width, comm=0)
    reference = QuantumCircuit(width, int(measured))
    actual = reference.copy()
    actual.append(gate, range(width))
    if measured:
        reference.measure(0, 0)
        actual.measure(0, 0)

    normalized = Statevector([scale, 0]).is_valid()
    assert protocol.verify_telegate_equivalence(actual, arch) is normalized
    assert (
        protocol.verify_distributed_program(reference, {0: actual}, (), arch)
        is normalized
    )
    assert (
        protocol.verify_distributed_program(actual, {0: reference}, (), arch, atol=0.99)
        is normalized
    )


@pytest.mark.parametrize("measured", [False, True])
def test_distributed_verifier_checks_both_circuit_global_phases(measured: bool) -> None:
    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=1, comm=0)
    reference = QuantumCircuit(1, int(measured))
    reference.h(0)
    if measured:
        reference.measure(0, 0)

    phased = reference.copy()
    phased.global_phase = 0.25
    assert verify_distributed_program(reference, {0: phased}, (), arch)

    invalid = reference.copy()
    invalid.global_phase = float("nan")
    assert not verify_telegate_equivalence(invalid, arch)
    assert not verify_distributed_program(reference, {0: invalid}, (), arch)
    assert not verify_distributed_program(invalid, {0: reference}, (), arch)


@pytest.mark.parametrize("measured", [False, True])
@pytest.mark.parametrize(
    ("phase", "principal"),
    [
        (2**53 + 1, -1.1276428765770465),
        (2**62 + 1, -1.3620946653793218),
        (10**309, 2.78596592765787),
    ],
    ids=["above-precision", "at-2pow62", "above-range"],
)
def test_compiler_and_verifiers_preserve_exact_integer_scalar_phases(
    measured: bool, phase: int, principal: float
) -> None:
    from qiskit.circuit import AnnotatedOperation, ControlModifier
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.pipeline import transpile_baseline
    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=1, comm=0)
    # The principal phases come from a 410-digit Chudnovsky turn.
    reference = QuantumCircuit(1, int(measured))
    actual = reference.copy()
    reference.h(0)
    reference.p(principal, 0)
    actual.h(0)
    actual.append(GlobalPhaseGate(-phase), [])
    actual.append(AnnotatedOperation(GlobalPhaseGate(phase), [ControlModifier(1)]), [0])
    for circuit in (reference, actual):
        circuit.h(0)
        if measured:
            circuit.measure(0, 0)

    assert verify_telegate_equivalence(actual, arch)
    assert verify_distributed_program(reference, {0: actual}, (), arch)
    changed = actual.copy()
    del changed.data[2]
    assert not verify_distributed_program(reference, {0: changed}, (), arch)

    if not measured:
        # Compile the controlled phase directly to check its observable angle.
        del actual.data[1]
        compiled = transpile_baseline(actual, arch.cfg, seed=0).mapped_circuit
        assert Operator(compiled).equiv(Operator(reference))


@pytest.mark.parametrize("phase", [float("inf"), -float("inf"), float("nan")])
def test_verifiers_return_false_for_invalid_explicit_global_phases(
    phase: float,
) -> None:
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=1, comm=0)
    reference = QuantumCircuit(1)
    invalid = reference.copy()
    invalid.append(GlobalPhaseGate(phase), [])

    assert not verify_telegate_equivalence(invalid, arch)
    assert not verify_distributed_program(reference, {0: invalid}, (), arch)
    assert not verify_distributed_program(invalid, {0: reference}, (), arch)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("scales", [(0.5, 2.0), (1e308, 1e-308)])
def test_verifiers_reject_nonunitary_native_matrices_that_cancel(
    nested: bool, scales: tuple[float, float]
) -> None:
    import numpy as np
    from qiskit.circuit.library import UnitaryGate

    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=1, comm=0)
    identity = QuantumCircuit(1)
    operations = QuantumCircuit(1)
    for scale in scales:
        operations.append(UnitaryGate(scale * np.eye(2), check_input=False), [0])
    if nested:
        actual = identity.copy()
        actual.append(operations.to_gate(), [0])
    else:
        actual = operations

    with pytest.raises(ValueError, match="stored matrix is not unitary"):
        verify_telegate_equivalence(actual, arch)
    with pytest.raises(ValueError, match="stored matrix is not unitary"):
        verify_distributed_program(identity, {0: actual}, (), arch)


def test_compiler_and_verifiers_reject_an_overflowing_custom_matrix() -> None:
    import numpy as np
    from qiskit.circuit import Gate

    from quport.compiler import compile_distributed
    from quport.protocol import verify_distributed_program

    class ScaledIdentity(Gate):
        def to_matrix(self):
            return 1e308 * np.eye(2)

    arch = _arch(n_qpus=1, compute=1, comm=0)
    reference = QuantumCircuit(1)
    actual = QuantumCircuit(1)
    actual.append(ScaledIdentity("scaled_identity", 1, []), [0])

    with pytest.raises(ValueError, match="matrix is not unitary"):
        compile_distributed(actual, arch.cfg)
    with pytest.raises(ValueError, match="matrix is not unitary"):
        verify_telegate_equivalence(actual, arch)
    with pytest.raises(ValueError, match="matrix is not unitary"):
        verify_distributed_program(reference, {0: actual}, (), arch)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("valid", [False, True])
def test_verifiers_check_effective_custom_annotation_matrices(
    nested: bool, valid: bool
) -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, InverseModifier, PowerModifier, Reset
    from qiskit.circuit.library import XGate
    from qiskit.quantum_info import Operator

    from quport.protocol import verify_distributed_program

    class MatrixAnnotation(AnnotatedOperation):
        def __init__(self, scale: float) -> None:
            super().__init__(Reset() if valid else XGate(), InverseModifier())
            self.scale = scale

        def copy(self):
            return type(self)(self.scale)

        def to_matrix(self):
            return Operator(self.scale * np.diag([1, -1]))

    arch = _arch(n_qpus=1, compute=1, comm=0)
    reference = QuantumCircuit(1)
    actual = QuantumCircuit(1)
    for scale in (1.0,) if valid else (0.5, 2.0):
        operation = MatrixAnnotation(scale)
        actual.append(
            AnnotatedOperation(operation, PowerModifier(1)) if nested else operation,
            [0],
        )

    if valid:
        reference.z(0)
        assert verify_telegate_equivalence(actual, arch)
        assert verify_distributed_program(reference, {0: actual}, (), arch)
    else:
        with pytest.raises(ValueError, match="not unitary"):
            verify_telegate_equivalence(actual, arch)
        with pytest.raises(ValueError, match="not unitary"):
            verify_distributed_program(reference, {0: actual}, (), arch)


@pytest.mark.parametrize("valid", [False, True])
def test_verifiers_respect_bare_base_under_inherited_annotations(valid: bool) -> None:
    import numpy as np
    from qiskit.circuit import AnnotatedOperation, PowerModifier
    from qiskit.circuit.library import UnitaryGate

    from quport.protocol import verify_distributed_program

    class AuthoredMatrix(UnitaryGate):
        def __init__(self, stored: float, effective: float) -> None:
            super().__init__(stored * np.eye(2), check_input=False)
            self.effective = effective

        def __array__(self, dtype=None, copy=None):
            return np.array(self.effective * np.diag([1, -1]), dtype=dtype)

    class InheritedAnnotation(AnnotatedOperation):
        def copy(self):
            return type(self)(self.base_op.copy(), self.modifiers.copy())

    arch = _arch(n_qpus=1, compute=1, comm=0)
    reference = QuantumCircuit(1)
    actual = QuantumCircuit(1)
    if valid:
        reference.z(0)
        operation = InheritedAnnotation(AuthoredMatrix(0.5, 1.0), PowerModifier(1))
        actual.append(operation, [0])
        assert verify_telegate_equivalence(actual, arch)
        assert verify_distributed_program(reference, {0: actual}, (), arch)
    else:
        for scale in (0.5, 2.0):
            operation = InheritedAnnotation(
                AuthoredMatrix(1.0, scale), PowerModifier(1)
            )
            actual.append(operation, [0])
        with pytest.raises(ValueError, match="not unitary"):
            verify_telegate_equivalence(actual, arch)
        with pytest.raises(ValueError, match="not unitary"):
            verify_distributed_program(reference, {0: actual}, (), arch)


def _fan_out_bundle():
    """A routed bundle with three remote cx gates, and its inputs."""
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        intra_topology="line",
        optimization_level=1,
    )
    qc = QuantumCircuit(6)
    qc.h(0)
    for target in range(1, 6):
        qc.cx(0, target)
    res = compile_distributed(qc, cfg, seed=0, strategy="balanced")
    assert len(res.routed_remote_ops) >= 2
    return res, MultiQPUArchitecture(cfg)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": "swap"}, "names gate 'swap'"),
        ({"params": (2.5,)}, "gives parameters"),
        ({"clbits": (0,)}, "names classical bits"),
        ({"qpu0_marker": 5, "markers": ()}, "puts its marker at barrier 5"),
    ],
    ids=["name", "params", "clbits", "marker"],
)
def test_a_manifest_naming_another_gate_or_marker_is_refused(
    change: dict[str, object], message: str
) -> None:
    """A consumer runs what the manifest says, at the barrier it points to;
    the verifier used to take the gate from the circuit and the marker from its
    label, so none of these were ever compared."""
    import dataclasses

    from quport.protocol import verify_distributed_program

    res, arch = _fan_out_bundle()
    ops = list(res.routed_remote_ops)
    ops[0] = dataclasses.replace(ops[0], **change)

    assert verify_distributed_program(
        res.physical_circuit, res.local_routed, res.routed_remote_ops, arch
    )
    with pytest.raises(ValueError, match=message):
        verify_distributed_program(res.physical_circuit, res.local_routed, ops, arch)


def test_a_manifest_pointing_two_entries_at_each_others_markers_is_refused() -> None:
    import dataclasses

    from quport.protocol import verify_distributed_program

    res, arch = _fan_out_bundle()
    first, second, *rest = res.routed_remote_ops
    swapped = [
        dataclasses.replace(
            first,
            qpu0_marker=second.qpu0_marker,
            qpu1_marker=second.qpu1_marker,
            markers=second.markers,
        ),
        dataclasses.replace(
            second,
            qpu0_marker=first.qpu0_marker,
            qpu1_marker=first.qpu1_marker,
            markers=first.markers,
        ),
        *rest,
    ]

    with pytest.raises(ValueError, match="puts its marker at barrier"):
        verify_distributed_program(
            res.physical_circuit, res.local_routed, swapped, arch
        )


def test_distributed_verification_counts_only_the_qubits_acted_on() -> None:
    """The merged circuit spans the whole architecture, and every idle qubit
    used to count against the limit, so the default 90-qubit machine could
    verify nothing."""
    from quport.protocol import verify_distributed_program

    cfg = MultiQPUConfig()
    arch = MultiQPUArchitecture(cfg)
    assert arch.n_phys > MAX_VERIFIABLE_QUBITS
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    res = compile_distributed(qc, cfg, seed=0)

    assert verify_distributed_program(
        res.physical_circuit, res.local_routed, res.routed_remote_ops, arch
    )


def test_distributed_verification_detects_a_swap_of_distant_qubits() -> None:
    from quport.distributed import split_into_qpus
    from quport.protocol import verify_distributed_program

    arch = _arch(n_qpus=1, compute=17, comm=1)
    mapped = QuantumCircuit(arch.n_phys)
    mapped.id(range(arch.n_phys))
    program = split_into_qpus(mapped, arch)
    edited = program.local_circuits[0].copy()
    edited.swap(0, 17)

    # The old probe prepared these two qubits identically for every seed.
    assert not verify_distributed_program(mapped, {0: edited}, program.remote_ops, arch)


def test_verification_probe_can_detect_a_phase_flip_on_one_basis_state() -> None:
    import math

    from quport.protocol import _random_product_state

    probe = _random_product_state(MAX_VERIFIABLE_QUBITS, seed=0)
    probabilities_one = [
        math.sin(instruction.operation.params[0] / 2) ** 2
        for instruction in probe.data
        if instruction.operation.name == "ry"
    ]
    assert len(probabilities_one) == MAX_VERIFIABLE_QUBITS
    least_likely = math.prod(min(p, 1 - p) for p in probabilities_one)

    # Flipping only that basis state's sign changes fidelity by 4p(1-p).
    assert 4 * least_likely * (1 - least_likely) > 1e-9


@pytest.mark.parametrize("mapped", [None, "qc"])
def test_verifiers_refuse_a_mapped_argument_that_is_not_a_circuit(
    mapped: object,
) -> None:
    from quport.protocol import verify_distributed_program

    arch = _arch()

    with pytest.raises(ValueError, match="mapped must be a QuantumCircuit"):
        verify_telegate_equivalence(mapped, arch)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mapped must be a QuantumCircuit"):
        verify_distributed_program(mapped, {}, [], arch)  # type: ignore[arg-type]


def test_the_emitted_protocol_keeps_the_global_phase() -> None:
    """With its ancillas back in ``|0>`` the protocol leaves the data exactly in
    the mapped circuit's state, phase included."""
    import math

    import numpy as np
    from qiskit.quantum_info import Statevector

    arch = _arch(compute=2)
    mapped = QuantumCircuit(arch.n_phys, global_phase=math.pi / 3)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.cx(0, 4)

    program = build_telegate_circuit(mapped, arch, coherent=True)
    by_ancillas = Statevector(program.circuit).data.reshape(-1, 2**program.n_data)

    assert np.allclose(by_ancillas[0], Statevector(mapped).data)
