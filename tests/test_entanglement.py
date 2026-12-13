# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import inspect
import warnings

import pytest

pytest.importorskip("qiskit")

import numpy as np
from qiskit.circuit import Gate, Instruction, Operation, Parameter, QuantumCircuit
from qiskit.circuit.library import (
    CCXGate,
    CCZGate,
    CHGate,
    CPhaseGate,
    CRZGate,
    CSwapGate,
    CXGate,
    CZGate,
    DiagonalGate,
    ECRGate,
    LinearFunction,
    MCMTGate,
    PauliEvolutionGate,
    PauliGate,
    PermutationGate,
    RZXGate,
    RZZGate,
    SwapGate,
    UCGate,
    UCRXGate,
    UCRYGate,
    UCRZGate,
    UnitaryGate,
    XGate,
    ZGate,
    standard_gates,
)
from qiskit.quantum_info import Clifford, Operator, SparseObservable, SparsePauliOp
from qiskit.synthesis import LieTrotter, MatrixExponential, SuzukiTrotter

from quport._qiskit_compat import _legacy_mcx_synthesis
from quport.entanglement import (
    DIAGONAL_1Q_GATES,
    acts_diagonally,
    breaks_cat_copy,
    diagonal_operands,
    diagonal_positions,
    is_directive,
)


def test_wide_pauli_word_uses_the_native_little_endian_label() -> None:
    gate = PauliGate("YX" + "IZ" * 16)
    assert diagonal_positions(gate) == frozenset(range(32))


def test_pauli_word_respects_a_replaced_definition() -> None:
    gate = PauliGate("ZZ")
    replacement = QuantumCircuit(2)
    replacement.x(0)
    gate.definition = replacement
    assert diagonal_positions(gate) == frozenset({1})


@pytest.mark.parametrize("form", ["pauli", "groups", "projector"])
@pytest.mark.parametrize("strategy", [MatrixExponential, LieTrotter, SuzukiTrotter])
def test_wide_pauli_evolution_proves_diagonality_without_synthesis(
    monkeypatch: pytest.MonkeyPatch,
    form: str,
    strategy: type[MatrixExponential | LieTrotter | SuzukiTrotter],
) -> None:
    def unexpected_synthesis(
        _strategy: object, _evolution: PauliEvolutionGate
    ) -> QuantumCircuit:
        raise AssertionError("diagonality forced synthesis")

    monkeypatch.setattr(strategy, "synthesize", unexpected_synthesis)
    if form == "projector":
        generator = SparseObservable.from_sparse_list(
            [("0+r", [0, 2, 5], 0.75), ("Y", [31], 0.0)], num_qubits=34
        )
    else:
        generator = SparsePauliOp.from_sparse_list(
            [("X", [2], 0.75), ("YZ", [5, 0], 0.125), ("Y", [31], 0.0)],
            num_qubits=34,
        )
        if form == "groups":
            generator = [generator[index] for index in range(3)]
    gate = PauliEvolutionGate(
        generator, time=Parameter("duration"), synthesis=strategy()
    )

    assert diagonal_positions(gate) == frozenset(range(34)) - {2, 5}


@pytest.mark.parametrize("strategy", [MatrixExponential, LieTrotter, SuzukiTrotter])
def test_pauli_evolution_respects_a_replaced_definition(
    strategy: type[MatrixExponential | LieTrotter | SuzukiTrotter],
) -> None:
    gate = PauliEvolutionGate(SparsePauliOp("IZZ"), synthesis=strategy())
    definition = QuantumCircuit(3)
    definition.x(1)
    gate.definition = definition

    assert diagonal_positions(gate) == {0, 2}


def test_custom_pauli_evolution_synthesis_has_no_generator_proof() -> None:
    class FlipSynthesis(MatrixExponential):
        def synthesize(self, evolution: PauliEvolutionGate) -> QuantumCircuit:
            definition = QuantumCircuit(evolution.num_qubits)
            definition.x(0)
            return definition

    gate = PauliEvolutionGate(SparsePauliOp("Z"), synthesis=FlipSynthesis())

    assert diagonal_positions(gate) == frozenset()


@pytest.mark.parametrize("strategy", [LieTrotter, SuzukiTrotter])
def test_custom_atomic_evolution_has_no_generator_proof(
    strategy: type[LieTrotter | SuzukiTrotter],
) -> None:
    def flip(circuit: QuantumCircuit, _term: object, time: float) -> None:
        circuit.x(0)

    gate = PauliEvolutionGate(
        SparsePauliOp("Z"),
        synthesis=strategy(
            atomic_evolution=flip, atomic_evolution_sparse_observable=True
        ),
    )

    assert diagonal_positions(gate) == frozenset()
    assert diagonal_positions(gate.definition.to_gate()) == frozenset()


def _z_operator(position: int, num_qubits: int) -> np.ndarray:
    """Build ``Z`` on one qubit in Qiskit's little-endian operator convention."""
    single = [
        (
            np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
            if index == position
            else np.eye(2, dtype=complex)
        )
        for index in range(num_qubits)
    ]
    out = np.array([[1.0]], dtype=complex)
    for index in reversed(range(num_qubits)):
        out = np.kron(out, single[index])
    return out


def _commuting_positions(gate: Operation) -> set[int]:
    """Positions on which the gate's unitary genuinely commutes with ``Z``."""
    unitary = Operator(gate).data
    out: set[int] = set()
    for position in range(gate.num_qubits):
        z = _z_operator(position, gate.num_qubits)
        if np.allclose(unitary @ z, z @ unitary, atol=1e-10):
            out.add(position)
    return out


@pytest.mark.parametrize("strategy", [LieTrotter, SuzukiTrotter])
def test_product_formula_preserves_the_proven_operands(
    strategy: type[LieTrotter | SuzukiTrotter],
) -> None:
    generator = SparseObservable.from_sparse_list(
        [("0X", [0, 1], 0.625), ("1Y", [0, 1], 0.375)], num_qubits=3
    )
    gate = PauliEvolutionGate(
        generator, time=0.3, synthesis=strategy(reps=3, preserve_order=False)
    )

    assert (
        diagonal_positions(gate)
        == _commuting_positions(gate.definition.to_gate())
        == {
            0,
            2,
        }
    )


def test_explicit_unitary_classifies_only_its_diagonal_operands() -> None:
    controlled_x = UnitaryGate(Operator(CXGate()).data)

    assert diagonal_positions(controlled_x) == {0}


def test_native_clifford_distinguishes_fixed_flipped_and_moved_labels() -> None:
    circuit = QuantumCircuit(5)
    circuit.s(0)
    circuit.x(1)  # Z_1 maps to -Z_1, so this label is flipped.
    circuit.swap(2, 3)
    circuit.h(4)
    clifford = Clifford(circuit)

    assert diagonal_positions(clifford) == _commuting_positions(clifford) == {0}


@pytest.mark.parametrize("gate_type", [LinearFunction, PermutationGate, Clifford])
def test_wide_basis_maps_preserve_labels_without_synthesis(
    gate_type: type[LinearFunction | PermutationGate | Clifford],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_synthesis(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("label analysis synthesized a wide operation")

    width = 11
    if gate_type is Clifford:
        circuit = QuantumCircuit(width)
        circuit.cx(0, 1)
        circuit.x(2)
        gate = Clifford(circuit)
        moving = {1, 2}
        monkeypatch.setattr(Clifford, "to_matrix", unexpected_synthesis)
        monkeypatch.setattr(Clifford, "to_circuit", unexpected_synthesis)
    else:
        if gate_type is LinearFunction:
            matrix = np.eye(width, dtype=bool)
            matrix[1, 0] = True
            gate = LinearFunction(matrix)
            moving = {1}
        else:
            gate = PermutationGate([1, 0, *range(2, width)])
            moving = {0, 1}
        monkeypatch.setattr(gate_type, "_define", unexpected_synthesis)
        monkeypatch.setattr(gate_type, "to_matrix", unexpected_synthesis)

    assert diagonal_positions(gate) == set(range(width)) - moving


@pytest.mark.parametrize("gate_type", [LinearFunction, PermutationGate])
def test_native_basis_map_respects_a_replaced_definition(
    gate_type: type[LinearFunction | PermutationGate],
) -> None:
    gate = (
        LinearFunction(np.eye(3, dtype=bool))
        if gate_type is LinearFunction
        else PermutationGate([0, 1, 2])
    )
    definition = QuantumCircuit(3)
    definition.x(1)
    gate.definition = definition

    assert diagonal_positions(gate) == {0, 2}
    wrapper = QuantumCircuit(3)
    wrapper.append(gate, range(3))
    assert diagonal_positions(wrapper.to_gate()) == {0, 2}


def test_composite_matrix_and_evolution_definition_must_both_preserve_a_label() -> None:
    class GateWithMatrix(Gate):
        def to_matrix(self) -> np.ndarray:
            return np.kron(np.eye(2), Operator(XGate()).data)

    gate = GateWithMatrix("gate_with_matrix", 2, [])
    definition = QuantumCircuit(2)
    definition.append(PauliEvolutionGate(SparsePauliOp("Z")), [0])
    gate.definition = definition

    assert diagonal_positions(gate) == {1}


@pytest.mark.parametrize("up_to_diagonal", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_uniformly_controlled_unitary_preserves_its_controls(
    up_to_diagonal: bool, cached: bool
) -> None:
    gate = UCGate([np.eye(2), XGate().to_matrix()], up_to_diagonal=up_to_diagonal)
    if cached:
        _ = gate.definition

    claimed = diagonal_positions(gate)

    assert claimed == _commuting_positions(gate) == {1}


def test_uniformly_controlled_unitary_respects_overridden_control_operation() -> None:
    gate = UCGate([np.eye(2), XGate().to_matrix()])
    definition = QuantumCircuit(2)
    definition.x(1)
    gate.definition = definition

    assert diagonal_positions(gate) == frozenset()


@pytest.mark.parametrize("ctrl_state", [0, 3])
def test_wide_multi_target_controlled_gate_preserves_each_diagonal_target(
    monkeypatch: pytest.MonkeyPatch, ctrl_state: int
) -> None:
    def unexpected_definition(_gate: MCMTGate) -> None:
        raise AssertionError("diagonality forced wide synthesis")

    monkeypatch.setattr(MCMTGate, "_define", unexpected_definition)
    gate = MCMTGate(ZGate(), 2, 11, ctrl_state=ctrl_state)

    assert diagonal_positions(gate) == set(range(13))


@pytest.mark.parametrize("cached", [False, True])
def test_wide_diagonal_gate_preserves_all_operands(cached: bool) -> None:
    gate = DiagonalGate([1, -1, 1j, -1j] * 32)
    if cached:
        # Materializing the child definitions exposes the CNOTs used to
        # synthesize the uniformly controlled rotations.
        for instruction in gate.definition.data:
            _ = instruction.operation.definition

    assert diagonal_positions(gate) == set(range(7))


@pytest.mark.parametrize("family", [UCRXGate, UCRYGate, UCRZGate])
def test_uniform_pauli_rotation_preserves_control_wires(
    family: type[UCRXGate | UCRYGate | UCRZGate],
) -> None:
    gate = family([0.3, -0.7, 1.1, 0.2])
    expected = _commuting_positions(gate)
    assert expected == ({0, 1, 2} if family is UCRZGate else {1, 2})
    assert diagonal_positions(gate) == expected


@pytest.mark.parametrize("family", [DiagonalGate, UCRZGate])
def test_native_diagonal_gate_respects_an_unmatched_basis_flip(
    family: type[DiagonalGate | UCRZGate],
) -> None:
    gate = family([1.0] * (4 if family is DiagonalGate else 2))
    replacement = QuantumCircuit(2)
    replacement.cx(1, 0)
    gate.definition = replacement

    assert diagonal_positions(gate) == _commuting_positions(gate) == {1}


def _instantiable_standard_gates() -> list[Gate]:
    """Every standard-library gate that can be built with placeholder angles."""
    gates: list[Gate] = []
    seen: set[str] = set()
    for _name, obj in sorted(vars(standard_gates).items()):
        if not inspect.isclass(obj) or not issubclass(obj, Gate) or obj is Gate:
            continue
        parameters = list(inspect.signature(obj.__init__).parameters.items())[1:]
        kwargs: dict[str, object] = {}
        constructible = True
        for name, parameter in parameters:
            if parameter.default is not inspect.Parameter.empty or parameter.kind in (
                parameter.VAR_POSITIONAL,
                parameter.VAR_KEYWORD,
            ):
                continue
            if name in ("theta", "phi", "lam", "gamma", "beta"):
                kwargs[name] = 0.7
            elif name == "num_ctrl_qubits":
                kwargs[name] = 2
            else:
                constructible = False
        if not constructible:
            continue
        try:
            with warnings.catch_warnings():
                # Some multi-controlled X synthesis classes are deprecated but
                # still worth checking while they exist.
                warnings.simplefilter("ignore", DeprecationWarning)
                gate = obj(**kwargs)
            if gate.num_qubits > 4:
                continue
            Operator(gate)
        except Exception:  # pragma: no cover - defensive against library churn
            continue
        if gate.name in seen:
            continue
        seen.add(gate.name)
        gates.append(gate)
    return gates


def test_reported_diagonal_positions_are_never_unsound() -> None:
    """Every claimed diagonal operand must really commute with ``Z``.

    This is the safety property the whole entanglement stack rests on: claiming
    a cat copy survives an operation that in fact flips its root's
    computational-basis label would silently produce wrong circuits. Under-
    reporting is allowed (it only costs extra EPR pairs); over-reporting is not.
    """
    gates = _instantiable_standard_gates()
    assert len(gates) > 30, "expected the standard gate library to be discoverable"

    for gate in gates:
        claimed = set(diagonal_positions(gate))
        actual = _commuting_positions(gate)
        assert claimed <= actual, (
            f"{gate.name}: claimed diagonal positions {sorted(claimed)} "
            f"exceed the commuting set {sorted(actual)}"
        )


@pytest.mark.parametrize(
    ("gate", "expected"),
    [
        (CXGate(), {0}),
        (CZGate(), {0, 1}),
        (CPhaseGate(0.3), {0, 1}),
        (CRZGate(0.3), {0, 1}),
        (CHGate(), {0}),
        (CCXGate(), {0, 1}),
        (CCZGate(), {0, 1, 2}),
        (CSwapGate(), {0}),
        (RZZGate(0.3), {0, 1}),
        (RZXGate(0.3), {0}),
        (SwapGate(), set()),
        (ECRGate(), set()),
        (XGate(), set()),
    ],
)
def test_diagonal_positions_match_the_exact_commuting_set(
    gate: Gate, expected: set[int]
) -> None:
    assert set(diagonal_positions(gate)) == expected
    assert _commuting_positions(gate) == expected


def test_every_listed_single_qubit_gate_really_is_diagonal() -> None:
    """The 1Q allow-list is checked against real unitaries, not just trusted."""
    from qiskit.circuit.library import (
        IGate,
        PhaseGate,
        RZGate,
        SdgGate,
        SGate,
        TdgGate,
        TGate,
        U1Gate,
        ZGate,
    )

    concrete: dict[str, Gate] = {
        "id": IGate(),
        "z": ZGate(),
        "s": SGate(),
        "sdg": SdgGate(),
        "t": TGate(),
        "tdg": TdgGate(),
        "rz": RZGate(0.7),
        "p": PhaseGate(0.7),
        "u1": U1Gate(0.7),
    }
    # Names in the table with no directly constructible standard gate ("i",
    # "delay") are covered by the table itself; the rest are verified here.
    assert set(concrete) <= DIAGONAL_1Q_GATES

    for name, gate in concrete.items():
        assert _commuting_positions(gate) == {0}, name
        assert set(diagonal_positions(gate)) == {0}, name


def test_acts_diagonally_and_helpers() -> None:
    assert acts_diagonally(CXGate(), 0)
    assert not acts_diagonally(CXGate(), 1)
    assert diagonal_operands(CXGate(), (7, 9)) == (7,)
    assert diagonal_operands(CZGate(), (7, 9)) == (7, 9)
    assert breaks_cat_copy(CXGate(), [1])
    assert not breaks_cat_copy(CXGate(), [0])
    assert not breaks_cat_copy(CZGate(), [0, 1])


def test_acts_diagonally_rejects_non_integer_positions() -> None:
    with pytest.raises(ValueError, match="position must be an integer"):
        acts_diagonally(CXGate(), True)
    with pytest.raises(ValueError, match="position must be an integer"):
        acts_diagonally(CXGate(), "0")  # type: ignore[arg-type]


@pytest.mark.parametrize("width", [1, 7])
def test_diagonal_positions_refuses_a_cyclic_gate_definition(width: int) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate

    gate = Gate("cyclic", width, [])
    definition = QuantumCircuit(width)
    definition.append(gate, range(width), copy=False)
    gate.definition = definition

    with pytest.raises(ValueError, match=r"cyclic gate definition \(cyclic\)"):
        diagonal_positions(gate)


def test_barriers_are_transparent_to_cat_copies() -> None:
    from qiskit.circuit import Barrier

    barrier = Barrier(3)
    assert is_directive(barrier)
    assert set(diagonal_positions(barrier)) == {0, 1, 2}
    assert not breaks_cat_copy(barrier, [0, 1, 2])


def test_unknown_operations_are_treated_conservatively() -> None:
    class _Opaque:
        name = "mystery_gate"
        num_qubits = 2

    assert diagonal_positions(_Opaque()) == frozenset()
    assert breaks_cat_copy(_Opaque(), [0])


def test_measure_and_reset_close_cat_copies() -> None:
    from qiskit.circuit import Measure, Reset

    assert diagonal_positions(Measure()) == frozenset()
    assert diagonal_positions(Reset()) == frozenset()


@pytest.mark.parametrize("name", ["t", "rz", "z", "rzz", "rccx"])
def test_diagonal_operands_of_a_namesake_come_from_its_actual_gate(name: str) -> None:
    """The custom X disturbs its first operand and leaves every other one idle."""
    from qiskit import QuantumCircuit

    from quport.entanglement import diagonal_positions, is_standard_namesake

    width = {"rzz": 2, "rccx": 3}.get(name, 1)
    body = QuantumCircuit(width, name=name)
    body.x(0)
    impostor = body.to_gate()

    assert is_standard_namesake(impostor)
    assert diagonal_positions(impostor) == frozenset(range(1, width))


def test_a_namesake_does_not_keep_a_cat_copy_alive_end_to_end() -> None:
    """With ``t`` in the basis, Qiskit kept the custom gate and the plan held a
    copy across it -- an X on the root -- so compile's own plan failed to verify."""
    from qiskit import QuantumCircuit

    from quport.architecture import MultiQPUArchitecture
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig
    from quport.protocol import verify_telegate_equivalence

    body = QuantumCircuit(1, name="t")
    body.x(0)
    flip = body.to_gate()
    qc = QuantumCircuit(4)
    qc.h(0)
    for target in (1, 2, 3):
        qc.cx(0, target)
    qc.append(flip, [0])
    for target in (1, 2, 3):
        qc.cx(0, target)
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        basis_gates=("rz", "sx", "x", "cx", "t"),
    )

    res = compile_distributed(qc, cfg, seed=0, strategy="balanced")

    assert res.aggregation.epr_pairs == 2
    assert verify_telegate_equivalence(
        res.physical_circuit, MultiQPUArchitecture(cfg), res.aggregation
    )


@pytest.mark.parametrize("mutable", [False, True])
@pytest.mark.parametrize("annotation_kind", ["inverse", "open-control", "nested"])
def test_annotated_standard_subclasses_use_their_own_matrix(
    mutable: bool, annotation_kind: str
) -> None:
    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import SGate

    from quport.aggregation import aggregate_remote_operations
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_telegate_equivalence

    class ArrayOverride(SGate):
        def __array__(self, dtype=None, copy=None):
            return np.array([[0, 1], [1, 0]], dtype=dtype)

    base = ArrayOverride(_force_mutable=mutable)
    if annotation_kind == "inverse":
        operation = AnnotatedOperation(base, InverseModifier())
        expected = QuantumCircuit(1)
        expected.x(0)
    else:
        operation = AnnotatedOperation(base, ControlModifier(1, 0))
        if annotation_kind == "nested":
            operation = AnnotatedOperation(operation, InverseModifier())
        expected = QuantumCircuit(2)
        expected.x(0)
        expected.cx(0, 1)
        expected.x(0)

    width = expected.num_qubits
    circuit = QuantumCircuit(width)
    circuit.append(operation, range(width))
    translated = _translate_to_basis(circuit, ("u", "cx"), 0)
    np.testing.assert_allclose(Operator(circuit).data, Operator(expected).data)
    np.testing.assert_allclose(
        Operator(translated).data, Operator(expected).data, atol=1e-13, rtol=0
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=3, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys)
    root = width - 1
    mapped.cx(root, 4)
    mapped.append(operation, range(width))
    mapped.cx(root, 5)
    assert diagonal_positions(operation) == set(range(root))
    plan = aggregate_remote_operations(mapped, arch)
    assert plan.epr_pairs == 2
    assert verify_telegate_equivalence(mapped, arch, plan)

    # An instruction stored directly in a circuit uses its inherited native
    # marker. Its standalone behavior must still match the stock phase gate.
    standalone = QuantumCircuit(1)
    standalone.append(base, [0])
    compiled_standalone = _translate_to_basis(standalone, ("u", "cx"), 0)
    assert diagonal_positions(standalone.data[0].operation) == {0}
    np.testing.assert_allclose(
        Operator(compiled_standalone).data, Operator(SGate()).data
    )


@pytest.mark.parametrize("flips_instruction", [False, True])
@pytest.mark.parametrize("representation", ["instruction", "definition", "annotation"])
def test_custom_gate_matrix_lookup_matches_circuit_and_cat_plan(
    flips_instruction: bool, representation: str
) -> None:
    from qiskit.circuit import AnnotatedOperation, InverseModifier

    from quport.aggregation import aggregate_remote_operations
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.pipeline import _translate_to_basis
    from quport.protocol import verify_telegate_equivalence

    instruction_gate, array_gate = (
        (XGate(), ZGate()) if flips_instruction else (ZGate(), XGate())
    )

    class MatrixGate(Gate):
        def __init__(self) -> None:
            super().__init__("matrix_priority", 1, [])
            definition = QuantumCircuit(1)
            definition.append(array_gate, [0])
            self.definition = definition

        def to_matrix(self):
            return instruction_gate.to_matrix()

        def __array__(self, dtype=None, copy=None):
            return np.asarray(array_gate, dtype=dtype)

    gate = MatrixGate()
    operation: Operation = gate
    if representation == "definition":
        body = QuantumCircuit(1)
        body.append(gate, [0])
        operation = body.to_gate()
    elif representation == "annotation":
        operation = AnnotatedOperation(gate, InverseModifier())

    expected = array_gate if representation == "annotation" else instruction_gate
    flips = isinstance(expected, XGate)
    circuit = QuantumCircuit(1)
    circuit.append(operation, [0])
    translated = _translate_to_basis(circuit, ("u", "cx"), 0)
    np.testing.assert_allclose(Operator(circuit).data, expected.to_matrix())
    np.testing.assert_allclose(
        Operator(translated).data, expected.to_matrix(), atol=1e-13, rtol=0
    )
    assert diagonal_positions(operation) == (set() if flips else {0})

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, 3)
    mapped.append(operation, [0])
    mapped.cx(0, 4)
    plan = aggregate_remote_operations(mapped, arch)
    assert plan.epr_pairs == (2 if flips else 1)
    assert verify_telegate_equivalence(mapped, arch, plan)


def test_wide_custom_gate_with_matrix_cannot_be_certified_by_its_definition() -> None:
    class MatrixGate(Gate):
        def to_matrix(self):
            return np.kron(np.eye(64), XGate().to_matrix())

    gate = MatrixGate("wide_matrix_override", 7, [])
    gate.definition = QuantumCircuit(7)
    assert diagonal_positions(gate) == frozenset()


@pytest.mark.parametrize("with_definition", [False, True])
def test_custom_instruction_with_matrix_uses_it_for_basis_translation(
    with_definition: bool,
) -> None:
    from quport.pipeline import _translate_to_basis

    class MatrixInstruction(Instruction):
        def to_matrix(self):
            return ZGate().to_matrix()

    operation = MatrixInstruction("matrix_instruction", 1, 0, [])
    if with_definition:
        body = QuantumCircuit(1)
        body.x(0)
        operation.definition = body
    circuit = QuantumCircuit(1)
    circuit.append(operation, [0])
    translated = _translate_to_basis(circuit, ("u", "cx"), 0)
    assert diagonal_positions(operation) == {0}
    np.testing.assert_allclose(
        Operator(translated).data, Operator(circuit).data, atol=1e-13, rtol=0
    )


@pytest.mark.parametrize("controlled", [False, True])
def test_custom_zero_qubit_matrix_translates_as_its_scalar_phase(
    controlled: bool,
) -> None:
    from qiskit.circuit import AnnotatedOperation, ControlModifier

    from quport.pipeline import _translate_to_basis

    class MatrixPhase(Gate):
        def to_matrix(self):
            return np.array([[np.exp(0.5j)]])

        def __array__(self, dtype=None, copy=None):
            return np.array([[np.exp(0.75j)]], dtype=dtype)

    phase = MatrixPhase("matrix_scalar", 0, [])
    phase.definition = QuantumCircuit(global_phase=0.125)
    circuit = QuantumCircuit(int(controlled))
    if controlled:
        circuit.append(AnnotatedOperation(phase, ControlModifier(1, 0)), [0])
    else:
        circuit.append(phase, [])
    translated = _translate_to_basis(circuit, ("u", "cx"), 0)
    np.testing.assert_allclose(
        Operator(translated).data, Operator(circuit).data, atol=1e-13, rtol=0
    )


@pytest.mark.parametrize("state", [None, 0, 1, 2, 3])
def test_compound_scalar_annotation_keeps_a_subnormal_phase(state: int | None) -> None:
    from math import ulp

    from qiskit.circuit import AnnotatedOperation, ControlModifier, InverseModifier
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.pipeline import _translate_to_basis

    # Two subnormal units give an exactly representable half-angle for CP.
    angle = 2 * ulp(0.0)
    operation = AnnotatedOperation(GlobalPhaseGate(-angle), InverseModifier())
    if state is not None:
        operation = AnnotatedOperation(operation, ControlModifier(2, state))
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)
    translated = _translate_to_basis(circuit, ("u", "cx"), 0)
    expected = np.eye(1 << operation.num_qubits, dtype=complex)
    active = 0 if state is None else state
    expected[active, active] = complex(1, angle)
    np.testing.assert_array_equal(Operator(translated).data, expected)


@pytest.mark.parametrize("basis", [("u", "cx"), ("rz", "sx", "x", "cx")])
@pytest.mark.parametrize("nested_controls", [False, True])
def test_custom_scalar_power_precedes_control_synthesis_and_verification(
    basis: tuple[str, ...], nested_controls: bool
) -> None:
    from cmath import exp
    from fractions import Fraction

    from qiskit.circuit import (
        AnnotatedOperation,
        ControlModifier,
        InverseModifier,
        PowerModifier,
    )

    from quport.pipeline import _translate_to_basis
    from quport.protocol import _lower_for_statevector

    angle = 5e-309

    class MatrixPhase(Gate):
        def to_matrix(self):
            return np.array([[1j]])

        def __array__(self, dtype=None, copy=None):
            return np.array([[complex(1, angle)]], dtype=dtype)

    phase = MatrixPhase("scalar_power", 0, [])
    factor = 1e308
    operation = AnnotatedOperation(phase, PowerModifier(factor))
    exponent = Fraction(factor)
    state = 0
    if nested_controls:
        inner = AnnotatedOperation(phase, [ControlModifier(1), PowerModifier(0.5)])
        operation = AnnotatedOperation(
            inner, [InverseModifier(), PowerModifier(factor), ControlModifier(1, 0)]
        )
        exponent /= -2
        state = 0b10
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)
    expected = np.eye(1 << operation.num_qubits, dtype=complex)
    expected[state, state] = exp(1j * float(Fraction(angle) * exponent))
    for actual in (
        _translate_to_basis(circuit, basis, 0),
        _lower_for_statevector(circuit),
    ):
        np.testing.assert_allclose(Operator(actual).data, expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize("source", ["scalar-matrix", "wrapper", "canceling-wrapper"])
@pytest.mark.parametrize("controlled", [False, True])
def test_scalar_wrappers_keep_the_exact_angle_before_powering(
    source: str, controlled: bool
) -> None:
    from cmath import exp
    from fractions import Fraction

    from qiskit.circuit import AnnotatedOperation, ControlModifier, PowerModifier
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.pipeline import _translate_to_basis
    from quport.protocol import _lower_for_statevector

    angle = 5e-309
    factor = 1e308
    if source == "scalar-matrix":
        base = UnitaryGate(np.array([[complex(1, angle)]]))
    else:
        body = QuantumCircuit()
        terms = (angle,) if source == "wrapper" else (1e308, angle, -1e308)
        for term in terms:
            body.append(GlobalPhaseGate(term), [])
        wrapper = QuantumCircuit(global_phase=0.125)
        wrapper.append(body.to_gate(), [])
        wrapper.append(GlobalPhaseGate(-0.125), [])
        base = wrapper.to_gate()
    operation = AnnotatedOperation(base, PowerModifier(factor))
    if controlled:
        operation = AnnotatedOperation(operation, ControlModifier(2, 1))
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)
    expected = np.eye(1 << operation.num_qubits, dtype=complex)
    state = int(controlled)
    expected[state, state] = exp(1j * float(Fraction(angle) * Fraction(factor)))
    for actual in (
        _translate_to_basis(circuit, ("u", "cx"), 0),
        _lower_for_statevector(circuit),
    ):
        np.testing.assert_allclose(Operator(actual).data, expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("stored_flip", [False, True])
@pytest.mark.parametrize("renamed", [False, True])
def test_unitary_subclass_uses_stored_matrix_as_instruction(
    annotated: bool, stored_flip: bool, renamed: bool
) -> None:
    from qiskit.circuit import AnnotatedOperation, InverseModifier

    from quport.pipeline import _translate_to_basis

    stored, override = (XGate(), ZGate()) if stored_flip else (ZGate(), XGate())

    class MatrixOverride(UnitaryGate):
        def to_matrix(self):
            return override.to_matrix()

        def __array__(self, dtype=None, copy=None):
            return np.asarray(override, dtype=dtype)

    unitary = MatrixOverride(stored.to_matrix())
    if renamed:
        unitary.name = "custom_unitary"
    operation: Operation = unitary
    if annotated:
        operation = AnnotatedOperation(operation, InverseModifier())
    expected = override if annotated or renamed else stored
    circuit = QuantumCircuit(1)
    circuit.append(operation, [0])
    translated = _translate_to_basis(circuit, ("u", "cx"), 0)
    np.testing.assert_allclose(Operator(circuit).data, expected.to_matrix())
    np.testing.assert_allclose(
        Operator(translated).data, expected.to_matrix(), atol=1e-13, rtol=0
    )
    assert diagonal_positions(operation) == (
        set() if isinstance(expected, XGate) else {0}
    )


def test_renamed_unitary_keeps_matrix_when_definition_is_replaced() -> None:
    from quport.pipeline import _translate_to_basis

    gate = UnitaryGate(XGate().to_matrix())
    gate.name = "rz"
    gate.definition = QuantumCircuit(1)
    gate.definition.z(0)
    circuit = QuantumCircuit(1)
    circuit.append(gate, [0])
    translated = _translate_to_basis(circuit, ("u", "cx"), 0)
    assert diagonal_positions(gate) == frozenset()
    np.testing.assert_allclose(
        Operator(translated).data, Operator(circuit).data, atol=1e-13, rtol=0
    )


@pytest.mark.parametrize(
    ("make", "name", "positions"),
    [
        ("XGate", "t", set()),
        ("SwapGate", "rzz", set()),
        ("HGate", "rz", set()),
        ("ZGate", "x", {0}),
        ("SGate", "h", {0}),
    ],
)
def test_a_standard_gate_copied_under_another_name_keeps_its_own_identity(
    make: str, name: str, positions: set[int]
) -> None:
    """Qiskit's ``X`` copied as ``t`` still carries the X mark; only the name
    changed, and the diagonality tables used to answer for the name."""
    from qiskit.circuit import library

    from quport.entanglement import diagonal_positions, is_standard_gate

    renamed = getattr(library, make)().copy(name=name)

    assert diagonal_positions(renamed) == positions
    assert not is_standard_gate(renamed)


@pytest.mark.parametrize(
    ("gate", "pairs"),
    [(XGate().copy(name="t"), 2), (ZGate().copy(name="x"), 1)],
)
def test_renamed_gates_preserve_cat_copies_according_to_their_native_type(
    gate: Gate, pairs: int
) -> None:
    from qiskit import QuantumCircuit

    from quport.aggregation import aggregate_remote_operations
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.protocol import verify_telegate_equivalence

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, 3)
    mapped.append(gate, [0])
    mapped.cx(0, 3)

    plan = aggregate_remote_operations(mapped, arch)

    assert plan.epr_pairs == pairs
    assert verify_telegate_equivalence(mapped, arch, plan)


def _mislabelled_controlled_gate() -> Gate:
    """A ``ControlledGate`` labelled controlled-Z whose definition flips operand 0."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ControlledGate
    from qiskit.circuit.library import ZGate

    definition = QuantumCircuit(2)
    definition.cx(1, 0)
    return ControlledGate(
        "cfoo", 2, [], num_ctrl_qubits=1, definition=definition, base_gate=ZGate()
    )


def test_a_controlled_gate_is_judged_by_its_definition_not_its_base_gate() -> None:
    """``base_gate`` is a label: the definition is what runs, and this one is a
    CX targeting operand 0, so only operand 1 commutes with Z."""
    gate = _mislabelled_controlled_gate()

    assert set(diagonal_positions(gate)) == _commuting_positions(gate) == {1}


def test_a_small_nonzero_basis_flip_is_not_diagonal() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ControlledGate
    from qiskit.circuit.library import RXGate

    angle = 1e-11
    definition = QuantumCircuit(2)
    definition.crx(angle, 0, 1)
    gate = ControlledGate(
        "tiny_crx",
        2,
        [angle],
        num_ctrl_qubits=1,
        definition=definition,
        base_gate=RXGate(angle),
    )

    assert diagonal_positions(gate) == frozenset({0})


def test_a_mislabelled_controlled_gate_closes_the_cat_copy_it_would_break() -> None:
    from qiskit import QuantumCircuit

    from quport.aggregation import aggregate_remote_operations
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.hypergraph import build_distributable_packets, ebit_cost
    from quport.protocol import verify_telegate_equivalence

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.h(1)
    mapped.cx(0, 3)
    mapped.append(_mislabelled_controlled_gate(), [0, 1])
    mapped.cx(0, 3)

    plan = aggregate_remote_operations(mapped, arch)
    part = [arch.qpu_of_phys(phys) for phys in range(arch.n_phys)]

    assert plan.epr_pairs == 2
    assert ebit_cost(build_distributable_packets(mapped), part, 2) == 2
    assert verify_telegate_equivalence(mapped, arch, plan)


@pytest.mark.parametrize("width", [4, 8])
def test_a_library_controlled_gate_with_a_replaced_definition_breaks_cat_copies(
    width: int,
) -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import MCXGate

    from quport.aggregation import aggregate_remote_operations
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.hypergraph import build_distributable_packets, ebit_cost
    from quport.protocol import verify_telegate_equivalence

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=width, comm_qubits_per_qpu=1)
    )
    remote = width + 1
    actual = QuantumCircuit(width)
    actual.x(0)
    with _legacy_mcx_synthesis():
        gate = MCXGate(width - 1)
    gate.definition = actual
    mapped = QuantumCircuit(arch.n_phys)
    mapped.h(0)
    mapped.cx(0, remote)
    mapped.append(gate, range(width))
    mapped.cx(0, remote)

    stored = mapped.data[2].operation
    assert Operator(stored) == Operator(actual)
    assert diagonal_positions(stored) == set(range(1, width))
    plan = aggregate_remote_operations(mapped, arch)
    assert [block.gate_indices for block in plan.blocks] == [(1,), (3,)]
    part = [arch.qpu_of_phys(phys) for phys in range(arch.n_phys)]
    assert (
        ebit_cost(build_distributable_packets(mapped), part, 2) == plan.epr_pairs == 2
    )
    assert verify_telegate_equivalence(mapped, arch, plan)


def test_stock_library_control_diagonality_does_not_force_wide_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qiskit.circuit.library import MCXGate

    with _legacy_mcx_synthesis():
        cached = MCXGate(3)
        _ = cached.definition
    assert set(diagonal_positions(cached)) == _commuting_positions(cached) == {0, 1, 2}

    def unexpected_synthesis(_gate: MCXGate) -> None:
        pytest.fail("diagonality analysis synthesized the lazy wide MCX")

    monkeypatch.setattr(MCXGate, "_define", unexpected_synthesis)
    with _legacy_mcx_synthesis():
        wide = MCXGate(7)
    assert diagonal_positions(wide) == set(range(7))


def test_native_controlled_gate_respects_its_matrix_after_base_replacement() -> None:
    from quport.aggregation import aggregate_remote_operations
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.protocol import verify_telegate_equivalence

    gate = CXGate().to_mutable()
    gate.base_gate = ZGate()
    assert Operator(gate) == Operator(CXGate())
    assert diagonal_positions(gate) == {0}

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    mapped = QuantumCircuit(arch.n_phys)
    mapped.cx(0, arch.block)
    mapped.append(gate, [1, 0])
    mapped.cx(0, arch.block)

    plan = aggregate_remote_operations(mapped, arch)
    assert [block.gate_indices for block in plan.blocks] == [(0,), (2,)]
    assert verify_telegate_equivalence(mapped, arch, plan)


def test_controlled_gates_built_by_qiskit_keep_their_exact_diagonal_operands() -> None:
    """Gates from ``Gate.control`` are judged by their unitary, which agrees with
    their structure; a wider one or one with an unbound angle falls back to its
    definition, which can only under-report."""
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import HGate, RZGate, ZGate

    with _legacy_mcx_synthesis():
        gates = (
            HGate().control(2, annotated=False),
            HGate().control(2, ctrl_state=0, annotated=False),
            RZGate(0.3).control(2, annotated=False),
            ZGate().control(3, annotated=False),
        )
        wide = HGate().control(6, annotated=False)
    for gate in gates:
        assert set(diagonal_positions(gate)) == _commuting_positions(gate)

    assert set(diagonal_positions(wide)) == set(range(6))

    unbound = RZGate(Parameter("theta")).control(2, annotated=False)
    assert {0, 1} <= set(diagonal_positions(unbound)) <= {0, 1, 2}


def test_a_controlled_gate_that_cannot_be_built_is_judged_non_diagonal() -> None:
    """Building its unitary raised NotImplementedError, which escaped and took
    aggregation down with it."""
    from qiskit.circuit import ControlledGate
    from qiskit.circuit.library import ZGate

    class NativeCZ(ControlledGate):
        def __init__(self) -> None:
            super().__init__("native_cz", 2, [], num_ctrl_qubits=1, base_gate=ZGate())

        def _define(self) -> None:
            raise NotImplementedError("native gate, no decomposition")

    assert diagonal_positions(NativeCZ()) == frozenset()
