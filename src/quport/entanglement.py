# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Computational-basis (Z) diagonality analysis for distributed quantum gates.

Why this exists
---------------
Remote (inter-QPU) two-qubit gates in a distributed quantum computer are not
executed by moving quantum state across the network. The standard construction
is *cat-entanglement* (also called telegate, or "cat-entangler/cat-disentangler"):

1. Distribute one EPR pair between QPU ``A`` (holding the root qubit ``c``) and
   QPU ``B``.
2. ``A`` applies ``CX(c -> a)`` on its half of the pair, measures ``a`` in the
   Z basis, and sends the outcome to ``B``, which applies a conditional ``X``.
   ``B``'s half ``b`` now carries a *cat copy* of ``c``: the joint state is

   .. math:: \\sum_z \\alpha_z |z\\rangle_c |z\\rangle_b \\otimes |\\psi_z\\rangle.

3. Every gate that uses ``c`` only through its computational-basis label can now
   be run **locally on B** against ``b``.
4. ``B`` measures ``b`` in the X basis and sends the outcome back, and ``A``
   applies a conditional ``Z`` to ``c`` (cat-disentangler).

The correctness condition for step 3 is exactly:

    every operation applied to ``c`` while the cat copy is live must commute
    with :math:`Z_c`.

If that holds, the operation maps :math:`|z\\rangle_c \\otimes |\\psi\\rangle` to
:math:`|z\\rangle_c \\otimes U_z|\\psi\\rangle`, so the ``c``/``b`` label
correspondence survives and the disentangler restores ``c`` exactly. If it does
not hold (an ``X``, ``H``, ``SX``, or a gate that uses ``c`` as a CX *target*),
the cat copy must be released first.

This module answers one question, rigorously and conservatively: **which operand
positions of an operation act diagonally in the computational basis?** Every
other entanglement-aware component in QuPort (packet construction, communication
aggregation, e-bit costing, entanglement scheduling) is built on top of it, so
a single shared and conservative answer keeps them consistent by construction.

Conservatism
------------
An operation whose diagonality QuPort cannot establish is reported as acting
non-diagonally on every operand. That can only *over*-count entanglement
requirements; it can never claim a cat copy survives an operation that would
destroy it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import cache
from math import isfinite
from typing import Any

import numpy as np
from qiskit.circuit import (
    AnnotatedOperation,
    ControlledGate,
    ControlModifier,
    Delay,
    Gate,
    Instruction,
    InverseModifier,
    Operation,
    ParameterExpression,
    PowerModifier,
    QuantumCircuit,
    Qubit,
)
from qiskit.circuit.library import (
    DiagonalGate,
    HamiltonianGate,
    LinearFunction,
    MCMTGate,
    PauliEvolutionGate,
    PauliGate,
    PermutationGate,
    UCGate,
    UCRXGate,
    UCRYGate,
    UCRZGate,
    UnitaryGate,
)
from qiskit.quantum_info import Clifford
from qiskit.synthesis import LieTrotter, MatrixExponential, SuzukiTrotter

from quport._phase import finite_phase_angle

__all__ = [
    "DIAGONAL_1Q_GATES",
    "DIAGONAL_QARG_POSITIONS",
    "acts_diagonally",
    "breaks_cat_copy",
    "diagonal_operands",
    "diagonal_positions",
    "is_directive",
    "is_standard_gate",
    "is_standard_namesake",
]

#: Single-qubit operations that commute with ``Z`` (diagonal in the
#: computational basis, up to an irrelevant global phase).
DIAGONAL_1Q_GATES: frozenset[str] = frozenset(
    {
        "id",
        "i",
        "delay",
        "z",
        "s",
        "sdg",
        "t",
        "tdg",
        "rz",
        "p",
        "u1",
    }
)

#: Operand positions that act diagonally, for operations whose structure cannot
#: be derived from :class:`~qiskit.circuit.ControlledGate` metadata.
#:
#: ``rzz(theta) = exp(-i theta/2 Z (x) Z)`` is diagonal on both operands;
#: ``rzx(theta) = exp(-i theta/2 Z (x) X)`` is diagonal on operand 0 only.
#: Explicitly listing the non-diagonal two-qubit gates keeps the intent visible
#: and documents that the omission is deliberate rather than an oversight.
DIAGONAL_QARG_POSITIONS: dict[str, tuple[int, ...]] = {
    "rzz": (0, 1),
    "rzx": (0,),
    "rxx": (),
    "ryy": (),
    "swap": (),
    "iswap": (),
    "dcx": (),
    "ecr": (),
    # Relative-phase Toffolis are not ControlledGate instances, but their
    # unitaries do commute with Z on every control operand.
    "rccx": (0, 1),
    "rcccx": (0, 1, 2),
    "measure": (),
    "reset": (),
    "initialize": (),
}

#: Widest gate whose matrix is synthesized to inspect diagonal operands.
_MAX_UNITARY_QUBITS = 6


def is_directive(operation: Any) -> bool:
    """Return True for compiler directives (barriers) that do not act on state.

    Directives consume no runtime resources and cannot disturb a live cat copy,
    which is why every QuPort estimator skips them with this same check.
    """
    return bool(getattr(operation, "_directive", False))


@cache
def _standard_gates_by_name() -> dict[str, Any]:
    """Qiskit's standard gates, as the ``StandardGate`` mark each name carries."""
    from qiskit.circuit.library import get_standard_gate_name_mapping

    return {
        name: gate._standard_gate
        for name, gate in get_standard_gate_name_mapping().items()
        if getattr(gate, "_standard_gate", None) is not None
    }


def is_standard_gate(operation: Any, name: str | None = None) -> bool:
    """True when ``operation`` is Qiskit's own standard gate of its name.

    Qiskit marks its standard gates, and the mark must agree with the name:
    an ``X`` copied under the name ``t`` is still an ``X``. With ``name``, the
    operation must also be that gate.
    """
    standard = getattr(operation, "_standard_gate", None)
    own = getattr(operation, "name", None)
    if standard is None or not isinstance(own, str):
        return False
    if name is not None and own != name:
        return False
    return bool(_standard_gates_by_name().get(own) == standard)


def _is_native_swap(operation: Any) -> bool:
    """Identify Qiskit SWAPs, including renames and matrix-preserving adapters."""
    mark = _standard_gates_by_name()["swap"]
    if getattr(operation, "_standard_gate", None) != mark:
        return False
    native = _standard_gates_by_mark()[mark]
    if not isinstance(operation, native.base_class) or operation.num_qubits != 2:
        return False
    matrix = operation.to_matrix
    uses_gate_matrix = getattr(matrix, "__func__", None) is Gate.to_matrix
    if uses_gate_matrix and not _standard_gate_array_overridden(operation):
        return True
    if operation.is_parameterized():
        return False

    # Bare gates and circuit instructions may use different matrix hooks.
    # Require both forms to agree with the native permutation.
    expected = np.asarray(native, dtype=complex)
    try:
        return bool(
            np.array_equal(np.asarray(operation, dtype=complex), expected)
            and np.array_equal(matrix(), expected)
        )
    except Exception:  # noqa: BLE001 - an unavailable matrix cannot prove a SWAP
        return False


@cache
def _standard_gates_by_mark() -> dict[Any, Gate]:
    from qiskit.circuit.library import get_standard_gate_name_mapping

    return {
        gate._standard_gate: gate
        for gate in get_standard_gate_name_mapping().values()
        if getattr(gate, "_standard_gate", None) is not None
    }


def _standard_gate_array_overridden(operation: Any) -> bool:
    """Detect a Python matrix override that an annotation can observe."""
    mark = getattr(operation, "_standard_gate", None)
    if mark is None:
        return False
    native = _standard_gates_by_mark().get(mark)
    # Operator reads the array protocol before to_matrix on a bare gate.
    return native is not None and (
        getattr(type(operation), "__array__", None)
        is not getattr(native.base_class, "__array__", None)
    )


@cache
def _standard_non_gates_by_name() -> dict[str, type]:
    """Qiskit's standard operations that carry no gate mark, by their class.

    ``measure``, ``reset`` and ``delay`` are standard but not gates, so they
    are recognised by class, as the simulator recognises them.
    """
    from qiskit.circuit.library import get_standard_gate_name_mapping

    return {
        name: operation.base_class
        for name, operation in get_standard_gate_name_mapping().items()
        if getattr(operation, "_standard_gate", None) is None
    }


def is_standard_namesake(operation: Any) -> bool:
    """True for an operation named like a Qiskit standard one without being it.

    Names are a lookup key, not an identity: a custom gate called ``t`` whose
    definition is an ``X`` is no ``T`` gate, and neither is Qiskit's ``X``
    copied under that name. Nor is a gate called ``measure`` a measurement,
    though passes that match by name treat it as one.
    """
    name = getattr(operation, "name", None)
    if not isinstance(name, str):
        return False
    kind = _standard_non_gates_by_name().get(name)
    if kind is not None:
        return not isinstance(operation, kind)
    return name in _standard_gates_by_name() and not is_standard_gate(operation)


def _num_qubits(operation: Any) -> int:
    """Return an operation's operand count, defaulting to zero when unknown."""
    num_qubits = getattr(operation, "num_qubits", 0)
    if type(num_qubits) is bool or not isinstance(num_qubits, int):
        return 0
    return max(0, num_qubits)


def diagonal_positions(operation: Operation | Any) -> frozenset[int]:
    """Return the operand positions on which ``operation`` commutes with ``Z``.

    A position ``i`` is included when the operation's unitary ``U`` satisfies
    ``[U, Z_i] = 0``, i.e. when ``U`` cannot change the computational-basis
    label of operand ``i``. Those are exactly the operands that may serve as, or
    coexist with, a live cat copy.

    The result is derived from five rules, in order:

    1. A Qiskit annotation's controls are diagonal. Inversion and powers
       preserve the base operation's diagonal positions. Each control shifts
       the preceding positions. For annotation subclasses, inspect the actual
       matrix when it is small enough to build.
    2. An explicit entry in :data:`DIAGONAL_QARG_POSITIONS`, for Qiskit's own
       gate of that name -- a custom gate that merely shares the name gets
       none of the tables' entries.
    3. :class:`~qiskit.circuit.ControlledGate` structure, for Qiskit's own
       controlled gates with intrinsic matrices or still-lazy definitions.
       A controlled gate is block diagonal in its control basis. Each control
       and each diagonal operand of the base gate stays diagonal after
       adding the controls. For a native multi-target controlled gate, a
       diagonal single-qubit base preserves every target. Other controlled
       gates are judged by their executed circuit, including library gates
       with definitions a caller may have
       replaced. Their unitary proves diagonality when they have at most six
       qubits and bound parameters. For wider or unbound gates, examining
       the definition instruction by instruction can leave some diagonal
       operands unproven.
    4. :data:`DIAGONAL_1Q_GATES` for Qiskit's own single-qubit operations.
       A native :class:`~qiskit.circuit.library.PauliGate` is diagonal at
       each ``I`` or ``Z`` in its string, subject to any cached definition.
       A :class:`~qiskit.circuit.library.HamiltonianGate` preserves any
       operand its generator leaves diagonal, subject to its cached definition.
       For a native Pauli matrix exponential or stock Lie or Suzuki product
       formula, the sparse generator proves an operand is diagonal when
       every nonzero term commutes with its ``Z``.
       A native ``DiagonalGate`` preserves all its operands. A uniformly
       controlled Pauli rotation preserves its controls and also its target
       for a Z rotation. A native uniformly controlled unitary preserves
       its controls. Native permutations and binary linear functions preserve
       the operands they map to themselves. A Clifford preserves an operand
       if its tableau maps that operand's Z to the same positive Z.
       Cached definitions must agree with these proofs.
    5. User-defined gates are checked by their matrix or recursively through
       their definition. Explicit unitary matrices are inspected directly.

    Anything else is reported as non-diagonal on every operand.
    """
    return _diagonal_positions(operation, frozenset())


def _diagonal_positions(operation: Any, ancestors: frozenset[int]) -> frozenset[int]:
    if id(operation) in ancestors:
        raise ValueError(f"cannot classify a cyclic gate definition ({operation.name})")

    if is_directive(operation):
        # A barrier applies no unitary, so it trivially commutes with every Z.
        return frozenset(range(_num_qubits(operation)))

    if type(operation) is Clifford:
        # U Z_i U† must be +Z_i. A minus sign exchanges the two labels.
        fixed = (
            operation.stab_z.diagonal()
            & (np.count_nonzero(operation.stab_z, axis=1) == 1)
            & ~operation.stab_x.any(axis=1)
            & ~operation.stab_phase
        )
        return frozenset(np.flatnonzero(fixed).tolist())

    if isinstance(operation, AnnotatedOperation):
        if type(operation) is not AnnotatedOperation:
            return _unitary_diagonal_positions(operation, ancestors) or frozenset()
        base = operation.base_op
        path = ancestors | {id(operation)}
        # An annotation reads its bare base through Qiskit's array protocol.
        if _standard_gate_array_overridden(base) or (
            _has_custom_matrix(base, bare=True) and hasattr(base, "__array__")
        ):
            annotated_positions = (
                _unitary_diagonal_positions(base, path, bare=True) or frozenset()
            )
        else:
            annotated_positions = _diagonal_positions(base, path)
        width = _num_qubits(base)
        for modifier in operation.modifiers:
            if isinstance(modifier, ControlModifier):
                controls = modifier.num_ctrl_qubits
                annotated_positions = frozenset(range(controls)) | frozenset(
                    controls + position for position in annotated_positions
                )
                width += controls
            elif isinstance(modifier, PowerModifier) and modifier.power == 0:
                annotated_positions = frozenset(range(width))
            elif not isinstance(modifier, (InverseModifier, PowerModifier)):
                return frozenset()
        return annotated_positions

    native = _standard_gates_by_mark().get(getattr(operation, "_standard_gate", None))
    name = native.name if native is not None else None
    if isinstance(operation, Delay) and operation.name == "delay":
        name = "delay"
    if name is not None:
        explicit = DIAGONAL_QARG_POSITIONS.get(name)
        if explicit is not None:
            return frozenset(explicit)

    if isinstance(operation, ControlledGate):
        if isinstance(native, ControlledGate):
            # Qiskit executes the native gate even when a mutable instance's
            # base_gate metadata has been replaced.
            if operation.num_qubits != native.num_qubits:
                return frozenset()
            operation = native
        elif not _is_qiskit_operation(operation) or _uses_cached_definition(operation):
            # The executed definition can differ from the nominal base gate.
            return _definition_diagonal_positions(operation, ancestors)
        num_ctrl = operation.num_ctrl_qubits
        if type(num_ctrl) is bool or not isinstance(num_ctrl, int) or num_ctrl < 0:
            return frozenset()
        positions = set(range(num_ctrl))
        base_gate = getattr(operation, "base_gate", None)
        if base_gate is not None:
            base_positions = _diagonal_positions(base_gate, ancestors | {id(operation)})
            if type(operation) is MCMTGate and 0 in base_positions:
                positions.update(range(num_ctrl, operation.num_qubits))
            else:
                positions.update(num_ctrl + position for position in base_positions)
        return frozenset(positions)

    if _num_qubits(operation) == 1 and name in DIAGONAL_1Q_GATES:
        return frozenset({0})

    if type(operation) in (
        PauliGate,
        HamiltonianGate,
        PauliEvolutionGate,
        DiagonalGate,
        LinearFunction,
        PermutationGate,
        UCGate,
        UCRXGate,
        UCRYGate,
        UCRZGate,
    ):
        width = operation.num_qubits
        if type(operation) is PauliGate:
            generator = operation.params[0]
            if not isinstance(generator, str) or len(generator) != width:
                return frozenset()
            native_positions = frozenset(
                position
                for position, axis in enumerate(reversed(generator))
                if axis in "IZ"
            )
        elif type(operation) is HamiltonianGate:
            # If [H, Z_i] is zero, so is [exp(-itH), Z_i] at every duration.
            native_positions = (
                _matrix_diagonal_positions(operation.params[0], width) or frozenset()
            )
        elif type(operation) is PauliEvolutionGate:
            native_positions = _pauli_evolution_diagonal_positions(operation)
        elif type(operation) is DiagonalGate:
            if len(operation.params) != 1 << width or not all(
                isfinite(entry.real) and isfinite(entry.imag)
                for entry in operation.params
            ):
                return frozenset()
            native_positions = frozenset(range(width))
        elif type(operation) is LinearFunction:
            # Each row maps the input labels to that operand's output label.
            linear = operation.linear
            if not isinstance(linear, np.ndarray) or linear.shape != (width, width):
                return frozenset()
            fixed = (linear.diagonal() == 1) & (np.count_nonzero(linear, axis=1) == 1)
            native_positions = frozenset(np.flatnonzero(fixed).tolist())
        elif type(operation) is PermutationGate:
            pattern = operation.pattern
            if len(pattern) != width:
                return frozenset()
            native_positions = frozenset(
                operand for operand, source in enumerate(pattern) if source == operand
            )
        elif type(operation) is UCGate:
            # The single-qubit unitary selected by each control word acts on
            # operand zero. Implementing it up to a diagonal changes no labels.
            native_positions = frozenset(range(1, width))
        else:
            axis = operation.rot_axes
            if (
                axis not in ("X", "Y", "Z")
                or len(operation.params) != 1 << (width - 1)
                or any(finite_phase_angle(angle) is None for angle in operation.params)
            ):
                return frozenset()
            native_positions = frozenset(range(0 if axis == "Z" else 1, width))
        definition = operation._definition
        if native_positions and definition is not None:
            # Qiskit can use the native matrix or the circuit definition.
            # A caller can replace a cached definition, so check both forms.
            if definition.num_qubits != width:
                return frozenset()
            path = ancestors | {id(operation)}
            if type(operation) in (UCRXGate, UCRYGate, UCRZGate):
                # Qiskit packages these decompositions in a single instruction
                # over the same wires and in the same order as the rotation.
                if len(definition.data) == 1:
                    (instruction,) = definition.data
                    wrapper = instruction.operation
                    if (
                        type(wrapper) is Instruction
                        and instruction.qubits == tuple(definition.qubits)
                        and not instruction.clbits
                        and wrapper.definition is not None
                        and wrapper.definition.num_qubits == width
                    ):
                        definition = wrapper.definition
                        path |= {id(wrapper)}
                if 0 in native_positions and _ucrz_definition_is_diagonal(
                    definition, path
                ):
                    return native_positions
            return native_positions & _circuit_diagonal_positions(definition, path)
        return native_positions

    if isinstance(operation, UnitaryGate):
        return _unitary_diagonal_positions(operation, ancestors) or frozenset()
    if _has_custom_matrix(operation) or (
        isinstance(operation, Gate) and not _is_qiskit_operation(operation)
    ):
        return _definition_diagonal_positions(operation, ancestors)

    return frozenset()


def _pauli_evolution_diagonal_positions(
    operation: PauliEvolutionGate,
) -> frozenset[int]:
    """Prove conserved computational-basis labels without building a matrix."""
    synthesis = operation.synthesis
    if type(synthesis) is LieTrotter or type(synthesis) is SuzukiTrotter:
        # Every built-in atomic term evolution preserves the positions its
        # generator commutes with, regardless of order or repetitions.
        if (
            synthesis._atomic_evolution is not None
            or synthesis.atomic_evolution is not None
        ):
            return frozenset()
    elif type(synthesis) is not MatrixExponential:
        return frozenset()
    duration = operation.time
    if (
        not isinstance(duration, ParameterExpression)
        and finite_phase_angle(duration) is None
    ):
        return frozenset()

    generator = operation.operator
    groups = generator if isinstance(generator, list) else [generator]
    changing: set[int] = set()
    try:
        for group in groups:
            for word, positions, coefficient in group.to_sparse_list():
                value = complex(coefficient)
                if value.imag or not isfinite(value.real):
                    return frozenset()
                if value.real:
                    # The 0 and 1 projectors commute with Z as well.
                    changing.update(
                        position
                        for axis, position in zip(word, positions, strict=True)
                        if axis not in "IZ01"
                    )
    except (TypeError, ValueError, OverflowError):
        return frozenset()
    return frozenset(range(_num_qubits(operation))) - changing


def _is_qiskit_operation(operation: Any) -> bool:
    """True for Qiskit's standard gates and the classes of its circuit library.

    These classes supply native structural metadata. A cached definition
    can still replace what a definition-driven gate executes. Qiskit's
    singleton classes carry no module and are marked as standard gates.
    """
    module = type(operation).__module__ or ""
    return is_standard_gate(operation) or module.startswith("qiskit.circuit.library")


def _uses_stored_unitary(operation: Any) -> bool:
    # Qiskit stores the matrix directly for the native unitary name.
    return isinstance(operation, UnitaryGate) and operation.name == "unitary"


def _has_custom_matrix(operation: Any, *, bare: bool = False) -> bool:
    """Identify Python instructions with a matrix in the given lookup context."""
    if not isinstance(operation, Instruction) or operation.num_clbits:
        return False
    if not bare and isinstance(operation, UnitaryGate):
        return not _uses_stored_unitary(operation)
    if _is_qiskit_operation(operation):
        return False
    if (bare or isinstance(operation, Gate)) and hasattr(operation, "__array__"):
        return True
    method = getattr(operation, "to_matrix", None)
    return callable(method) and getattr(method, "__func__", None) is not Gate.to_matrix


def _uses_cached_definition(operation: ControlledGate) -> bool:
    """A definition-driven library gate whose definition may have been replaced."""
    # Qiskit stores default synthesis and explicit replacements in the same
    # field. Inspect an existing definition without synthesizing a lazy one.
    return (
        operation._definition is not None
        and operation._standard_gate is None
        and type(operation).to_matrix is Gate.to_matrix
        and not hasattr(operation, "__array__")
    )


def _unitary_diagonal_positions(
    operation: Any, ancestors: frozenset[int], *, bare: bool = False
) -> frozenset[int] | None:
    """Check a stored or small unitary using Qiskit's matrix lookup order."""
    num_qubits = _num_qubits(operation)
    explicit = _uses_stored_unitary(operation)
    if not explicit and num_qubits > _MAX_UNITARY_QUBITS:
        return None

    definition = getattr(operation, "_definition", None)
    if (
        not explicit
        and isinstance(definition, QuantumCircuit)
        and definition.num_qubits == num_qubits
        and _needs_compiled_definition_proof(operation)
    ):
        # An empty executed proof leaves nothing for the nominal matrix to
        # confirm. In particular, that matrix can exponentiate a Pauli
        # generator whose compiled definition does something else.
        if not _circuit_diagonal_positions(definition, ancestors | {id(operation)}):
            return frozenset()

    from qiskit.quantum_info import Operator

    try:
        if explicit and not bare:
            unitary = operation.params[0]
        elif not bare and _has_custom_matrix(operation):
            # For a circuit instruction, to_matrix takes precedence over the
            # array protocol. Let Qiskit handle fallback to the definition.
            circuit = QuantumCircuit(num_qubits)
            circuit.append(operation, circuit.qubits)
            unitary = Operator(circuit).data
        else:
            unitary = Operator(operation).data
    except Exception:  # noqa: BLE001 - a gate that cannot be built is judged below
        return None
    positions = _matrix_diagonal_positions(unitary, num_qubits)
    if positions and not explicit and _needs_compiled_definition_proof(operation):
        definition = getattr(operation, "_definition", None)
        if not isinstance(definition, QuantumCircuit) or (
            definition.num_qubits != num_qubits
        ):
            return frozenset()
        return positions & _circuit_diagonal_positions(
            definition, ancestors | {id(operation)}
        )
    return positions


def _needs_compiled_definition_proof(operation: Any) -> bool:
    """Find operations whose dense matrix can hide basis flips in synthesis."""
    pending = [operation]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, PauliEvolutionGate):
            # Operator can exponentiate the whole generator even when the
            # executed product formula or an override acts differently.
            return True
        if isinstance(current, AnnotatedOperation):
            pending.append(current.base_op)
        elif isinstance(current, ControlledGate) and current.base_gate is not None:
            pending.append(current.base_gate)
        # Operator reads and caches the definitions of composite gates.
        definition = getattr(current, "_definition", None)
        if isinstance(definition, QuantumCircuit):
            if type(current) in (PauliGate, HamiltonianGate, PermutationGate):
                return True
            pending.extend(item.operation for item in definition.data)
    return False


def _matrix_diagonal_positions(matrix: Any, num_qubits: int) -> frozenset[int] | None:
    """Find the operand labels no nonzero matrix entry changes."""
    width = 2**num_qubits
    if not isinstance(matrix, np.ndarray) or matrix.shape != (width, width):
        return None
    # Each nonzero amplitude maps its input column to its output row. XOR
    # identifies the operand labels it changes. Inspect one row at a time
    # so even a wide stored matrix needs only one row of temporary memory.
    disturbed = 0
    for row_index, row in enumerate(matrix):
        columns = np.flatnonzero(row)
        disturbed |= int(np.bitwise_or.reduce(columns ^ row_index))
        if disturbed == width - 1:
            return frozenset()
    return frozenset(
        position for position in range(num_qubits) if not disturbed & (1 << position)
    )


def _definition_diagonal_positions(
    operation: Any, ancestors: frozenset[int] = frozenset()
) -> frozenset[int]:
    """Diagonal operands of an operation, from what its definition does.

    A narrow enough operation with bound parameters is judged by its unitary.
    Otherwise an operand is diagonal when every gate of the definition acts on
    it diagonally, since a product of operators that each commute with ``Z``
    commutes with it too.
    """
    if type(operation) in (PauliGate, HamiltonianGate, PauliEvolutionGate):
        return _diagonal_positions(operation, ancestors)
    positions = _unitary_diagonal_positions(operation, ancestors)
    if positions is not None:
        return positions
    if _has_custom_matrix(operation):
        # The definition alone cannot prove properties of an independent matrix.
        return frozenset()

    num_qubits = _num_qubits(operation)
    try:
        definition = operation.definition
    except Exception:  # noqa: BLE001 - no definition to read: judged non-diagonal
        return frozenset()
    if not isinstance(definition, QuantumCircuit):
        return frozenset()
    if definition.num_qubits != num_qubits:
        return frozenset()
    return _circuit_diagonal_positions(definition, ancestors | {id(operation)})


def _circuit_diagonal_positions(
    definition: QuantumCircuit, ancestors: frozenset[int]
) -> frozenset[int]:
    index = {qubit: position for position, qubit in enumerate(definition.qubits)}
    disturbed: set[int] = set()
    for instruction in definition.data:
        diagonal = _diagonal_positions(instruction.operation, ancestors)
        disturbed.update(
            index[qubit]
            for position, qubit in enumerate(instruction.qubits)
            if position not in diagonal
        )
    return frozenset(set(range(definition.num_qubits)) - disturbed)


def _ucrz_definition_is_diagonal(
    definition: QuantumCircuit, ancestors: frozenset[int]
) -> bool:
    """Check cancellation of CNOTs on the rotation target of a cached UCRZ."""
    target = definition.qubits[0]
    odd_controls: set[Qubit] = set()
    for instruction in definition.data:
        operation = instruction.operation
        if is_standard_gate(operation, "cx") and instruction.qubits[1] == target:
            # All other instructions preserve the computational labels, so
            # the target flips once for each active control with odd parity.
            odd_controls.symmetric_difference_update((instruction.qubits[0],))
        elif len(_diagonal_positions(operation, ancestors)) != len(instruction.qubits):
            return False
    return not odd_controls


def acts_diagonally(operation: Operation | Any, position: int) -> bool:
    """Return True when ``operation`` commutes with ``Z`` on operand ``position``."""
    if type(position) is bool or not isinstance(position, int):
        raise ValueError("position must be an integer operand index")
    return position in diagonal_positions(operation)


def diagonal_operands(
    operation: Operation | Any, qubits: Sequence[int]
) -> tuple[int, ...]:
    """Return the entries of ``qubits`` whose operand position is diagonal."""
    positions = diagonal_positions(operation)
    return tuple(qubit for index, qubit in enumerate(qubits) if index in positions)


def breaks_cat_copy(operation: Operation | Any, positions: Iterable[int]) -> bool:
    """Return True when ``operation`` disturbs a cat copy of any listed operand.

    ``positions`` are operand indices of the operation that currently host, or
    are mirrored by, a live cat copy. The copy survives only while every one of
    them is acted on diagonally.
    """
    diagonal = diagonal_positions(operation)
    return any(position not in diagonal for position in positions)
