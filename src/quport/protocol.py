# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Executable cat-entanglement circuits for an aggregation plan.

:mod:`quport.aggregation` decides *which* entanglement transactions a mapped
circuit needs. This module emits the circuits that actually perform them, so a
communication plan stops being an accounting artifact and becomes something a
simulator or a backend can run -- and, crucially, something whose correctness
can be checked rather than argued.

The cat-entanglement gadget
---------------------------
For a block with root ``r`` on QPU ``A`` and cat copy on QPU ``B``, with EPR
halves ``a`` (on ``A``) and ``b`` (on ``B``)::

    entangler:     h(a); cx(a, b); cx(r, a); cx(a, b)
    block gates:   every gate of the block, with r replaced by b
    disentangler:  h(b); cz(b, r)

This is the deferred-measurement form of the usual protocol: the ``measure a``
and ``if m: x(b)`` pair becomes ``cx(a, b)``, and ``measure b in X`` with
``if m: z(r)`` becomes ``h(b); cz(b, r)``. Writing it unitarily is what makes
the whole construction checkable with a state vector.

Tracing the algebra through, with :math:`|\\psi\\rangle=\\sum_z\\alpha_z|z\\rangle`:

.. math::

    |\\psi\\rangle_r|0\\rangle_a|0\\rangle_b
    \\;\\longrightarrow\\;
    \\Bigl(\\sum_z \\alpha_z |z\\rangle_r |z\\rangle_b\\Bigr)\\otimes|+\\rangle_a

after the entangler -- ``a`` factors out as :math:`|+\\rangle` and ``b`` carries
``r``'s computational-basis label -- and the disentangler returns ``b`` to
:math:`|+\\rangle` while leaving ``r`` holding the result. Both ancillas end in
a known product state, independent of the data, so an ``h`` restores them to
:math:`|0\\rangle` and they can be recycled by the next block.

That factorisation is exactly what fails when the root is touched
non-diagonally mid-block: ``r`` and ``b`` stay entangled, the disentangler
cannot separate them, and the emitted circuit computes something else.
:func:`verify_telegate_equivalence` detects that, which is what turns
:mod:`quport.entanglement`'s diagonality rule from a stated assumption into a
tested one.

Teleport blocks
---------------
Blocks that no cat copy can serve move the operand instead of copying it. The
emitted circuit shows the state movement as a ``swap`` in and out of the host's
ancilla, which is what teleportation achieves; the two e-bits it costs are
accounted for by the plan. QuPort does not expand the Bell-measurement gadget
itself, because the return trip needs a mid-circuit reset that would make the
program non-unitary and therefore unverifiable by the same route.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import chain
from typing import Any, cast

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import (
    AnnotatedOperation,
    Barrier,
    BreakLoopOp,
    ClassicalRegister,
    ContinueLoopOp,
    ControlFlowOp,
    ControlModifier,
    Delay,
    Gate,
    Instruction,
    InverseModifier,
    Measure,
    PowerModifier,
    Reset,
    Store,
)
from qiskit.circuit.library import (
    GlobalPhaseGate,
    HamiltonianGate,
    Initialize,
    PauliEvolutionGate,
    PauliGate,
    PermutationGate,
    QFTGate,
    UnitaryGate,
)
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford
from qiskit.synthesis import LieTrotter, MatrixExponential, SuzukiTrotter

from quport._phase import _principal_raw_phase, finite_phase_angle
from quport._qiskit_compat import (
    _detach_parameterized_blocks,
    _legacy_mcx_synthesis,
    _may_exit_control_scope,
    _widen_control_scope_exit,
    _written_scope_vars,
)
from quport._validation import (
    _coerce_unitless_float,
    _is_integral_index,
    _ordered_scalar,
    is_boolean,
    validate_nonnegative_integral,
)
from quport.aggregation import (
    AggregationPlan,
    RemoteBlock,
    _filter_unroutable_blocks,
    _plan_port_shortfall,
    _require_cat_copy_semantics,
    _require_plan_for,
    _uses_quantum_operands,
    _validate_ports,
    aggregate_remote_operations,
)
from quport.architecture import MultiQPUArchitecture
from quport.distributed import (
    RemoteOp,
    _fresh_register_name,
    _MissingLocalMeasurement,
    _packed_operand_view,
    reassemble_distributed_program,
)
from quport.entanglement import (
    _has_custom_matrix,
    _standard_gate_array_overridden,
    _uses_stored_unitary,
    is_standard_gate,
)
from quport.network import UNREACHABLE_DISTANCE, _normalize_undirected_adjacency
from quport.pipeline import _uses_sdk_annotation_matrix
from quport.schedule import _is_zero_delay

__all__ = [
    "TelegateProgram",
    "build_telegate_circuit",
    "verify_distributed_program",
    "verify_telegate_equivalence",
]

#: Simulated qubit count above which state-vector verification is refused.
#: 2**24 amplitudes is 256 MiB of complex128 per state vector, and a check
#: holds a few at once.
MAX_VERIFIABLE_QUBITS: int = 24

# Wide operations with a compact synthesis need it before Statevector
# constructs a dense operator. An eleven-qubit operator takes 64 MiB.
_MAX_DENSE_SIMULATION_QUBITS = 10
# Limit repetition so a large integer power does not expand into an unbounded
# number of simulation steps. Controlled powers can use a small base matrix.
_MAX_SPARSE_ANNOTATION_POWER = 32

_STATE_NEUTRAL_OPERATIONS = (Barrier, Delay)


@dataclass(frozen=True)
class TelegateProgram:
    """A circuit that realises an aggregation plan with explicit entanglement.

    Attributes
    ----------
    circuit:
        The emitted circuit. Its first ``n_data`` qubits are the mapped
        circuit's physical qubits, in the same order; the rest are protocol
        ancillas that start and end in the ground state.
    n_data:
        Number of data qubits, i.e. the width of the input mapped circuit.
    ancillas:
        Qubit indices of the protocol ancillas within ``circuit``.
    blocks / epr_pairs:
        Blocks expanded and the EPR pairs they consume.
    unschedulable_gates:
        Cross-QPU gates with missing blocks or unavailable network routes.
        They are emitted verbatim.
    measured:
        True when the circuit uses mid-circuit measurement and classical
        feedforward instead of the coherent form.
    """

    circuit: QuantumCircuit
    n_data: int
    ancillas: tuple[int, ...]
    blocks: int
    epr_pairs: int
    unschedulable_gates: int
    measured: bool

    @property
    def n_ancillas(self) -> int:
        """Number of protocol ancillas the expansion needed."""
        return len(self.ancillas)


class _AncillaPool:
    """Hand out ancilla qubit indices, reusing ones returned in ``|0>``."""

    __slots__ = ("_free", "_allocated", "_base")

    def __init__(self, base: int) -> None:
        self._base = base
        self._free: list[int] = []
        self._allocated = 0

    def acquire(self) -> int:
        if self._free:
            return self._free.pop()
        index = self._base + self._allocated
        self._allocated += 1
        return index

    def release(self, index: int) -> None:
        self._free.append(index)

    @property
    def allocated(self) -> int:
        return self._allocated


def _validate_plan(
    plan: AggregationPlan | None,
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    ports_per_qpu: int | Sequence[int] | None,
) -> AggregationPlan:
    if plan is None:
        return aggregate_remote_operations(mapped, arch, ports_per_qpu=ports_per_qpu)
    if not isinstance(plan, AggregationPlan):
        raise ValueError("plan must be an AggregationPlan")
    _require_plan_for(plan, mapped, arch)
    return plan


def _routable_blocks(
    blocks: Sequence[RemoteBlock], arch: MultiQPUArchitecture
) -> Sequence[RemoteBlock]:
    """Keep only transactions for gates whose every block can reach its host."""
    if not blocks or not validate_nonnegative_integral(
        arch.cfg.link_capacity, label="link_capacity"
    ):
        return ()
    if (
        getattr(arch.qpu_shortest_paths, "__func__", None)
        is not MultiQPUArchitecture.qpu_shortest_paths
    ):
        # The scheduler already treats custom route tables as authoritative.
        distances = arch._validated_qpu_shortest_paths().dist
        return _filter_unroutable_blocks(
            blocks, lambda source, host: distances[source][host] < UNREACHABLE_DISTANCE
        )
    graph_for_device = arch.qpu_graph
    built_in_graph = (
        getattr(graph_for_device, "__func__", None) is MultiQPUArchitecture.qpu_graph
    )
    if (
        type(arch) is MultiQPUArchitecture
        and built_in_graph
        and arch._uses_default_mapping()
        and arch.cfg.comm_qubits_per_qpu
        and arch.cfg.inter_topology in ("switch", "mesh")
    ):
        # These built-in fabrics connect every QPU pair. Skip their dense graph.
        return blocks

    graph: Sequence[Sequence[int]] = graph_for_device()
    if not built_in_graph:
        arch._require_qpu_graph_size(graph)
        graph = _normalize_undirected_adjacency(graph)
    components: dict[int, int] = {}

    def can_route(source: int, host: int) -> bool:
        if source not in components:
            components[source] = source
            pending = [source]
            while pending:
                for neighbor in graph[pending.pop()]:
                    if neighbor not in components:
                        components[neighbor] = source
                        pending.append(neighbor)
        return components.get(host) == components[source]

    return _filter_unroutable_blocks(blocks, can_route)


def build_telegate_circuit(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    plan: AggregationPlan | None = None,
    *,
    coherent: bool = True,
    ports_per_qpu: int | Sequence[int] | None = None,
) -> TelegateProgram:
    """Expand an aggregation plan into an executable circuit.

    Parameters
    ----------
    mapped:
        A circuit whose qubit indices are physical indices of ``arch``.
    arch:
        The architecture that defines the physical-to-QPU mapping.
    plan:
        A pre-computed plan; one is built from the architecture's own port
        budget when omitted.
    coherent:
        ``True`` (default) emits unitary protocol gadgets using deferred
        measurement. ``False`` emits protocol measurements with classical
        feedforward. Both forms preserve operations from the mapped circuit.
    ports_per_qpu:
        Communication-port budget, defaulting to the architecture's budget.
        A supplied plan's emitted blocks must fit this budget.

    Returns
    -------
    TelegateProgram

    Notes
    -----
    Ancillas are recycled between blocks, so the emitted width is driven by how
    many cat copies are live at once rather than by the block count. Both forms
    return every ancilla to the ground state, in the coherent form by an ``h``
    (each ancilla provably ends in :math:`|+\\rangle`) and in the measured form
    by an explicit ``reset``.
    A nonzero delay on a root waits for earlier gates on its live cat copies
    and holds those copies until the delay finishes.
    When any required block lacks a network route, the gate is left unserved.
    """
    return _build_telegate_circuit(
        mapped,
        arch,
        plan,
        coherent=coherent,
        ports_per_qpu=ports_per_qpu,
        validate_cat_copies=True,
    )


def _build_telegate_circuit(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    plan: AggregationPlan | None,
    *,
    coherent: bool,
    ports_per_qpu: int | Sequence[int] | None,
    validate_cat_copies: bool,
) -> TelegateProgram:
    if not isinstance(mapped, QuantumCircuit):
        raise ValueError("mapped must be a QuantumCircuit")
    if not isinstance(arch, MultiQPUArchitecture):
        raise ValueError("arch must be a MultiQPUArchitecture")
    if not isinstance(coherent, bool):
        raise ValueError("coherent must be a boolean")

    mapped = _packed_operand_view(mapped)
    if mapped.parameters:
        mapped = _detach_parameterized_blocks(mapped)

    resolved = _validate_plan(plan, mapped, arch, ports_per_qpu)
    if plan is not None and validate_cat_copies:
        _require_cat_copy_semantics(resolved, mapped)

    n_data = len(mapped.qubits)
    qindex = {qubit: index for index, qubit in enumerate(mapped.qubits)}
    cindex = {clbit: index for index, clbit in enumerate(mapped.clbits)}

    blocks = _routable_blocks(resolved.blocks, arch)
    if plan is not None:
        ports = _validate_ports(ports_per_qpu, arch=arch)
        if shortfall := _plan_port_shortfall(blocks, ports):
            raise ValueError(
                f"aggregation plan exceeds the protocol's comm-port budget ({shortfall})"
            )
    starts: dict[int, list[int]] = {}
    ends: dict[int, list[int]] = {}
    members: dict[int, list[int]] = {}
    for ordinal, block in enumerate(blocks):
        starts.setdefault(block.start_index, []).append(ordinal)
        ends.setdefault(block.end_index, []).append(ordinal)
        for gate_index in block.gate_indices:
            members.setdefault(gate_index, []).append(ordinal)

    # Two classical bits per cat block in the measured form; the coherent form
    # needs none.
    cat_blocks = sum(1 for block in blocks if block.protocol == "cat")
    protocol_bits = 0 if coherent else 2 * cat_blocks

    # Count the peak pool width from block starts and ends. Each opening holds
    # its own copy, with one temporary helper during a cat entangler.
    max_ancillas = live = 0
    for index in sorted(starts.keys() | ends.keys()):
        for ordinal in starts.get(index, ()):
            live += 1
            max_ancillas = max(max_ancillas, live + (blocks[ordinal].protocol == "cat"))
        live -= len(ends.get(index, ()))

    # Keep the names of the authored classical resources. Generated protocol
    # registers share their OpenQASM namespace.
    taken = {creg.name for creg in mapped.cregs}
    taken.update(
        identifier.name
        for identifier in chain(mapped.iter_vars(), mapped.iter_stretches())
        if identifier.name is not None
    )
    work = QuantumRegister(n_data, _fresh_register_name("q", taken))
    taken.add(work.name)
    circuit = QuantumCircuit(work, global_phase=mapped.global_phase)
    if max_ancillas:
        ancilla_name = _fresh_register_name("cat", taken)
        circuit.add_register(QuantumRegister(max_ancillas, ancilla_name))
        taken.add(ancilla_name)
    if mapped.clbits:
        circuit.add_bits(mapped.clbits)
    for creg in mapped.cregs:
        circuit.add_register(creg)
    for var in mapped.iter_input_vars():
        circuit.add_input(var)
    for identifier in mapped.iter_captures():
        circuit.add_capture(identifier)
    for var in mapped.iter_declared_vars():
        circuit.add_uninitialized_var(var)
    for stretch in mapped.iter_declared_stretches():
        circuit.add_stretch(stretch)
    protocol_register: ClassicalRegister | None = None
    if protocol_bits:
        protocol_register = ClassicalRegister(
            protocol_bits, _fresh_register_name("cat_c", taken)
        )
        circuit.add_register(protocol_register)

    pool = _AncillaPool(n_data)
    copy_of: dict[int, int] = {}
    next_protocol_bit = 0
    exit_variables = _written_scope_vars(mapped) if mapped.num_vars else ()

    def with_live_copies(qubits: list[int]) -> list[int]:
        roots = set(qubits)
        return qubits + [
            copy
            for ordinal, copy in copy_of.items()
            if blocks[ordinal].root_phys in roots
        ]

    def open_block(ordinal: int) -> None:
        nonlocal next_protocol_bit
        block = blocks[ordinal]
        root = block.root_phys
        copy = pool.acquire()
        copy_of[ordinal] = copy

        if block.protocol == "teleport":
            # The two e-bits move the operand; the circuit shows the move.
            circuit.swap(root, copy)
            return

        helper = pool.acquire()
        circuit.h(helper)
        circuit.cx(helper, copy)
        circuit.cx(root, helper)
        if coherent:
            circuit.cx(helper, copy)
            # The helper is provably left in |+>; return it to |0> and recycle.
            circuit.h(helper)
        else:
            assert protocol_register is not None
            bit = protocol_register[next_protocol_bit]
            next_protocol_bit += 1
            circuit.measure(helper, bit)
            with circuit.if_test((bit, 1)):
                circuit.x(copy)
            circuit.reset(helper)
        pool.release(helper)

    def close_block(ordinal: int) -> None:
        nonlocal next_protocol_bit
        block = blocks[ordinal]
        root = block.root_phys
        copy = copy_of.pop(ordinal)

        if block.protocol == "teleport":
            circuit.swap(copy, root)
            pool.release(copy)
            return

        circuit.h(copy)
        if coherent:
            circuit.cz(copy, root)
            # The copy is provably left in |+>; return it to |0> and recycle.
            circuit.h(copy)
        else:
            assert protocol_register is not None
            bit = protocol_register[next_protocol_bit]
            next_protocol_bit += 1
            circuit.measure(copy, bit)
            with circuit.if_test((bit, 1)):
                circuit.z(root)
            circuit.reset(copy)
        pool.release(copy)

    unserved = 0
    for index, instruction in enumerate(mapped.data):
        operation = instruction.operation
        qubits = [qindex[qubit] for qubit in instruction.qubits]
        clbits = [circuit.clbits[cindex[clbit]] for clbit in instruction.clbits]

        if isinstance(operation, Barrier):
            # A barrier on a root also orders gates that use its live copy.
            # A barrier with no operands spans all data qubits.
            operands = with_live_copies(qubits or list(range(n_data)))
            circuit.append(Barrier(len(operands), label=operation.label), operands)
            continue
        if isinstance(operation, Delay) and copy_of and not _is_zero_delay(operation):
            operands = with_live_copies(qubits)
            if len(operands) > len(qubits):
                circuit.barrier(*operands)
                circuit.append(operation, qubits, clbits)
                circuit.barrier(*operands)
                continue
        if isinstance(operation, BreakLoopOp | ContinueLoopOp):
            circuit.append(
                _widen_control_scope_exit(
                    operation, circuit.num_qubits, circuit.num_clbits
                ),
                circuit.qubits,
                circuit.clbits,
            )
            continue
        if not _uses_quantum_operands(operation):
            circuit.append(operation, [circuit.qubits[q] for q in qubits], clbits)
            continue

        for ordinal in starts.get(index, ()):
            open_block(ordinal)

        serving = members.get(index, ())
        substitution = {
            blocks[ordinal].root_phys: copy_of[ordinal] for ordinal in serving
        }
        operands = [substitution.get(qubit, qubit) for qubit in qubits]
        # With no serving blocks, a cross-QPU gate is emitted verbatim.
        unserved_gate = (
            not serving
            and len(qubits) > 1
            and len({arch._validated_qpu_of_phys(qubit) for qubit in qubits}) > 1
        )
        if unserved_gate:
            unserved += 1

        if (
            isinstance(operation, ControlFlowOp)
            and _may_exit_control_scope(operation)
            and (max_ancillas or not unserved_gate)
        ):
            # An exit orders both the completed protocol and the operations
            # it might skip. Keep the original operand slots in each branch.
            used = set(operands)
            operands.extend(
                wire for wire in range(circuit.num_qubits) if wire not in used
            )
            used_clbits = set(clbits)
            clbits.extend(bit for bit in circuit.clbits if bit not in used_clbits)
            operation = _widen_control_scope_exit(
                operation,
                circuit.num_qubits,
                circuit.num_clbits,
                variables=exit_variables or None,
            )

        circuit.append(operation, [circuit.qubits[q] for q in operands], clbits)

        for ordinal in ends.get(index, ()):
            close_block(ordinal)

    return TelegateProgram(
        circuit=circuit,
        n_data=n_data,
        ancillas=tuple(range(n_data, n_data + pool.allocated)),
        blocks=len(blocks),
        epr_pairs=sum(block.epr_pairs for block in blocks),
        unschedulable_gates=unserved,
        measured=not coherent,
    )


@contextmanager
def _verification_arithmetic() -> Iterator[None]:
    """Let subnormal amplitude products round normally during verification."""
    import numpy as np

    with np.errstate(under="ignore"):
        yield


@_verification_arithmetic()
def verify_telegate_equivalence(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    plan: AggregationPlan | None = None,
    *,
    seed: int = 0,
    atol: float = 1e-9,
    ports_per_qpu: int | Sequence[int] | None = None,
) -> bool:
    """Check that the emitted protocol circuit computes the mapped circuit.

    Both circuits run on the same pseudo-random product input. The expected
    state combines the mapped circuit's data state with every ancilla in
    ``|0>``. Comparing against this joint state checks the data and catches
    ancillas that could contaminate the next block when reused. The result is
    specific to the sampled input and the fidelity tolerance ``atol``. Both
    simulated states must have unit norm within Qiskit's statevector tolerance.

    Aggregating across a root operation that violates
    :mod:`quport.entanglement`'s diagonality rule can move the cat ancilla out
    of ``|0>``. An intervening ``X`` puts it in ``|1>`` and makes the joint
    fidelity zero.

    Parameters
    ----------
    seed:
        Chooses the random product input state. Verification is deterministic
        for a given seed.
    atol:
        Tolerance on ``1 - fidelity``.

    Raises
    ------
    ValueError
        If the active data qubits and ancillas exceed
        :data:`MAX_VERIFIABLE_QUBITS`, or if the plan leaves gates
        unschedulable, which would make the comparison meaningless.
    """
    import numpy as np

    if not isinstance(mapped, QuantumCircuit):
        raise ValueError("mapped must be a QuantumCircuit")
    tolerance = _validated_atol(atol)
    _require_bound_parameters(mapped)
    # Validate definitions before aggregation tries to inspect their unitary
    # and diagonality to decide which operands can be copied.
    unitary_mapped = _unitary_part(mapped, label="the mapped circuit")
    program = _build_telegate_circuit(
        mapped,
        arch,
        plan,
        coherent=True,
        ports_per_qpu=ports_per_qpu,
        validate_cat_copies=False,
    )
    if program.unschedulable_gates:
        raise ValueError(
            "cannot verify a plan with unschedulable gates. Each remote gate "
            "needs communication ports and a network route."
        )

    unitary_program = _unitary_part(program.circuit, label="the emitted protocol")
    active = _acted_on_qubits(unitary_mapped, unitary_program)
    data_qubits = [qubit for qubit in active if qubit < program.n_data]
    n_data, total = len(data_qubits), len(active)
    if total > MAX_VERIFIABLE_QUBITS:
        raise ValueError(
            f"circuit acts on {total} qubits, above the {MAX_VERIFIABLE_QUBITS}-qubit "
            "state-vector verification limit"
        )

    preparation = _random_product_state(n_data, seed)

    protocol = _widen(preparation.copy(), total)
    protocol.compose(_on_qubits(unitary_program, active), inplace=True)

    reference = preparation.copy()
    reference.compose(_on_qubits(unitary_mapped, data_qubits), inplace=True)

    # Qubits are little-endian, and the ancillas follow the data. The first
    # data-sized slice is the part of the state with every ancilla in |0>.
    states = _simulation_states(protocol, reference)
    if states is None:
        return False
    actual, expected = states
    overlap = float(abs(np.vdot(expected, actual[: expected.size])))
    fidelity = _normalized_fidelity(overlap, actual, expected)
    return bool(fidelity >= 1.0 - tolerance)


@_verification_arithmetic()
def verify_distributed_program(
    mapped: QuantumCircuit,
    local_routed: Mapping[int, QuantumCircuit],
    remote_ops: Sequence[RemoteOp],
    arch: MultiQPUArchitecture,
    *,
    seed: int = 0,
    atol: float = 1e-9,
    routing_permutation: Sequence[int] | None = None,
) -> bool:
    """Check that a distributed compile's artifacts still compute their circuit.

    This is the central claim of distributed compilation: the per-QPU programs
    plus the remote-operation manifest, taken together, are the circuit they
    were split from. It is checked by
    :func:`quport.distributed.reassemble_distributed_program` -- which merges
    them back under qubit and classical-bit dataflow and undoes each QPU's
    routing permutation --
    and comparing the result against the mapped circuit on a pseudo-random
    product input.

    Unlike :func:`verify_telegate_equivalence`, this says nothing about how
    remote gates are physically realised; it checks the splitting, the local
    routing, and the manifest that ties them together.

    Each measurement copies the observed basis value into an ancilla for its
    classical bit. For each outcome, verification compares its probability
    and the conditional state of the unmeasured data qubits. Returning the
    routed circuit to its logical layout lets the verifier discard the same
    measured qubits from both circuits. This accepts readout-equivalent gate
    and routing changes while catching changes to the distribution or to the
    remaining data. Both simulated states must have unit norm within Qiskit's
    statevector tolerance. The mapped circuit must measure each qubit and write
    each classical bit at most once.

    Parameters
    ----------
    remote_ops:
        The manifest matching ``local_routed``: ``routed_remote_ops`` for routed
        programs, ``program.remote_ops`` for unrouted ones.
    routing_permutation:
        The full physical permutation from ``layout.json`` when the programs
        were loaded from OpenQASM. Live routed circuits carry their own layouts.

    Raises
    ------
    ValueError
        If the circuit is too wide to simulate -- the qubits the programs or
        the circuit act on, plus one ancilla per measured classical bit,
        exceed :data:`MAX_VERIFIABLE_QUBITS` -- if
        it measures a qubit or writes a classical bit more than once, or if the
        artifacts are inconsistent enough that they cannot be merged at all.
    """
    if not isinstance(mapped, QuantumCircuit):
        raise ValueError("mapped must be a QuantumCircuit")
    tolerance = _validated_atol(atol)
    _require_bound_parameters(mapped)
    # Refuses mid-circuit measurement, reset and classical control in mapped.
    # The comparison below allows routing swaps after measurements in merged.
    _unitary_part(mapped, label="the mapped circuit")
    expected_writes = _single_measurement_writes(mapped)
    try:
        merged = reassemble_distributed_program(
            mapped,
            local_routed,
            remote_ops,
            arch,
            restore_layout=True,
            routing_permutation=routing_permutation,
        )
    except _MissingLocalMeasurement:
        return False
    _require_bound_parameters(merged)
    if _measurement_writes(merged) != expected_writes:
        # The programs record a different set of classical bits, or record one
        # of them a different number of times: not the same computation.
        return False

    # The merged circuit spans the whole architecture, but a qubit nothing acts
    # on keeps its input state on both sides, so only the qubits something
    # acts on are simulated.
    active = _acted_on_qubits(merged, mapped)
    merged_active = _on_qubits(merged, active)
    mapped_active = _on_qubits(mapped, active)
    width = len(active)
    outcome_slots = _outcome_slots(width, mapped_active, merged_active)
    total = width + len(outcome_slots)
    if total > MAX_VERIFIABLE_QUBITS:
        raise ValueError(
            f"the programs act on {width} qubits, with {len(outcome_slots)} "
            f"measured classical bits, above the {MAX_VERIFIABLE_QUBITS}-qubit "
            "state-vector verification limit"
        )

    preparation = _widen(_random_product_state(width, seed), total)

    actual = preparation.copy()
    actual.compose(
        _measurements_into_ancillas(merged_active, total, outcome_slots),
        qubits=range(total),
        inplace=True,
    )

    expected = preparation.copy()
    expected.compose(
        _measurements_into_ancillas(mapped_active, total, outcome_slots),
        qubits=range(total),
        inplace=True,
    )

    measured_qubits = {
        mapped_active.find_bit(instruction.qubits[0]).index
        for instruction in mapped_active.data
        if isinstance(instruction.operation, Measure)
    }
    states = _simulation_states(actual, expected)
    if states is None:
        return False
    fidelity = _measurement_fidelity(
        *states, n_data=width, measured_qubits=measured_qubits
    )
    return bool(fidelity >= 1.0 - tolerance)


#: Qiskit's non-unitary operations, recognised by class -- as the simulator
#: recognises them -- so that a unitary gate merely named ``measure`` is a gate.
_NON_UNITARY_KINDS = (
    (Measure, "measure"),
    (Reset, "reset"),
    (Initialize, "initialize"),
)


def _unsupported_simulation_work(
    operation: Any, ancestors: frozenset[int] = frozenset(), *, bare: bool = False
) -> tuple[str, str] | None:
    """Identify work the verifier cannot simulate, including inside definitions."""
    if id(operation) in ancestors:
        raise ValueError(
            f"cannot verify an operation with a cyclic definition ({operation.name})"
        )
    for kind, name in _NON_UNITARY_KINDS:
        if isinstance(operation, kind):
            return "nonunitary", name
    if isinstance(operation, Store):
        return "store", "store"
    if isinstance(operation, (ControlFlowOp, BreakLoopOp, ContinueLoopOp)):
        return "controlled", operation.name
    custom_array = bare and _standard_gate_array_overridden(operation)
    # Qiskit can construct a stored unitary with its input check disabled.
    # Check small matrices even when errors in separate gates could cancel.
    if (bare and type(operation) is UnitaryGate) or (
        not bare and _uses_stored_unitary(operation)
    ):
        matrix = operation.params[0]
        width = 1 << operation.num_qubits
        if getattr(matrix, "shape", None) != (width, width):
            raise ValueError(
                f"cannot verify {operation.name}: its stored matrix does not match the instruction width"
            )
        if operation.num_qubits <= _MAX_DENSE_SIMULATION_QUBITS:
            import numpy as np
            from qiskit.quantum_info.operators.predicates import is_unitary_matrix

            # A unitary's entries have magnitude at most one. Screen large
            # unchecked components before the SDK multiplies the matrix.
            if (
                not np.isfinite(matrix).all()
                or np.any(np.abs(matrix.real) > 2)
                or np.any(np.abs(matrix.imag) > 2)
                or not is_unitary_matrix(matrix)
            ):
                raise ValueError(
                    f"cannot verify {operation.name}: its stored matrix is not unitary"
                )
        return None

    # Reading Hamiltonian definitions would synthesize decompositions the
    # simulator ignores when it uses their matrices.
    if (
        isinstance(operation, _STATE_NEUTRAL_OPERATIONS)
        or type(operation) is HamiltonianGate
        or (is_standard_gate(operation) and not custom_array)
        or (
            _is_matrix_exponential(operation)
            and (
                type(operation).to_matrix is not Gate.to_matrix
                or operation._definition is None
            )
        )
        or _is_stock_pauli_formula(operation)
    ):
        # Stock evolutions have no classical work in their native form.
        # Leave synthesis until the stable angle reduction can be selected.
        return None
    if _simulation_matrix_gate(operation, bare=bare) is not None:
        return None
    nested: Iterable[Any] = ()
    bare_base = False
    if isinstance(operation, AnnotatedOperation):
        nested = (operation.base_op,)
        bare_base = _uses_sdk_annotation_matrix(operation, bare=bare)
    else:
        definition = getattr(operation, "definition", None)
        if isinstance(definition, QuantumCircuit):
            nested = (instruction.operation for instruction in definition.data)
    parents = ancestors | {id(operation)}
    for child in nested:
        if unsupported := _unsupported_simulation_work(child, parents, bare=bare_base):
            category, name = unsupported
            return category, f"{name} (inside {operation.name})"
    if operation.num_clbits:
        return "controlled", operation.name
    return None


def _simulation_matrix_gate(operation: Any, *, bare: bool = False) -> Gate | None:
    """Resolve an effective custom matrix before inspecting its fallback circuit."""
    if operation.num_qubits > _MAX_DENSE_SIMULATION_QUBITS:
        return None
    from quport.pipeline import _custom_gate_unitary

    return _custom_gate_unitary(operation, bare=bare)


def _require_bound_parameters(circuit: QuantumCircuit) -> None:
    """Refuse a circuit with unbound parameters, which has no state to simulate."""
    if circuit.parameters:
        names = ", ".join(sorted(parameter.name for parameter in circuit.parameters))
        raise ValueError(
            f"cannot verify a circuit with unbound parameters ({names}); assign "
            "them values first"
        )


def _compact_builtin_gate(operation: Any) -> Gate | None:
    # These circuits implement the matrices provided by the exact Qiskit
    # classes. Subclasses can supply their own matrix semantics.
    if type(operation) is Clifford:
        return operation.to_instruction()
    if type(operation) is PauliGate:
        # Its matrix reads the current label even if its definition is cached.
        return PauliGate(operation.params[0]).definition.to_gate()
    if type(operation) is PermutationGate:
        from qiskit.synthesis.permutation import synth_permutation_basic

        pattern = PermutationGate(operation.pattern).pattern
        return synth_permutation_basic(pattern).to_gate()
    if type(operation) is QFTGate:
        # Its matrix is the exact transform regardless of its cached definition.
        return QFTGate(operation.num_qubits).definition.to_gate()
    return None


def _permutation_power(pattern: Sequence[int], exponent: int) -> list[int]:
    """Raise a validated qubit permutation to a signed integer power."""
    powered = list(range(len(pattern)))
    remaining = set(powered)
    while remaining:
        start = remaining.pop()
        cycle = [start]
        successor = pattern[start]
        while successor != start:
            cycle.append(successor)
            remaining.remove(successor)
            successor = pattern[successor]
        shift = exponent % len(cycle)
        for source, target in zip(cycle, cycle[shift:] + cycle[:shift]):
            powered[source] = target
    return powered


def _is_matrix_exponential(operation: Any) -> bool:
    """Identify a built-in matrix-exponential evolution."""
    return (
        type(operation) is PauliEvolutionGate
        and type(operation.synthesis) is MatrixExponential
    )


def _is_stock_pauli_formula(operation: Any) -> bool:
    """Identify a product formula whose execution is determined by Qiskit."""
    if type(operation) is not PauliEvolutionGate:
        return False
    synthesis = operation.synthesis
    return (
        type(synthesis) in (LieTrotter, SuzukiTrotter)
        and synthesis._atomic_evolution is None
        and synthesis.atomic_evolution is None
    )


def _matches_default_matrix_definition(evolution: PauliEvolutionGate) -> bool:
    """Recognize the generator in a legacy cached definition without exponentiating."""
    import numpy as np

    definition = evolution._definition
    if (
        definition is None
        or evolution.num_qubits > _MAX_DENSE_SIMULATION_QUBITS
        or definition.num_qubits != evolution.num_qubits
        or definition.num_clbits
        or definition.global_phase
        or len(definition.data) != 1
    ):
        return False
    (item,) = definition.data
    gate = item.operation
    if (
        type(gate) is not HamiltonianGate
        or item.qubits != tuple(definition.qubits)
        or gate.params[1] != evolution.time
    ):
        return False
    try:
        (native,) = evolution.synthesis.synthesize(evolution).data
    except (AttributeError, QiskitError, TypeError, ValueError):
        return False
    return type(native.operation) is HamiltonianGate and np.array_equal(
        native.operation.params[0], gate.params[0]
    )


def _lower_evolution(
    operation: Any, ancestors: frozenset[int] = frozenset(), *, bare: bool = False
) -> Gate | AnnotatedOperation | None:
    """Reuse compilation's stable definition before invoking Statevector."""
    if id(operation) in ancestors:
        return None
    if isinstance(operation, AnnotatedOperation) and _uses_sdk_annotation_matrix(
        operation, bare=bare
    ):
        from quport.pipeline import (
            _fractional_rotation,
            _fractionally_powered_pauli_evolution,
            _integer_powered_pauli_evolution,
            _integer_rotation_power,
            _range_reduce_rotation_annotation,
        )

        plan = _integer_rotation_power(operation)
        if plan is not None and _is_matrix_exponential(plan[0]):
            evolution, _, exponent, controls = plan
            result = _integer_powered_pauli_evolution(evolution, exponent, controls)
            if result is not None:
                definition, controls = result
                powered = _verified_pauli_definition(evolution, definition)
                if powered is not None:
                    return (
                        AnnotatedOperation(powered, controls) if controls else powered
                    )
        else:
            fractional = _fractional_rotation(operation) if plan is None else None
            if fractional is not None and _is_matrix_exponential(fractional[0]):
                evolution, _, powers, amplification, controls = fractional
                result = _fractionally_powered_pauli_evolution(
                    evolution, powers, amplification, controls
                )
                if result is not None:
                    definition, controls = result
                    powered = _verified_pauli_definition(evolution, definition)
                    if powered is not None:
                        return (
                            AnnotatedOperation(powered, controls)
                            if controls
                            else powered
                        )
            else:
                powered_rotation = _range_reduce_rotation_annotation(operation)
                if powered_rotation is not None:
                    return powered_rotation
        base = _lower_evolution(
            operation.base_op, ancestors | {id(operation)}, bare=True
        )
        if base is not None:
            return AnnotatedOperation(base, operation.modifiers)
    elif type(operation) is GlobalPhaseGate:
        (angle,) = operation.params
        if isinstance(angle, int) and finite_phase_angle(angle) != angle:
            # The SDK forms the matrix from a binary64 angle, which can
            # round or overflow before applying an exact integer phase.
            principal = _principal_raw_phase(Fraction(angle))
            return GlobalPhaseGate(float(principal), label=operation.label)
    elif type(operation) is HamiltonianGate:
        from quport.pipeline import _range_reduced_hamiltonian_evolution

        definition = _range_reduced_hamiltonian_evolution(operation)
        if definition is not None:
            return definition.to_gate()
    elif _is_matrix_exponential(operation):
        return _lower_pauli_exponential(operation)
    elif _is_stock_pauli_formula(operation):
        from quport.pipeline import _definition_to_expand

        # Qiskit's matrix can represent the exact Hamiltonian rather
        # than the compiled product formula. Compile its current settings
        # because changing the duration can leave a stale cached definition.
        definition = _definition_to_expand(operation)
        unitary = _unitary_part(definition, label="the product-formula definition")
        return _lower_for_statevector(unitary).to_gate()
    return None


def _lower_pauli_exponential(operation: PauliEvolutionGate) -> Gate | None:
    """Use the exact dense evolution plan while preserving legacy gate overrides."""
    from quport.pipeline import _range_reduced_evolution

    return _verified_pauli_definition(operation, _range_reduced_evolution(operation))


def _verified_pauli_definition(
    operation: PauliEvolutionGate, definition: QuantumCircuit | None
) -> Gate | None:
    """Lower analytic rotations while honoring legacy matrix definitions."""
    if definition is None or (
        type(operation).to_matrix is Gate.to_matrix
        and operation._definition is not None
        and not _matches_default_matrix_definition(operation)
    ):
        return None
    # Expand full-width Pauli rotations so simulation avoids their matrices.
    definition = definition.decompose(gates_to_decompose=PauliEvolutionGate)
    if any(isinstance(item.operation, AnnotatedOperation) for item in definition.data):
        # Symmetry sectors contain controlled subcircuits. Synthesize those
        # controls before Statevector turns a whole sector into a matrix.
        definition = _synthesize_verification_controls(definition)
    return definition.to_gate()


def _lower_for_statevector(circuit: QuantumCircuit) -> QuantumCircuit:
    """Use stable circuit implementations before Statevector forms a matrix."""
    lowered: QuantumCircuit | None = None
    for index, instruction in enumerate(circuit.data):
        operation = instruction.operation
        wide = operation.num_qubits > _MAX_DENSE_SIMULATION_QUBITS
        replacement = _lower_evolution(operation)
        if isinstance(operation, AnnotatedOperation) and (
            replacement is None or isinstance(replacement, AnnotatedOperation)
        ):
            if wide:
                annotation = (
                    replacement
                    if isinstance(replacement, AnnotatedOperation)
                    else operation
                )
                wide_gate = _synthesize_wide_annotation(annotation)
                if wide_gate is None and (
                    replacement is not None
                    or _lower_annotated_definition(operation) is not None
                ):
                    raise ValueError(
                        "cannot verify a wide annotated gate with these modifiers "
                        "without building a dense matrix"
                    )
                replacement = wide_gate
            elif replacement is None:
                replacement = _lower_annotated_definition(operation)
        elif replacement is None:
            if wide:
                replacement = _compact_builtin_gate(operation)
            if replacement is None:
                replacement = _with_lowered_simulation_definition(operation)

        if replacement is None:
            continue
        if replacement.num_qubits != operation.num_qubits:
            raise ValueError(
                f"cannot synthesize {operation.name} for verification: "
                "its operands do not match the instruction width"
            )
        if lowered is None:
            lowered = circuit.copy()
        lowered.data[index] = lowered.data[index].replace(operation=replacement)
    return circuit if lowered is None else lowered


def _with_lowered_simulation_definition(operation: Any) -> Any:
    """Use the instruction matrix or lower its effective definition."""
    if (
        _uses_stored_unitary(operation)
        or type(operation) is HamiltonianGate
        or is_standard_gate(operation)
    ):
        return None
    stored = _simulation_matrix_gate(operation)
    if stored is not None:
        return stored
    definition = getattr(operation, "definition", None)
    if not isinstance(definition, QuantumCircuit):
        return None
    rewritten = _lower_for_statevector(definition)
    if rewritten is definition:
        return None
    # An immutable singleton can return itself from copy().
    replacement = (
        operation.to_mutable()
        if isinstance(operation, Instruction)
        else operation.copy()
    )
    replacement.definition = rewritten
    return replacement


def _lower_annotated_definition(
    operation: AnnotatedOperation, *, bare: bool = False
) -> AnnotatedOperation | None:
    """Lower a definition before an annotation converts it to an operator."""
    if not _uses_sdk_annotation_matrix(operation, bare=bare):
        return None
    base = operation.base_op
    if isinstance(base, AnnotatedOperation):
        replacement = _lower_annotated_definition(base, bare=True)
    else:
        # A bare operation's array takes precedence over both its matrix
        # method and its definition when Qiskit evaluates an annotation.
        if hasattr(base, "__array__"):
            return None
        to_matrix = getattr(base, "to_matrix", None)
        if (
            to_matrix is not None
            and getattr(to_matrix, "__func__", None) is not Gate.to_matrix
        ):
            if base.num_qubits > _MAX_DENSE_SIMULATION_QUBITS:
                return None
            try:
                if to_matrix() is not None:
                    return None
            except QiskitError:
                pass
        replacement = _with_lowered_simulation_definition(base)
    if replacement is None:
        return None
    return AnnotatedOperation(replacement, operation.modifiers)


def _base_for_annotation_synthesis(
    base: Any, ancestors: frozenset[int] = frozenset(), *, in_definition: bool = False
) -> Any:
    """Preserve the matrix that Qiskit uses before adding controls or inverting."""
    if id(base) in ancestors:
        return None
    evolution = _lower_evolution(base, ancestors, bare=not in_definition)
    if evolution is not None:
        return evolution
    compact = _compact_builtin_gate(base)
    if compact is not None:
        return compact if compact.num_qubits == base.num_qubits else None

    parents = ancestors | {id(base)}
    if isinstance(base, AnnotatedOperation) and _uses_sdk_annotation_matrix(
        base, bare=not in_definition
    ):
        operation = base.base_op
        child = _base_for_annotation_synthesis(operation, parents)
        if child is None:
            return None
        if child is operation:
            return base
        return AnnotatedOperation(child, base.modifiers)

    if in_definition:
        # The circuit packs these instructions in their native representation.
        # Their Python matrix methods apply only when read as bare operands.
        stored_unitary = _uses_stored_unitary(base)
        if stored_unitary and not base.num_qubits:
            return _unitary_definition_gate(base)
        if stored_unitary or is_standard_gate(base):
            return base

    to_matrix = getattr(base, "to_matrix", None)
    uses_gate_method = getattr(to_matrix, "__func__", None) is Gate.to_matrix
    has_array = hasattr(base, "__array__")
    prefer_array = has_array and not in_definition
    matrix = None
    if prefer_array or (to_matrix is not None and (not uses_gate_method or has_array)):
        # Standard gates supply exact control circuits and efficient synthesis.
        # Custom subclasses can inherit their marker but override the matrix.
        if (
            uses_gate_method
            and is_standard_gate(base)
            and not _standard_gate_array_overridden(base)
            and (base.base_class.__module__ or "").startswith(
                "qiskit.circuit.library.standard_gates."
            )
        ):
            return base
        if base.num_qubits > _MAX_DENSE_SIMULATION_QUBITS:
            return None
        try:
            if prefer_array:
                from qiskit.quantum_info import Operator

                matrix = Operator(base).data
            elif to_matrix is not None:
                matrix = to_matrix()
        except QiskitError:
            if prefer_array:
                return None
    if matrix is not None:
        try:
            unitary = UnitaryGate(matrix)
            if unitary.num_qubits == base.num_qubits:
                return _unitary_definition_gate(unitary)
        except QiskitError:
            pass
        return None

    # Within a definition, Qiskit uses each child's instruction matrix
    # before unrolling its definition. The bare array rule does not apply.
    definition = getattr(base, "definition", None)
    if not isinstance(definition, QuantumCircuit):
        return base
    replacement: QuantumCircuit | None = None
    for index, instruction in enumerate(definition.data):
        operation = instruction.operation
        child = _base_for_annotation_synthesis(operation, parents, in_definition=True)
        if child is None:
            return None
        if child is operation:
            continue
        if replacement is None:
            replacement = definition.copy()
        replacement.data[index] = instruction.replace(operation=child)
    if replacement is None:
        return base
    try:
        return replacement.to_gate()
    except QiskitError:
        return None


def _unitary_definition_gate(unitary: UnitaryGate) -> Gate:
    """Use a scalar phase directly, including on SDKs that cannot define it."""
    if not unitary.num_qubits:
        value = unitary.params[0][0, 0]
        return GlobalPhaseGate(math.atan2(value.imag, value.real), label=unitary.label)
    return unitary.definition.to_gate()


def _synthesize_verification_controls(circuit: QuantumCircuit) -> QuantumCircuit:
    """Lower controlled circuits into gates Statevector can apply individually."""
    from qiskit.transpiler import PassManager, TranspilerError
    from qiskit.transpiler.passes import HighLevelSynthesis

    synthesis = HighLevelSynthesis(basis_gates=["u", "cx"], qubits_initially_zero=False)
    try:
        with _legacy_mcx_synthesis():
            return PassManager(synthesis).run(circuit)
    except TranspilerError as exc:
        raise ValueError(
            "cannot synthesize an annotated gate for verification"
        ) from exc


def _synthesize_wide_annotation(operation: AnnotatedOperation) -> Gate | None:
    """Lower eligible wide annotations without building a full controlled matrix."""
    if not _uses_sdk_annotation_matrix(operation):
        return None
    base = operation.base_op
    modifiers = list(operation.modifiers)
    while isinstance(base, AnnotatedOperation) and _uses_sdk_annotation_matrix(
        base, bare=True
    ):
        modifiers[0:0] = base.modifiers
        base = base.base_op
    if (
        isinstance(base, AnnotatedOperation)
        and base.num_qubits > _MAX_DENSE_SIMULATION_QUBITS
    ):
        return None

    controls: list[ControlModifier] = []
    powers: list[InverseModifier | PowerModifier] = []
    exponent = 1
    integer_power = True
    for modifier in modifiers:
        if isinstance(modifier, ControlModifier):
            controls.append(modifier)
        elif isinstance(modifier, InverseModifier):
            powers.append(modifier)
            exponent = -exponent
        elif isinstance(modifier, PowerModifier):
            try:
                factor = int(modifier.power)
            except (TypeError, ValueError, OverflowError):
                return None
            powers.append(modifier)
            integer_power &= factor == modifier.power
            exponent *= factor
        else:
            return None

    if integer_power and type(base) is PauliGate:
        if len(base.params[0]) == base.num_qubits:
            # A Pauli squares to the identity, even under controls. Rebuild
            # its definition from the current label before synthesizing it.
            exponent %= 2
            base = _compact_builtin_gate(base)
    elif integer_power and type(base) is PermutationGate:
        pattern = PermutationGate(base.pattern).pattern.tolist()
        if len(pattern) == base.num_qubits:
            base = PermutationGate(_permutation_power(pattern, exponent))
            exponent = 1

    if not integer_power or abs(exponent) > _MAX_SPARSE_ANNOTATION_POWER:
        if not controls or base.num_qubits > _MAX_DENSE_SIMULATION_QUBITS:
            return None
        # A controlled unitary is the identity on its inactive subspace.
        # Each inverse or principal power leaves that identity unchanged, so
        # only the base needs a matrix. Keep the order of its modifiers:
        # principal powers need not combine by multiplying their exponents.
        try:
            powered = AnnotatedOperation(base, powers)
            powered = _lower_annotated_definition(powered) or powered
            base = _unitary_definition_gate(UnitaryGate(powered.to_matrix()))
        except QiskitError:
            return None
        # Additional controls are prepended to the operand list, so their
        # state occupies the low bits of the combined control register.
        control_count = control_state = 0
        for modifier in controls:
            control_count += modifier.num_ctrl_qubits
            control_state <<= modifier.num_ctrl_qubits
            control_state |= cast(int, modifier.ctrl_state)
        controls = [ControlModifier(control_count, control_state)]
        exponent = 1

    lowered = QuantumCircuit(operation.num_qubits)
    if exponent == 0:
        return lowered.to_gate()
    if (
        controls
        or exponent < 0
        or isinstance(base, AnnotatedOperation)
        or _standard_gate_array_overridden(base)
        or (hasattr(base, "__array__") and _has_custom_matrix(base, bare=True))
    ):
        base = _base_for_annotation_synthesis(base)
        if base is None:
            return None

    # Integer powers and inversion commute with adding controls. Synthesize
    # the controls on the base once, then compose powers of that circuit in
    # the original qubit order. This also preserves conditional global phase.
    lowered.append(
        AnnotatedOperation(base, controls) if controls else base, lowered.qubits
    )
    if controls:
        lowered = _synthesize_verification_controls(lowered)
    else:
        lowered = _lower_for_statevector(lowered)
    try:
        if exponent < 0:
            lowered = lowered.inverse()
        if abs(exponent) > 1:
            lowered = lowered.repeat(abs(exponent))
        return lowered.to_gate()
    except QiskitError:
        # For example, a custom gate can provide a matrix but no circuit
        # inverse. Leave that gate to the existing state-vector path.
        return None


#: The smallest accepted tolerance on ``1 - fidelity`` leaves room for
#: floating-point rounding.
MIN_VERIFICATION_ATOL = 1e-12


def _validated_atol(atol: object) -> float:
    """Return a tolerance on ``1 - fidelity`` that can still decide a check.

    A boolean is not a tolerance, and one of 1 or more -- or an infinite one --
    passes every circuit, while NaN fails every one; each would turn the
    verification into a constant. A tolerance below the rounding floor can
    reject equivalent states.
    """
    if is_boolean(atol):
        raise ValueError("atol must be numeric, not boolean")
    try:
        value = _coerce_unitless_float(atol)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("atol must be numeric") from None
    original = _ordered_scalar(atol, value) if value == MIN_VERIFICATION_ATOL else value
    minimum = (
        Decimal.from_float(MIN_VERIFICATION_ATOL)
        if isinstance(original, Decimal)
        else MIN_VERIFICATION_ATOL
    )
    if not (minimum <= original and value < 1.0):
        raise ValueError(
            f"atol must be a finite tolerance in [{MIN_VERIFICATION_ATOL:g}, 1): "
            "below that, rounding in the simulation fails correct programs"
        )
    return value


def _unitary_part(circuit: QuantumCircuit, *, label: str) -> QuantumCircuit:
    """Return ``circuit`` without its terminating measurements.

    Verification compares state vectors, so it can only speak about the state a
    circuit prepares. Terminating measurements are dropped -- they read that
    state out without changing it -- while a measurement or reset that other
    operations depend on genuinely changes what the circuit computes, and is
    refused rather than quietly ignored. So is classical control: an operation
    conditioned on a classical bit, or any other control-flow block, has no
    state-vector evolution to compare. Barriers and delays are dropped because
    they do not change the ideal state.
    """
    terminating = _terminating_measurements(circuit)
    trimmed = QuantumCircuit(len(circuit.qubits), global_phase=circuit.global_phase)
    position = {qubit: index for index, qubit in enumerate(circuit.qubits)}
    blockers: dict[str, set[str]] = {
        "nonunitary": set(),
        "controlled": set(),
        "store": set(),
    }
    for index, instruction in enumerate(circuit.data):
        operation = instruction.operation
        if index in terminating or isinstance(operation, _STATE_NEUTRAL_OPERATIONS):
            continue
        if unsupported := _unsupported_simulation_work(operation):
            category, name = unsupported
            blockers[category].add(name)
        else:
            trimmed.append(
                operation, [trimmed.qubits[position[q]] for q in instruction.qubits]
            )
    if surviving := blockers["nonunitary"]:
        raise ValueError(
            f"cannot verify {label}: it contains mid-circuit "
            f"{', '.join(sorted(surviving))}, which state-vector comparison "
            "cannot represent"
        )
    if controlled := blockers["controlled"]:
        raise ValueError(
            f"cannot verify {label}: it contains classically controlled "
            f"{', '.join(sorted(controlled))}, which state-vector comparison "
            "cannot represent"
        )
    if stores := blockers["store"]:
        raise ValueError(
            f"cannot verify {label}: it contains a classical {', '.join(sorted(stores))}, which "
            "state-vector comparison cannot represent"
        )
    return trimmed


def _terminating_measurements(circuit: QuantumCircuit) -> set[int]:
    """Positions of the measurements nothing later depends on.

    A measurement terminates its qubit when nothing but barriers, delays, and
    other terminating measurements acts on that qubit afterwards. A barrier
    across the whole register can order a later gate on other qubits without
    reading the qubit that was measured.
    """
    used_later: set[Any] = set()
    terminating: set[int] = set()
    for index in range(len(circuit.data) - 1, -1, -1):
        instruction = circuit.data[index]
        operation = instruction.operation
        if isinstance(operation, _STATE_NEUTRAL_OPERATIONS):
            continue
        if isinstance(operation, Measure) and used_later.isdisjoint(instruction.qubits):
            terminating.add(index)
            continue
        used_later.update(instruction.qubits)
    return terminating


def _measurement_writes(circuit: QuantumCircuit) -> dict[Any, int]:
    """How many measurements write each classical bit of ``circuit``."""
    writes: dict[Any, int] = {}
    for instruction in circuit.data:
        if isinstance(instruction.operation, Measure):
            for clbit in instruction.clbits:
                writes[clbit] = writes.get(clbit, 0) + 1
    return writes


def _single_measurement_writes(circuit: QuantumCircuit) -> dict[Any, int]:
    """Return the bits ``circuit`` measures into, refusing repeated measurement.

    The reference comparison groups terminal measurements by the logical
    qubits they discard and the classical bits they write. Each reference
    readout must have one qubit and one distinct destination.
    """
    measured: set[Any] = set()
    for instruction in circuit.data:
        if not isinstance(instruction.operation, Measure):
            continue
        for qubit in instruction.qubits:
            if qubit in measured:
                raise ValueError(
                    "cannot verify a circuit that measures qubit "
                    f"{circuit.find_bit(qubit).index} more than once"
                )
            measured.add(qubit)
    writes = _measurement_writes(circuit)
    for clbit, count in writes.items():
        if count > 1:
            raise ValueError(
                "cannot verify a circuit that writes classical bit "
                f"{circuit.find_bit(clbit).index} with more than one measurement"
            )
    return writes


def _acted_on_qubits(*circuits: QuantumCircuit) -> list[int]:
    """Indices of the qubits an instruction of any of ``circuits`` acts on.

    Barriers and delays leave the ideal state alone. The circuits share their
    qubits by index, as a merged circuit and the one it was split from do.
    """
    active: set[int] = set()
    for circuit in circuits:
        position = {qubit: index for index, qubit in enumerate(circuit.qubits)}
        for instruction in circuit.data:
            if not isinstance(instruction.operation, _STATE_NEUTRAL_OPERATIONS):
                active.update(position[qubit] for qubit in instruction.qubits)
    return sorted(active)


def _on_qubits(circuit: QuantumCircuit, qubits: Sequence[int]) -> QuantumCircuit:
    """``circuit`` on the given qubits alone, renumbered in order.

    Every other qubit must be idle. Barriers and delays are dropped. The
    classical bits are kept as they are, so two circuits restricted alike
    still share them.
    """
    out = QuantumCircuit(
        QuantumRegister(len(qubits), "q"), global_phase=circuit.global_phase
    )
    out.add_bits(circuit.clbits)
    renamed = {
        circuit.qubits[old]: out.qubits[new]
        for new, old in enumerate(qubits)
        if old < len(circuit.qubits)
    }
    for instruction in circuit.data:
        if isinstance(instruction.operation, _STATE_NEUTRAL_OPERATIONS):
            continue
        out.append(
            instruction.operation,
            [renamed[qubit] for qubit in instruction.qubits],
            instruction.clbits,
        )
    return out


def _random_product_state(n_qubits: int, seed: int) -> QuantumCircuit:
    """Prepare a generic product input state.

    Each qubit has at least 45 percent probability on either basis value.
    This keeps even the least likely basis state above the default fidelity
    tolerance at the simulation width limit. The phase and probability are
    sampled independently. Different circuits can still agree on this input.
    """
    if not _is_integral_index(seed):
        raise ValueError("seed must be an integer")
    rng = random.Random(int(seed))
    circuit = QuantumCircuit(QuantumRegister(n_qubits, "q"))
    for qubit in range(n_qubits):
        probability_one = rng.uniform(0.45, 0.55)
        circuit.ry(2 * math.asin(math.sqrt(probability_one)), qubit)
        circuit.rz(rng.uniform(0, math.tau), qubit)
    return circuit


def _outcome_slots(width: int, *circuits: QuantumCircuit) -> dict[Any, int]:
    """Give every classical bit any of ``circuits`` measures into an ancilla.

    The ancillas follow the ``width`` data qubits, in the order of the first
    circuit's classical bits, so the circuits being compared -- which share
    their classical bits -- assign every bit the same ancilla.
    """
    measured = {
        clbit
        for circuit in circuits
        for instruction in circuit.data
        if isinstance(instruction.operation, Measure)
        for clbit in instruction.clbits
    }
    order = [clbit for circuit in circuits for clbit in circuit.clbits]
    slots: dict[Any, int] = {}
    for clbit in order:
        if clbit in measured and clbit not in slots:
            slots[clbit] = width + len(slots)
    return slots


def _measurements_into_ancillas(
    circuit: QuantumCircuit, total: int, outcome_slots: Mapping[Any, int]
) -> QuantumCircuit:
    """Defer each readout by copying its outcome into a zeroed ancilla."""
    out = QuantumCircuit(QuantumRegister(total, "q"), global_phase=circuit.global_phase)
    position = {qubit: index for index, qubit in enumerate(circuit.qubits)}
    for instruction in circuit.data:
        operation = instruction.operation
        qubits = [position[qubit] for qubit in instruction.qubits]
        if isinstance(operation, Measure):
            out.cx(qubits[0], outcome_slots[instruction.clbits[0]])
            continue
        if unsupported := _unsupported_simulation_work(operation):
            _, name = unsupported
            raise ValueError(
                f"cannot verify a program containing {name}, "
                "which state-vector comparison cannot represent"
            )
        out.append(operation, [out.qubits[qubit] for qubit in qubits])
    return out


def _simulation_states(
    actual: QuantumCircuit, expected: QuantumCircuit
) -> tuple[Any, Any] | None:
    """Simulate both circuits, or report a failed floating-point evolution."""
    import numpy as np
    from qiskit.quantum_info import Statevector

    actual = _lower_for_statevector(actual)
    expected = _lower_for_statevector(expected)
    # Invalid scalar gates can make NumPy's state evolution signal an error
    # before the resulting amplitudes reach the normalization check.
    with np.errstate(over="raise", invalid="raise"):
        try:
            return Statevector(actual).data, Statevector(expected).data
        except FloatingPointError:
            return None


def _measurement_fidelity(
    actual: Any, expected: Any, *, n_data: int, measured_qubits: set[int]
) -> float:
    """Compare outcome probabilities and conditional unmeasured states."""
    import numpy as np

    if not measured_qubits:
        return _normalized_fidelity(
            float(abs(np.vdot(expected, actual))), actual, expected
        )

    rows = actual.size >> n_data
    shape = (rows,) + (2,) * n_data
    axes = tuple(range(n_data + 1))
    # Axis 0 is the classical outcome, and data-qubit axes are little endian.
    discarded = tuple(sorted(n_data - qubit for qubit in measured_qubits))
    retained = tuple(axis for axis in axes if axis not in discarded)
    # In the reference, each outcome fixes all discarded qubits to one basis
    # label. Summing over those labels picks out its unnormalized pure state
    # on the remaining data, with the norm encoding the outcome probability.
    expected_live = expected.reshape(shape).sum(axis=discarded)
    # For each outcome, project the actual state onto that reference live state
    # and take the norm over the discarded wires. This also applies when the
    # actual live state is mixed after those wires are traced out.
    projections = np.einsum(
        expected_live.conj(), retained, actual.reshape(shape), axes, (0, *discarded)
    )
    overlaps = np.linalg.norm(projections.reshape(rows, -1), axis=1)
    return _normalized_fidelity(float(np.sum(overlaps)), actual, expected)


def _normalized_fidelity(overlap: float, actual: Any, expected: Any) -> float:
    """Square an overlap for valid state vectors, compensating for rounding."""
    import numpy as np
    from qiskit.quantum_info import Statevector

    actual_norm_squared = float(np.vdot(actual, actual).real)
    expected_norm_squared = float(np.vdot(expected, expected).real)
    # Statevector.is_valid compares the amplitude norm with 1 using np.allclose.
    # Use the inner products needed for fidelity to avoid scanning both arrays again.
    norm_tolerance = Statevector.atol + Statevector.rtol
    if any(
        not (squared > 0 and abs(math.sqrt(squared) - 1.0) <= norm_tolerance)
        for squared in (actual_norm_squared, expected_norm_squared)
    ):
        return 0.0
    return overlap**2 / (actual_norm_squared * expected_norm_squared)


def _widen(circuit: QuantumCircuit, total: int) -> QuantumCircuit:
    """Return ``circuit`` padded with idle qubits up to ``total`` width."""
    current = len(circuit.qubits)
    if current == total:
        return circuit
    widened = QuantumCircuit(QuantumRegister(total, "q"))
    widened.compose(circuit, qubits=range(current), inplace=True)
    return widened
