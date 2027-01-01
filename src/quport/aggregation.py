# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Communication aggregation for mapped multi-QPU circuits.

A per-gate telegate compiler spends one EPR pair on every cross-QPU two-qubit
gate. That is wasteful: a single cat copy of a root qubit can serve *every*
later gate in which the root stays diagonal in the computational basis. This
module turns a mapped physical circuit into an ordered list of
:class:`RemoteBlock` objects, each of which is one entanglement transaction:

``cat``
    Distribute one EPR pair, build a cat copy of the root on the remote QPU,
    run every gate in the block against that copy, then disentangle. One e-bit,
    one comm port held on the remote QPU for the block's whole window.

``teleport``
    For gates no cat copy can serve -- ``swap``, ``ecr``, ``rxx`` and friends,
    whose operands are both non-diagonal, and operations on three or more
    qubits. The operand is teleported to the host QPU and back: two e-bits.
    QuPort does not merge consecutive teleports into one round trip, so each
    such gate is charged independently.

Where this sits
---------------
:mod:`quport.hypergraph` answers the same question *before* placement, as a
partitioning objective over logical qubits. This module answers it *after*
placement, on real physical qubits, and additionally respects the comm-port
budget: a QPU with ``P`` ports can host at most ``P`` cat copies at once, so a
plan that would exceed that evicts its least recently used copy and pays for a
fresh EPR pair when the evicted root is needed again.

With an unbounded port budget the two agree exactly whenever each cross-QPU
gate's root is forced -- whenever one operand is diagonal and the other is not,
as for every ``cx``, and so for every circuit compiled into QuPort's default
basis. ``tests/test_aggregation.py::test_unbounded_ports_match_hypergraph_ebits``
pins that down.

Symmetric gates (``cz``, ``cp``, ``crz``, ``rzz``) leave the root free to
choose, and there the two part company by construction: packets are built
without knowing the placement, so
:func:`~quport.hypergraph.build_distributable_packets` picks a root from the
gate sequence alone, while this module knows which QPU every operand sits on
and prefers a root whose cat copy already reaches the partner's QPU. Both are
deterministic upper bounds on the same optimum, and either can be the lower of
the two on a given circuit.

The resulting plan feeds :func:`quport.schedule.estimate_entanglement_schedule`,
which is where port hold times and link capacity turn into a makespan.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from qiskit import QuantumCircuit
from qiskit.circuit import BreakLoopOp, ContinueLoopOp

from quport._qiskit_compat import _is_inactive_control, _may_exit_control_scope
from quport._validation import _is_integral_index
from quport.architecture import MultiQPUArchitecture, _physical_count
from quport.entanglement import (
    _definition_diagonal_positions,
    diagonal_positions,
    is_directive,
)

__all__ = [
    "AggregationPlan",
    "BlockProtocol",
    "RemoteBlock",
    "aggregate_remote_operations",
]

BlockProtocol = Literal["cat", "teleport"]

#: E-bits consumed by one block of each protocol.
_EPR_PER_PROTOCOL: dict[str, int] = {"cat": 1, "teleport": 2}


def _uses_quantum_operands(operation: Any) -> bool:
    """Identify instructions that act on their quantum operands at runtime."""
    return not (
        is_directive(operation)
        or isinstance(operation, BreakLoopOp | ContinueLoopOp)
        or _is_inactive_control(operation)
    )


@dataclass(frozen=True)
class RemoteBlock:
    """One entanglement transaction between two QPUs.

    Attributes
    ----------
    protocol:
        ``"cat"`` for a shared cat copy, ``"teleport"`` for a round-trip move.
    root_phys:
        Physical qubit whose state is copied (``cat``) or moved (``teleport``).
    root_qpu:
        QPU that owns ``root_phys``.
    remote_qpu:
        QPU that hosts the cat copy, or receives the teleported qubit. This is
        the QPU whose comm port is occupied for the block's window.
    gate_indices:
        Instruction indices of the mapped circuit served by this block, in
        circuit order. Always non-empty.
    epr_pairs:
        EPR pairs consumed: one for ``cat``, two for ``teleport``.
    """

    protocol: BlockProtocol
    root_phys: int
    root_qpu: int
    remote_qpu: int
    gate_indices: tuple[int, ...]
    epr_pairs: int

    @property
    def start_index(self) -> int:
        """Instruction index at which the entanglement must be available."""
        return self.gate_indices[0]

    @property
    def end_index(self) -> int:
        """Instruction index after which the entanglement can be released."""
        return self.gate_indices[-1]

    def size(self) -> int:
        """Number of cross-QPU gates this block serves."""
        return len(self.gate_indices)

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-ready representation of this block."""
        return {
            "protocol": self.protocol,
            "root_phys": self.root_phys,
            "root_qpu": self.root_qpu,
            "remote_qpu": self.remote_qpu,
            "gate_indices": list(self.gate_indices),
            "start_index": self.start_index,
            "end_index": self.end_index,
            "epr_pairs": self.epr_pairs,
            "gates": self.size(),
        }


def _filter_unroutable_blocks(
    blocks: Sequence[RemoteBlock], can_route: Callable[[int, int], bool]
) -> Sequence[RemoteBlock]:
    """Remove each gate that cannot bring every operand to its host."""
    unavailable = {
        index
        for block in blocks
        if not can_route(block.root_qpu, block.remote_qpu)
        for index in block.gate_indices
    }
    if not unavailable:
        return blocks

    routed: list[RemoteBlock] = []
    for block in blocks:
        indices = tuple(
            index for index in block.gate_indices if index not in unavailable
        )
        if indices == block.gate_indices:
            routed.append(block)
        elif indices:
            routed.append(replace(block, gate_indices=indices))
    return tuple(routed)


@dataclass(frozen=True)
class AggregationPlan:
    """An ordered communication plan for a mapped circuit.

    Attributes
    ----------
    blocks:
        Blocks sorted by ``start_index``, then ``remote_qpu``, then the root's
        position among the operands of the block's first gate.
    remote_gates:
        Cross-QPU operations found in the circuit, whether or not they could be
        served (``unschedulable_gates`` counts the ones that could not).
    epr_pairs:
        EPR pairs the plan consumes.
    baseline_epr_pairs:
        EPR pairs an un-aggregated, one-transaction-per-gate compiler would
        consume on the same circuit. Aggregation can only lower this.
    unschedulable_gates:
        Cross-QPU gates that no protocol can serve, because a QPU the
        entanglement would have to use has no comm port free for it at all --
        for a wide operation, because the host cannot hold every foreign
        operand at once. Counted once per gate, whatever it would have cost.
    evictions:
        Times a live cat copy was released early to free a port. Each eviction
        costs one extra EPR pair if the same root is needed again.
    peak_cat_copies:
        Per QPU, the largest number of simultaneously live cat copies. By
        construction this never exceeds that QPU's port budget.
    """

    blocks: tuple[RemoteBlock, ...]
    remote_gates: int
    epr_pairs: int
    baseline_epr_pairs: int
    unschedulable_gates: int
    evictions: int
    peak_cat_copies: tuple[int, ...]

    @property
    def reduction(self) -> float:
        """Fraction of baseline EPR pairs saved by aggregation, in ``[0, 1]``."""
        if self.baseline_epr_pairs <= 0:
            return 0.0
        return (self.baseline_epr_pairs - self.epr_pairs) / self.baseline_epr_pairs

    def blocks_by_gate_index(self) -> dict[int, tuple[RemoteBlock, ...]]:
        """Map every served instruction index to the blocks that serve it.

        Cross-QPU two-qubit gates always map to exactly one block. An operation
        on three or more qubits maps to one teleport block per operand sitting
        off its host QPU, the blocks that gather it, so the value is a tuple.
        """
        out: dict[int, list[RemoteBlock]] = {}
        for block in self.blocks:
            for index in block.gate_indices:
                out.setdefault(index, []).append(block)
        return {index: tuple(blocks) for index, blocks in out.items()}

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-ready representation of the plan."""
        return {
            "remote_gates": self.remote_gates,
            "epr_pairs": self.epr_pairs,
            "baseline_epr_pairs": self.baseline_epr_pairs,
            "reduction": self.reduction,
            "unschedulable_gates": self.unschedulable_gates,
            "evictions": self.evictions,
            "peak_cat_copies": list(self.peak_cat_copies),
            "blocks": [block.to_dict() for block in self.blocks],
        }


def _require_plan_for(
    plan: AggregationPlan, mapped: QuantumCircuit, arch: MultiQPUArchitecture
) -> None:
    """Check that the supplied blocks can place their operations on one QPU.

    Gates with no blocks may remain unserved. Cat-copy semantics are checked
    separately.
    """
    if len(mapped.qubits) > arch.n_phys:
        raise ValueError("mapped circuit has more qubits than the architecture")
    if not isinstance(plan.blocks, Sequence) or isinstance(
        plan.blocks, (str, bytes, bytearray)
    ):
        raise ValueError("plan.blocks must be a sequence of RemoteBlock")

    width = len(mapped.qubits)
    n_qpus = arch.cfg.n_qpus
    qindex = {qubit: index for index, qubit in enumerate(mapped.qubits)}
    phys_to_qpu = [arch._validated_qpu_of_phys(index) for index in range(width)]
    placements: dict[int, dict[int, int]] = {}
    epr_pairs = 0
    for ordinal, block in enumerate(plan.blocks):
        where = f"plan block {ordinal}"
        if not isinstance(block, RemoteBlock):
            raise ValueError(f"{where} must be a RemoteBlock")
        if block.protocol not in ("cat", "teleport"):
            raise ValueError(f"{where} has unknown protocol {block.protocol!r}")
        expected_pairs = _EPR_PER_PROTOCOL[block.protocol]
        if type(block.epr_pairs) is not int or block.epr_pairs != expected_pairs:
            raise ValueError(f"{where} must consume {expected_pairs} EPR pairs")
        epr_pairs += expected_pairs

        indices = block.gate_indices
        if (
            not isinstance(indices, tuple)
            or not indices
            or any(type(index) is not int for index in indices)
            or any(b <= a for a, b in zip(indices, indices[1:]))
            or indices[0] < 0
            or indices[-1] >= len(mapped.data)
        ):
            raise ValueError(
                f"{where} must name a non-empty, increasing run of the circuit's "
                f"{len(mapped.data)} instructions"
            )
        if block.protocol == "teleport" and len(indices) != 1:
            raise ValueError(f"{where} must teleport its operand for one instruction")

        root = block.root_phys
        if type(root) is not int or not 0 <= root < width:
            raise ValueError(f"{where} roots a qubit the circuit does not have")
        if type(block.root_qpu) is not int or block.root_qpu != phys_to_qpu[root]:
            raise ValueError(f"{where} places its root on the wrong QPU")
        host = block.remote_qpu
        if type(host) is not int or not 0 <= host < n_qpus or host == block.root_qpu:
            raise ValueError(f"{where} names an invalid remote QPU")
        for index in indices:
            instruction = mapped.data[index]
            if _may_exit_control_scope(instruction.operation):
                raise ValueError(
                    f"{where} serves instruction {index}, which may exit the loop before cleanup"
                )
            operands = [qindex[qubit] for qubit in instruction.qubits]
            if (
                not _uses_quantum_operands(instruction.operation)
                or root not in operands
                or not any(phys_to_qpu[operand] == host for operand in operands)
            ):
                raise ValueError(
                    f"{where} serves instruction {index}, which is not a gate "
                    f"between its root and QPU {host}"
                )
            placement = placements.setdefault(index, {})
            if root in placement:
                raise ValueError(
                    f"{where} serves operand {root} of instruction {index} twice"
                )
            placement[root] = host

    for index, placement in placements.items():
        qpus = {
            placement.get(operand, phys_to_qpu[operand])
            for operand in (qindex[qubit] for qubit in mapped.data[index].qubits)
        }
        if len(qpus) != 1:
            raise ValueError(
                f"plan blocks do not gather instruction {index} on one QPU"
            )
    if type(plan.epr_pairs) is not int or plan.epr_pairs != epr_pairs:
        raise ValueError(
            f"plan.epr_pairs must equal the {epr_pairs} pairs its blocks consume"
        )


def _require_cat_copy_semantics(plan: AggregationPlan, mapped: QuantumCircuit) -> None:
    """Check that every live cat copy keeps tracking its root's basis label."""
    starts: dict[int, list[int]] = {}
    ends: dict[int, list[int]] = {}
    for block in plan.blocks:
        if block.protocol == "cat":
            starts.setdefault(block.start_index, []).append(block.root_phys)
            ends.setdefault(block.end_index, []).append(block.root_phys)
    if not starts:
        return

    qindex = {qubit: index for index, qubit in enumerate(mapped.qubits)}
    live: Counter[int] = Counter()
    for index, instruction in enumerate(mapped.data):
        live.update(starts.get(index, ()))
        operation = instruction.operation
        if live and _may_exit_control_scope(operation):
            raise ValueError(
                f"plan keeps a cat copy live across a possible loop exit at instruction {index}"
            )
        if live and _uses_quantum_operands(operation):
            roots = {
                position: qindex[qubit]
                for position, qubit in enumerate(instruction.qubits)
                if qindex[qubit] in live
            }
            if roots:
                diagonal = diagonal_positions(operation)
                if roots.keys() - diagonal:
                    # A supplied plan can use a diagonal custom gate that the
                    # automatic aggregator conservatively skipped.
                    diagonal |= _definition_diagonal_positions(operation)
                if missing := roots.keys() - diagonal:
                    root = roots[min(missing)]
                    raise ValueError(
                        f"plan keeps a cat copy of root {root} live at instruction "
                        f"{index} ({operation.name}), which is not diagonal on it"
                    )
        for root in ends.get(index, ()):
            live[root] -= 1
            if live[root] == 0:
                del live[root]


def _plan_port_shortfall(
    blocks: Sequence[RemoteBlock], ports: Sequence[int]
) -> str | None:
    """Describe the first port shortage while establishing or holding blocks.

    Establishments precede each instruction, and releases follow it. Both
    endpoints need an available port to establish the block. The host keeps
    its port until release. A single-instruction teleport can use the same
    source port for its outward and return trips.
    """
    starts: dict[int, list[RemoteBlock]] = {}
    ends: dict[int, list[RemoteBlock]] = {}
    for block in blocks:
        starts.setdefault(block.start_index, []).append(block)
        ends.setdefault(block.end_index, []).append(block)

    held = [0] * len(ports)
    for index in sorted(starts.keys() | ends.keys()):
        for block in starts.get(index, ()):
            for qpu, role in ((block.remote_qpu, "host"), (block.root_qpu, "root")):
                if held[qpu] >= ports[qpu]:
                    return (
                        f"instruction {index} needs a {role} port on QPU {qpu}, "
                        f"which has all {ports[qpu]} in use"
                    )
            held[block.remote_qpu] += 1
        for block in ends.get(index, ()):
            held[block.remote_qpu] -= 1
    return None


class _OpenBlock:
    """A cat block that is still accepting gates."""

    __slots__ = ("root_phys", "root_qpu", "remote_qpu", "gate_indices")

    def __init__(self, root_phys: int, root_qpu: int, remote_qpu: int) -> None:
        self.root_phys = root_phys
        self.root_qpu = root_qpu
        self.remote_qpu = remote_qpu
        self.gate_indices: list[int] = []

    def freeze(self) -> RemoteBlock:
        return RemoteBlock(
            protocol="cat",
            root_phys=self.root_phys,
            root_qpu=self.root_qpu,
            remote_qpu=self.remote_qpu,
            gate_indices=tuple(self.gate_indices),
            epr_pairs=_EPR_PER_PROTOCOL["cat"],
        )


def _validate_ports(
    ports_per_qpu: int | Sequence[int] | None,
    *,
    arch: MultiQPUArchitecture,
) -> list[int]:
    """Normalize the per-QPU comm-port budget to one non-negative int per QPU."""
    if ports_per_qpu is None:
        return arch._communication_port_counts()

    n_qpus = arch.cfg.n_qpus
    if _is_integral_index(ports_per_qpu):
        value = int(ports_per_qpu)
        if value < 0:
            raise ValueError("ports_per_qpu must be non-negative")
        return [value] * n_qpus

    if isinstance(ports_per_qpu, str | bytes | bytearray) or not isinstance(
        ports_per_qpu, Sequence
    ):
        raise ValueError("ports_per_qpu must be an integer or a sequence of integers")
    if _physical_count(ports_per_qpu) != n_qpus:
        raise ValueError("ports_per_qpu length must match n_qpus")

    out: list[int] = []
    for index, entry in enumerate(ports_per_qpu):
        if not _is_integral_index(entry):
            raise ValueError(f"ports_per_qpu[{index}] must be an integer")
        value = int(entry)
        if value < 0:
            raise ValueError(f"ports_per_qpu[{index}] must be non-negative")
        out.append(value)
    return out


def _validate_max_block_gates(max_block_gates: int | None) -> int | None:
    if max_block_gates is None:
        return None
    if not _is_integral_index(max_block_gates):
        raise ValueError("max_block_gates must be an integer")
    value = int(max_block_gates)
    if value <= 0:
        raise ValueError("max_block_gates must be positive")
    return value


def aggregate_remote_operations(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    *,
    ports_per_qpu: int | Sequence[int] | None = None,
    max_block_gates: int | None = None,
) -> AggregationPlan:
    """Aggregate a mapped circuit's cross-QPU gates into entanglement blocks.

    Parameters
    ----------
    mapped:
        A circuit whose qubit indices are physical indices of ``arch``.
    arch:
        The multi-QPU architecture that defines the physical-to-QPU mapping.
    ports_per_qpu:
        Comm ports available to host cat copies, either one budget for every QPU
        or one per QPU. Defaults to each QPU's available communication ports.
        Pass a large value to measure the port-unconstrained e-bit lower bound.
    max_block_gates:
        Optional cap on how many gates one block may serve. Useful for studying
        the trade-off between e-bit savings and how long a port stays pinned.

    Returns
    -------
    AggregationPlan

    Notes
    -----
    A block is closed as soon as its root qubit is touched non-diagonally,
    because at that instant the cat copy stops tracking the root. Barriers do
    not close blocks, and gates that are local to one QPU only close blocks
    whose root they disturb. A block closes immediately after its last gate
    allowed by ``max_block_gates`` so it cannot occupy a port it will never use.
    """
    if not isinstance(mapped, QuantumCircuit):
        raise ValueError("mapped must be a QuantumCircuit")
    if not isinstance(arch, MultiQPUArchitecture):
        raise ValueError("arch must be a MultiQPUArchitecture")

    n_qpus = arch.cfg.n_qpus
    ports = _validate_ports(ports_per_qpu, arch=arch)
    gate_cap = _validate_max_block_gates(max_block_gates)

    qindex = {qubit: index for index, qubit in enumerate(mapped.qubits)}
    phys_to_qpu = [
        arch._validated_qpu_of_phys(phys) for phys in range(len(mapped.qubits))
    ]

    finished: list[RemoteBlock] = []
    open_blocks: dict[tuple[int, int], _OpenBlock] = {}
    roots_index: dict[int, set[tuple[int, int]]] = {}
    qpu_index: list[set[tuple[int, int]]] = [set() for _ in range(n_qpus)]
    live_peak = [0] * n_qpus

    remote_gates = 0
    baseline = 0
    unschedulable = 0
    evictions = 0

    def close(key: tuple[int, int]) -> None:
        block = open_blocks.pop(key, None)
        if block is None:
            return
        roots = roots_index.get(key[0])
        if roots is not None:
            roots.discard(key)
            if not roots:
                del roots_index[key[0]]
        qpu_index[block.remote_qpu].discard(key)
        finished.append(block.freeze())

    def close_root(root: int) -> None:
        keys = roots_index.get(root)
        if not keys:
            return
        for key in sorted(keys):
            close(key)

    def evict_lru(remote_qpu: int) -> None:
        """Release the least recently used cat copy hosted on ``remote_qpu``."""
        keys = qpu_index[remote_qpu]
        if not keys:
            return
        victim = min(
            keys,
            key=lambda key: (open_blocks[key].gate_indices[-1], key[0]),
        )
        close(victim)

    def open_block(root_phys: int, root_qpu: int, remote_qpu: int) -> None:
        block = _OpenBlock(root_phys, root_qpu, remote_qpu)
        key = (root_phys, remote_qpu)
        open_blocks[key] = block
        roots_index.setdefault(root_phys, set()).add(key)
        qpu_index[remote_qpu].add(key)
        live = len(qpu_index[remote_qpu])
        if live > live_peak[remote_qpu]:
            live_peak[remote_qpu] = live

    def ensure_free_ports(qpu: int, count: int = 1) -> bool:
        """Free ``count`` comm ports on ``qpu``, evicting cat copies as needed.

        Returns False only when the QPU's port budget is smaller than ``count``,
        which makes the entanglement transaction impossible however it is
        scheduled. Each eviction releases exactly one live copy, so the loop
        terminates after at most one pass over the copies hosted here.
        """
        nonlocal evictions
        if ports[qpu] < count:
            return False
        while ports[qpu] - len(qpu_index[qpu]) < count:
            evict_lru(qpu)
            evictions += 1
        return True

    def teleport_feasible(root_qpu: int, host_qpu: int) -> bool:
        """Can a teleport round trip run at all between these two QPUs?

        Both ends need a port: the host to receive the teleported qubit, and the
        source to hold its half of the EPR pair while it is consumed.
        """
        return ports[host_qpu] > 0 and ports[root_qpu] > 0

    def emit_teleport(root_phys: int, root_qpu: int, host_qpu: int, index: int) -> None:
        """Record a teleport round trip, freeing the ports it occupies."""
        ensure_free_ports(host_qpu)
        ensure_free_ports(root_qpu)
        finished.append(
            RemoteBlock(
                protocol="teleport",
                root_phys=root_phys,
                root_qpu=root_qpu,
                remote_qpu=host_qpu,
                gate_indices=(index,),
                epr_pairs=_EPR_PER_PROTOCOL["teleport"],
            )
        )

    def placement_rank(
        position: int, qubits: list[int], qpus: list[int]
    ) -> tuple[int, int]:
        """Rank a candidate root: extend > open freely > force an eviction."""
        root = qubits[position]
        source = qpus[position]
        destination = qpus[1 - position]
        if ports[destination] <= 0 or ports[source] <= 0:
            return (4, root)
        key = (root, destination)
        if key in open_blocks:
            # Reusing a live copy needs neither a new EPR pair nor a new port.
            return (0, root)
        free = (len(qpu_index[destination]) < ports[destination]) + (
            len(qpu_index[source]) < ports[source]
        )
        # Rank 1 when neither end has to evict, 2 when one does, 3 when both do.
        return (3 - free, root)

    for index, instruction in enumerate(mapped.data):
        operation = instruction.operation
        exits_scope = _may_exit_control_scope(operation)
        if exits_scope:
            # Disentangle before the exit can skip the last gate in a block.
            for key in sorted(open_blocks):
                close(key)
        if not _uses_quantum_operands(operation):
            continue

        qubits = [qindex[qubit] for qubit in instruction.qubits]
        arity = len(qubits)
        if arity == 0:
            continue
        if exits_scope:
            if len({phys_to_qpu[qubit] for qubit in qubits}) > 1:
                # A loop exit could skip the return trip for a remote operand.
                remote_gates += 1
                unschedulable += 1
            continue

        diagonal = diagonal_positions(operation)

        if arity == 1:
            if 0 not in diagonal:
                close_root(qubits[0])
            continue

        qpus = [phys_to_qpu[qubit] for qubit in qubits]

        if arity > 2:
            # Only the operands it acts on non-diagonally lose their copies; a
            # teleport round trip carries a root's cat copies along.
            for position, qubit in enumerate(qubits):
                if position not in diagonal:
                    close_root(qubit)
            operands_per_qpu = Counter(qpus)
            if len(operands_per_qpu) == 1:
                continue
            remote_gates += 1
            # The host holds every foreign operand at once, and each source
            # needs one port to send it. Try the first operand's QPU first.
            host = None
            if all(ports[qpu] for qpu in operands_per_qpu):
                host = next(
                    (
                        qpu
                        for qpu, local_operands in operands_per_qpu.items()
                        if ports[qpu] >= arity - local_operands
                    ),
                    None,
                )
            if host is None:
                unschedulable += 1
                continue
            ensure_free_ports(host, arity - operands_per_qpu[host])
            for qubit, qpu in zip(qubits, qpus, strict=True):
                if qpu != host:
                    emit_teleport(qubit, qpu, host, index)
                    baseline += 2
            continue

        first, second = qubits
        qpu_first, qpu_second = qpus

        # Any operand this operation disturbs loses its cat copies, whether or
        # not the operation itself crosses QPUs.
        for position, qubit in ((0, first), (1, second)):
            if position not in diagonal:
                close_root(qubit)

        if qpu_first == qpu_second:
            continue

        remote_gates += 1
        candidates = [position for position in (0, 1) if position in diagonal]

        if not candidates:
            # Neither operand is diagonal: teleport the second operand to the
            # first operand's QPU and back.
            if teleport_feasible(qpu_second, qpu_first):
                emit_teleport(second, qpu_second, qpu_first, index)
                baseline += 2
            else:
                unschedulable += 1
            continue

        root_position = min(
            candidates, key=lambda position: placement_rank(position, qubits, qpus)
        )
        root_phys = qubits[root_position]
        root_qpu = qpus[root_position]
        remote_qpu = qpus[1 - root_position]

        if ports[remote_qpu] <= 0 or ports[root_qpu] <= 0:
            # No port anywhere can host this gate's entanglement.
            unschedulable += 1
            continue

        baseline += 1
        key = (root_phys, remote_qpu)
        if key not in open_blocks:
            # The copy pins a port on the remote QPU for the whole block; the
            # root's QPU needs one only while the entangler runs.
            ensure_free_ports(remote_qpu)
            ensure_free_ports(root_qpu)
            open_block(root_phys, root_qpu, remote_qpu)
        block = open_blocks[key]
        block.gate_indices.append(index)
        if gate_cap is not None and len(block.gate_indices) == gate_cap:
            close(key)

    for key in sorted(open_blocks):
        close(key)

    def operand_position(block: RemoteBlock) -> int:
        """Where the block's root stands among its first gate's operands."""
        operands = [qindex[qubit] for qubit in mapped.data[block.start_index].qubits]
        return operands.index(block.root_phys)

    # Blocks that open at one gate -- the teleports gathering a wide gate's
    # operands -- go in operand order, not by physical index: the schedule
    # serves them in plan order, and renumbering qubits inside a QPU must not
    # change which one takes a shared link first.
    finished.sort(
        key=lambda block: (
            block.start_index,
            block.remote_qpu,
            operand_position(block),
            block.root_phys,
        )
    )
    epr_pairs = sum(block.epr_pairs for block in finished)

    return AggregationPlan(
        blocks=tuple(finished),
        remote_gates=remote_gates,
        epr_pairs=epr_pairs,
        baseline_epr_pairs=baseline,
        unschedulable_gates=unschedulable,
        evictions=evictions,
        peak_cat_copies=tuple(live_peak),
    )
