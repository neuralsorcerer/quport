# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exact capacity-constrained partitioning, for measuring the heuristics.

QuPort's partitioners are heuristics, and a heuristic without a reference is a
number without a scale: "TPCCAP-SA reduced e-bits by 12%" says nothing about how
much was left on the table. This module solves the same partitioning problems
exactly, by branch and bound, on instances small enough for that to terminate --
which is enough to calibrate the heuristics and to catch a heuristic that
returns something *better* than the proved optimum, since one of the two would
then be wrong.

Both objectives QuPort optimises are supported:

``"cut"``
    Total weight of interactions crossing a QPU boundary -- the classical
    objective, and what :func:`quport.interaction.cut_weight` reports.

``"ebits"``
    The lambda-1 e-bit count of :mod:`quport.hypergraph`: EPR pairs consumed
    once gates are aggregated onto shared cat copies.

Search
------
Qubits are assigned one at a time in decreasing degree, so the bound bites
early. Three things keep the tree small:

*Canonical form.* Both objectives are invariant under relabelling QPUs, and the
capacity is uniform, so a partition and any permutation of its QPU labels cost
the same. Only restricted-growth assignments are explored -- a qubit may join a
QPU already in use, or open the lowest-numbered unused one -- which collapses
``n_qpus**n`` candidates to set partitions of at most ``n_qpus`` blocks.

*Monotone bounds.* Every cost counted from the qubits assigned so far can only
grow as more are assigned, so it is an admissible lower bound and a node whose
partial cost already reaches the incumbent can be cut.

*A seeded incumbent.* The search starts from the first-fit partition in search
order, so pruning has something to prune against from the first node.

None of the three is a heuristic shortcut: the result is the proved optimum
unless ``max_nodes`` is exhausted, which the return value reports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import ClassVar, Literal, Protocol

from quport._validation import _is_integral_index
from quport.hypergraph import PacketDecomposition, _ebit_cost_fast
from quport.interaction import WeightValue, _iter_validated_weights, cut_weight

__all__ = [
    "DEFAULT_MAX_NODES",
    "ExactPartition",
    "PartitionGap",
    "optimal_partition",
    "partition_gap",
]

Objective = Literal["cut", "ebits"]

#: Default ceiling on explored nodes, so a call cannot run unboundedly.
DEFAULT_MAX_NODES: int = 2_000_000


@dataclass(frozen=True)
class ExactPartition:
    """The best assignment found, and whether it was proved optimal.

    Attributes
    ----------
    part:
        Logical-qubit-to-QPU assignment, one entry per qubit.
    objective:
        Its cost under the chosen objective. An exhausted cut search reports
        infinity if its best feasible cut exceeds the floating-point range.
    proved_optimal:
        True when the search closed, i.e. every remaining branch was bounded
        away. False means ``max_nodes`` ran out first and ``objective`` is an
        upper bound on the optimum rather than the optimum.
    nodes:
        Nodes explored, useful for judging whether a larger budget would help.
    """

    part: tuple[int, ...]
    objective: float
    proved_optimal: bool
    nodes: int


@dataclass(frozen=True)
class PartitionGap:
    """How far a heuristic partition sits above the exact optimum.

    Attributes
    ----------
    heuristic:
        Cost of the supplied partition, displayed as infinity if its cut
        exceeds the floating-point range.
    optimal:
        The proved optimum, or the lowest cost among the supplied partition and
        the search results if the search ran out of nodes. A cut beyond the
        floating-point range is displayed as infinity.
    proved_optimal:
        Whether ``optimal`` is the proved optimum. When false the search ran out
        of nodes, so the true optimum may be lower and ``absolute`` is a
        *lower* bound on what the heuristic leaves behind. A supplied partition
        with zero cost also proves optimality because costs are nonnegative.

    The gap properties on results from :func:`partition_gap` round from the
    exact difference and ratio, independently of the two displayed costs.
    Directly constructed reports derive their gaps from the supplied costs.
    """

    heuristic: float
    optimal: float
    proved_optimal: bool
    _gaps: ClassVar[tuple[float, float] | None] = None

    @property
    def absolute(self) -> float:
        """Cost the heuristic leaves on the table."""
        if self._gaps is not None:
            return self._gaps[0]
        return self.heuristic - self.optimal

    @property
    def relative(self) -> float:
        """Excess as a fraction of the optimum.

        Zero when the heuristic is optimal, including when both costs are zero.
        Infinite when the optimum is zero and the heuristic is not: a partition
        that spends where nothing needed spending is not a small miss, and
        reporting it as a 0% gap would hide exactly the case this module exists
        to expose.
        """
        if self._gaps is not None:
            return self._gaps[1]
        if self.absolute == 0.0:
            return 0.0
        if self.optimal <= 0.0:
            return math.inf
        return self.absolute / self.optimal


class _IncrementalCost(Protocol):
    """A cost that can be extended one assignment at a time and rolled back.

    ``assign`` returns only the cost that the new assignment *settles*, so the
    running total counts nothing that a deeper assignment could take back. That
    is what makes the running total an admissible bound.
    """

    @property
    def units_per_weight(self) -> int:
        """Number of exact integer units in one unit of reported cost."""

    def assign(self, qubit: int, qpu: int) -> int:
        """Assign ``qubit`` to ``qpu`` and return the cost this adds."""

    def undo(self, qubit: int, qpu: int) -> None:
        """Reverse the most recent :meth:`assign` for ``qubit``."""


class _CutCost:
    """Weight of interactions already decided to cross a boundary."""

    __slots__ = ("_neighbours", "_assigned", "units_per_weight")

    def __init__(self, n: int, edges: Sequence[tuple[int, int, float]]) -> None:
        # Binary floats and integer weights have power-of-two denominators.
        # Scale them to common integer units so rounding cannot prune a
        # better assignment.
        ratios = [weight.as_integer_ratio() for _, _, weight in edges]
        self.units_per_weight = max(
            (denominator for _, denominator in ratios), default=1
        )
        neighbours: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        for (i, j, _), (numerator, denominator) in zip(edges, ratios, strict=True):
            units = numerator * (self.units_per_weight // denominator)
            neighbours[i].append((j, units))
            neighbours[j].append((i, units))
        self._neighbours = neighbours
        self._assigned = [-1] * n

    def assign(self, qubit: int, qpu: int) -> int:
        delta = 0
        assigned = self._assigned
        for other, weight in self._neighbours[qubit]:
            placed = assigned[other]
            if placed >= 0 and placed != qpu:
                delta += weight
        assigned[qubit] = qpu
        return delta

    def undo(self, qubit: int, qpu: int) -> None:
        self._assigned[qubit] = -1


class _EbitCost:
    """E-bits already forced by the qubits assigned so far.

    Each packet tracks, as a bitmask over QPUs, which QPUs its assigned partners
    occupy and which of those have already been charged. A packet whose root is
    still unassigned charges nothing, because which partners count as remote is
    not yet decided -- so the running total never over-counts, and because a
    charged QPU is never un-charged it can only rise. An unpackable gate's
    teleports follow the same rule: an operand's round trip is charged once it
    and the gate's host operand are both placed on different QPUs.
    """

    __slots__ = (
        "_roots_of",
        "_partner_in",
        "_hosted",
        "_guests_of",
        "_qpu_of",
        "_root_qpu",
        "_counted",
        "_partners",
        "_undo",
    )

    units_per_weight = 1

    def __init__(self, decomposition: PacketDecomposition) -> None:
        n = decomposition.n_qubits
        packets = decomposition.packets
        self._roots_of: list[list[int]] = [[] for _ in range(n)]
        self._partner_in: list[list[int]] = [[] for _ in range(n)]
        # An unpackable gate runs on the QPU of its first operand, and every
        # other operand off that QPU is teleported in and out. `_hosted[q]`
        # lists the guest operands of the gates qubit `q` hosts; `_guests_of[q]`
        # the hosts of the gates `q` is a guest in, once per gate.
        self._hosted: list[list[int]] = [[] for _ in range(n)]
        self._guests_of: list[list[int]] = [[] for _ in range(n)]

        for index, packet in enumerate(packets):
            self._roots_of[packet.root].append(index)
            for partner in packet.partners:
                self._partner_in[partner].append(index)
        for gate in decomposition.unpackable_gates:
            host = gate.qubits[0]
            for guest in gate.qubits[1:]:
                self._hosted[host].append(guest)
                self._guests_of[guest].append(host)

        self._qpu_of = [-1] * n
        self._root_qpu = [-1] * len(packets)
        self._counted = [0] * len(packets)
        self._partners = [0] * len(packets)
        # One saved-state frame per assigned qubit, popped on backtrack.
        self._undo: list[list[tuple[int, int, int, int]]] = []

    def assign(self, qubit: int, qpu: int) -> int:
        bit = 1 << qpu
        delta = 0
        packet_frame: list[tuple[int, int, int, int]] = []

        for index in self._roots_of[qubit]:
            packet_frame.append(
                (
                    index,
                    self._root_qpu[index],
                    self._counted[index],
                    self._partners[index],
                )
            )
            self._root_qpu[index] = qpu
            # Every QPU an assigned partner already occupies, other than the
            # root's own, is now settled as remote.
            counted = self._partners[index] & ~bit
            self._counted[index] = counted
            delta += counted.bit_count()

        for index in self._partner_in[qubit]:
            packet_frame.append(
                (
                    index,
                    self._root_qpu[index],
                    self._counted[index],
                    self._partners[index],
                )
            )
            self._partners[index] |= bit
            root = self._root_qpu[index]
            if root >= 0 and root != qpu and not self._counted[index] & bit:
                self._counted[index] |= bit
                delta += 1

        # A guest's round trip is settled once both it and its host are placed,
        # by whichever of the two comes second, so it is charged exactly once.
        qpu_of = self._qpu_of
        for guest in self._hosted[qubit]:
            placed = qpu_of[guest]
            if placed >= 0 and placed != qpu:
                delta += 2
        for host in self._guests_of[qubit]:
            placed = qpu_of[host]
            if placed >= 0 and placed != qpu:
                delta += 2
        qpu_of[qubit] = qpu

        self._undo.append(packet_frame)
        return delta

    def undo(self, qubit: int, qpu: int) -> None:
        packet_frame = self._undo.pop()
        for index, root, counted, partners in reversed(packet_frame):
            self._root_qpu[index] = root
            self._counted[index] = counted
            self._partners[index] = partners
        self._qpu_of[qubit] = -1


def _validate_positive_int(value: object, *, label: str) -> int:
    if not _is_integral_index(value):
        raise ValueError(f"{label} must be an integer")
    out = int(value)
    if out <= 0:
        raise ValueError(f"{label} must be positive")
    return out


def _validate_nonnegative_int(value: object, *, label: str) -> int:
    if not _is_integral_index(value):
        raise ValueError(f"{label} must be an integer")
    out = int(value)
    if out < 0:
        raise ValueError(f"{label} must be non-negative")
    return out


def _edge_list(
    weights: Mapping[tuple[int, int], WeightValue] | None, n: int
) -> list[tuple[int, int, float]]:
    """Normalize interaction weights exactly as :func:`cut_weight` does.

    Sharing the validator is what makes the exact cut objective and the reported
    cut weight the same function of the same inputs, rather than two readings
    that happen to agree on the cases someone tested.
    """
    if weights is None:
        return []
    return list(_iter_validated_weights(weights, n))


def _search_order(
    n: int,
    edges: Sequence[tuple[int, int, float]],
    decomposition: PacketDecomposition | None,
) -> list[int]:
    """Qubits in decreasing influence on the objective, ties by index.

    Any fixed order gives a correct search; a heavy-first order makes the bound
    bite sooner, which is what keeps the tree small. Degrees come from whichever
    structure the objective is actually costed from, so the e-bit objective is
    not left ordering by index when no interaction weights were supplied.
    """
    # The first-fit incumbent groups nearby positions in this order. An
    # edge smaller than a rounded degree's spacing can change that grouping.
    degree = [Fraction()] * n
    for i, j, weight in edges:
        exact_weight = Fraction(weight)
        degree[i] += exact_weight
        degree[j] += exact_weight

    if not edges and decomposition is not None:
        for packet in decomposition.packets:
            degree[packet.root] += len(packet.partners)
            for partner in packet.partners:
                degree[partner] += 1
        for gate in decomposition.unpackable_gates:
            span = len(gate.qubits) - 1
            for qubit in gate.qubits:
                degree[qubit] += span

    return sorted(range(n), key=lambda qubit: (-degree[qubit], qubit))


def _first_fit(order: Sequence[int], capacity: int) -> list[int]:
    """Fill QPUs in order, giving the search an incumbent to prune against.

    Feasible whenever ``len(order) <= n_qpus * capacity``, which the caller
    checks, and canonical by construction.
    """
    assignment = [0] * len(order)
    qpu = 0
    used = 0
    for qubit in order:
        if used == capacity:
            qpu += 1
            used = 0
        assignment[qubit] = qpu
        used += 1
    return assignment


def optimal_partition(
    n: int,
    n_qpus: int,
    capacity: int,
    *,
    objective: Objective = "cut",
    weights: Mapping[tuple[int, int], WeightValue] | None = None,
    packets: PacketDecomposition | None = None,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> ExactPartition:
    """Solve capacity-constrained partitioning exactly by branch and bound.

    Parameters
    ----------
    n:
        Number of logical qubits to place.
    n_qpus, capacity:
        QPU count and the uniform per-QPU capacity. Uniformity is what makes
        the QPU labels interchangeable and the canonical form valid.
    objective:
        ``"cut"`` minimises crossing interaction weight and needs ``weights``;
        ``"ebits"`` minimises the lambda-1 e-bit count and needs ``packets``.
    weights:
        Undirected interaction weights, as the partitioners take them. Also used
        for search ordering when minimising e-bits, where it is optional.
    packets:
        A :class:`~quport.hypergraph.PacketDecomposition` of the same circuit.
    max_nodes:
        Ceiling on explored nodes. If the search needs more nodes to close,
        ``proved_optimal`` is false and the result is the best feasible
        partition found within the budget.

    Returns
    -------
    ExactPartition

    Notes
    -----
    The tree is over set partitions of at most ``n_qpus`` blocks, so this is for
    calibration on small instances -- roughly a dozen qubits -- not for
    compiling. Use it to measure how much a heuristic leaves behind, then trust
    the heuristic at scale.
    """
    result, _ = _solve_partition(
        n,
        n_qpus,
        capacity,
        objective=objective,
        weights=weights,
        packets=packets,
        max_nodes=max_nodes,
    )
    return result


def _solve_partition(
    n: int,
    n_qpus: int,
    capacity: int,
    *,
    objective: Objective,
    weights: Mapping[tuple[int, int], WeightValue] | None,
    packets: PacketDecomposition | None,
    max_nodes: int,
    incumbent: list[int] | None = None,
) -> tuple[ExactPartition, tuple[Fraction, Fraction] | None]:
    """Solve the partition and retain exact incumbent and best costs for calibration."""
    n_value = _validate_nonnegative_int(n, label="n")
    n_qpus_value = _validate_positive_int(n_qpus, label="n_qpus")
    capacity_value = _validate_nonnegative_int(capacity, label="capacity")
    max_nodes_value = _validate_positive_int(max_nodes, label="max_nodes")

    if objective not in ("cut", "ebits"):
        raise ValueError("objective must be 'cut' or 'ebits'")
    if n_value > n_qpus_value * capacity_value:
        raise RuntimeError("Insufficient capacity")

    edges = _edge_list(weights, n_value)

    if objective == "cut":
        if weights is None:
            raise ValueError("objective 'cut' requires weights")
        cost: _IncrementalCost = _CutCost(n_value, edges)
    else:
        if packets is None:
            raise ValueError("objective 'ebits' requires packets")
        if not isinstance(packets, PacketDecomposition):
            raise ValueError("packets must be a PacketDecomposition")
        if packets.n_qubits != n_value:
            raise ValueError("packets must describe the same number of qubits as n")
        cost = _EbitCost(packets)

    if n_value == 0:
        result = ExactPartition(part=(), objective=0.0, proved_optimal=True, nodes=0)
        return result, (Fraction(), Fraction()) if incumbent is not None else None

    order = _search_order(n_value, edges, packets if objective == "ebits" else None)
    max_blocks = min(n_value, n_qpus_value)

    def score(candidate: list[int]) -> int:
        total = sum(cost.assign(qubit, candidate[qubit]) for qubit in order)
        for qubit in reversed(order):
            cost.undo(qubit, candidate[qubit])
        return total

    # First-fit and a supplied feasible assignment are available even if the
    # search runs out of nodes before reaching its first complete placement.
    best_part = _first_fit(order, capacity_value)
    best_cost = score(best_part)
    incumbent_cost = None
    if incumbent is not None:
        incumbent_cost = score(incumbent)
        if incumbent_cost < best_cost:
            best_part, best_cost = incumbent, incumbent_cost

    assignment = [0] * n_value
    loads = [0] * max_blocks
    nodes = 0
    exhausted = False

    # Each frame holds the next QPU candidates and the cost of arriving at
    # that depth. An explicit stack lets the node budget bound deep searches
    # without also depending on Python's recursion limit.
    stack = [(iter(range(1)), 0, 0)]
    # Both objectives are nonnegative, so a zero incumbent closes the proof.
    while stack and best_cost > 0:
        depth = len(stack) - 1
        candidates, running, blocks_used = stack[-1]
        # A descendant may have improved the incumbent enough to bound every
        # remaining child of this frame without another node visit.
        qpu = next(candidates, None) if running < best_cost else None
        if qpu is None:
            stack.pop()
            if depth:
                previous = order[depth - 1]
                previous_qpu = assignment[previous]
                loads[previous_qpu] -= 1
                cost.undo(previous, previous_qpu)
            continue
        if loads[qpu] >= capacity_value:
            continue

        # A search needing exactly the budget can still close its proof.
        if nodes >= max_nodes_value:
            exhausted = True
            break
        nodes += 1
        qubit = order[depth]
        total = running + cost.assign(qubit, qpu)
        if total >= best_cost:
            cost.undo(qubit, qpu)
            continue

        assignment[qubit] = qpu
        if depth == n_value - 1:
            best_cost = total
            best_part = list(assignment)
            cost.undo(qubit, qpu)
            continue

        loads[qpu] += 1
        next_blocks_used = max(blocks_used, qpu + 1)
        # Existing blocks and the first unused one cover every relabelling.
        limit = min(next_blocks_used + 1, max_blocks)
        stack.append((iter(range(limit)), total, next_blocks_used))

    if objective == "cut":
        assert weights is not None
        if exhausted or incumbent is not None:
            # Gap calculations retain the exact costs, so they can still
            # compare two cuts that both display as infinity.
            try:
                reported = best_cost / cost.units_per_weight
            except OverflowError:
                reported = math.inf
        else:
            reported = cut_weight(weights, best_part)
    else:
        assert packets is not None
        reported = float(_ebit_cost_fast(packets, best_part, max_blocks))

    result = ExactPartition(
        part=tuple(best_part),
        objective=reported,
        proved_optimal=not exhausted,
        nodes=nodes,
    )
    if incumbent_cost is None:
        return result, None
    return result, (
        Fraction(incumbent_cost, cost.units_per_weight),
        Fraction(best_cost, cost.units_per_weight),
    )


def _validate_feasible(part: Sequence[int], n_qpus: int, capacity: int) -> list[int]:
    """Check a heuristic partition against the same constraints the search obeys.

    Without this an infeasible input -- an overfull QPU, an out-of-range label --
    could score below the optimum and be reported as a heuristic that beat the
    proved optimum, when the real fault is that it solved a different problem.
    """
    if isinstance(part, str | bytes | bytearray):
        raise ValueError("part must be a sequence of integer QPU indices")
    assignments: list[int] = []
    loads: dict[int, int] = {}
    for index, label in enumerate(part):
        if not _is_integral_index(label):
            raise ValueError(f"part[{index}] must be an integer QPU index")
        qpu = int(label)
        if qpu < 0 or qpu >= n_qpus:
            raise ValueError(f"part[{index}] is outside the valid QPU range")
        loads[qpu] = loads.get(qpu, 0) + 1
        if loads[qpu] > capacity:
            raise ValueError(f"part places more than {capacity} qubits on QPU {qpu}")
        assignments.append(qpu)
    return assignments


def _round_cost(value: Fraction) -> float:
    """Round a nonnegative exact value, displaying overflow as infinity."""
    try:
        return float(value)
    except OverflowError:
        return math.inf


def partition_gap(
    part: Sequence[int],
    n_qpus: int,
    capacity: int,
    *,
    objective: Objective = "cut",
    weights: Mapping[tuple[int, int], WeightValue] | None = None,
    packets: PacketDecomposition | None = None,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> PartitionGap:
    """Score a heuristic partition against the exact optimum.

    The supplied feasible placement also gives the search an initial bound.

    Raises
    ------
    ValueError
        If ``part`` is infeasible for ``n_qpus`` and ``capacity``, or if it
        scores *below* the proved optimum -- which means one of the two is
        wrong, and is worth failing loudly over rather than reporting as a
        negative gap.
    """
    from quport.hypergraph import ebit_cost

    n_qpus_value = _validate_positive_int(n_qpus, label="n_qpus")
    capacity_value = _validate_nonnegative_int(capacity, label="capacity")
    assignments = _validate_feasible(part, n_qpus_value, capacity_value)
    # Both objectives are invariant under renumbering QPUs. Compact occupied
    # labels before scoring or using this placement to bound the search.
    labels: dict[int, int] = {}
    compact = [labels.setdefault(qpu, len(labels)) for qpu in assignments]

    exact, exact_costs = _solve_partition(
        len(assignments),
        n_qpus_value,
        capacity_value,
        objective=objective,
        weights=weights,
        packets=packets,
        max_nodes=max_nodes,
        incumbent=compact,
    )
    assert exact_costs is not None
    heuristic_cost, optimal_cost = exact_costs

    if objective == "cut":
        heuristic = _round_cost(heuristic_cost)
    else:
        assert packets is not None
        heuristic = float(ebit_cost(packets, compact, max(1, len(labels))))

    if exact.proved_optimal and (
        heuristic_cost < optimal_cost or heuristic < exact.objective
    ):
        raise ValueError(
            f"heuristic cost {heuristic} beats the proved optimum "
            f"{exact.objective}; one of the two is wrong"
        )

    gap = PartitionGap(
        heuristic=heuristic,
        optimal=min(exact.objective, heuristic),
        proved_optimal=exact.proved_optimal,
    )
    excess = heuristic_cost - min(heuristic_cost, optimal_cost)
    relative = 0.0
    if excess:
        if optimal_cost == 0:
            relative = math.inf
        else:
            relative = _round_cost(excess / optimal_cost)
    object.__setattr__(gap, "_gaps", (_round_cost(excess), relative))
    return gap
