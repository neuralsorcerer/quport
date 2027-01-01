# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from inspect import getattr_static
from itertools import combinations
from mmap import mmap
from sys import float_info
from typing import Literal, SupportsFloat, SupportsIndex, TypeVar, cast

import numpy as np

# The unvalidated e-bit evaluator is used deliberately: the public
# `ebit_objective` re-validates the partition and distance table on every call,
# which the annealing loop invokes thousands of times per run. Inputs are
# validated once at the public partitioner boundary instead.
from quport._validation import (
    _coerce_binary_weight,
    _decimal_work_context,
    _is_integral_index,
    _is_negative_number,
    _precise_unit_endpoint,
    _sum_finite_weights,
    is_boolean,
)
from quport.hypergraph import PacketDecomposition, _ebit_objective_fast
from quport.interaction import _iter_validated_weights, cut_weight
from quport.network import (
    UNREACHABLE_DISTANCE,
    QpuEdge,
    QpuShortestPaths,
    RoutingTables,
    _as_nonstring_sequence,
    _route_exact_link_pairs,
    _validate_square_rows,
    accumulate_boundary_counts,
    accumulate_traffic,
    compute_boundary_counts,
    compute_traffic_matrix,
    congestion_metrics,
    prepare_routing_tables,
    route_link_loads,
    route_prepared_link_loads,
)

#: Which demand the congestion term routes. ``"gates"`` counts one transaction
#: per cut two-qubit gate; ``"ebits"`` counts one per EPR pair actually
#: consumed after aggregation, which needs a packet decomposition.
CongestionSource = Literal["gates", "ebits"]
_Weight = TypeVar("_Weight", int, float)
_RecoveryRank = tuple[bool, int, float | Fraction]


def _partition_integer(value: object, *, label: str, positive: bool = False) -> int:
    """Normalize integer inputs before doing capacity arithmetic or indexing."""
    if not _is_integral_index(value):
        raise ValueError(f"{label} must be an integer")
    out = int(value)
    if positive and out <= 0:
        raise ValueError(f"{label} must be positive")
    if out < 0:
        raise ValueError(f"{label} must be non-negative")
    return out


def _validate_and_normalize_partition_inputs(
    n: int,
    weights: Mapping[tuple[int, int], float],
    n_qpus: int,
    capacity: int,
) -> tuple[int, int, int, tuple[tuple[int, int, float], ...]]:
    """Return normalized sizes and every positive, non-loop edge contribution.

    Distinct supplied keys can refer to the same logical edge once their
    indices are normalized. Keep all contributions for exact scoring.
    """
    n = _partition_integer(n, label="n")
    n_qpus = _partition_integer(n_qpus, label="n_qpus", positive=True)
    capacity = _partition_integer(capacity, label="capacity")
    if n > n_qpus * capacity:
        raise RuntimeError("Insufficient capacity")
    if n == 0:
        if not isinstance(weights, Mapping):
            raise ValueError("weights must be a mapping of 2-tuples to numeric values")
        if weights:
            raise ValueError("weights must be empty when n == 0")
        return n, n_qpus, capacity, ()

    return n, n_qpus, capacity, tuple(_iter_validated_weights(weights, n))


def _build_weighted_adjacency(
    n: int,
    edges: Iterable[tuple[int, int, _Weight]],
) -> list[list[tuple[int, _Weight]]]:
    """Build symmetric adjacency lists of valid edge contributions."""
    nbrs: list[list[tuple[int, _Weight]]] = [[] for _ in range(n)]
    for i, j, w in edges:
        nbrs[i].append((j, w))
        nbrs[j].append((i, w))
    return nbrs


def _coerce_finite_number(value: object, *, label: str) -> int | float:
    """Normalize a runtime parameter without rounding a supplied integer."""
    if is_boolean(value):
        raise ValueError(f"{label} must be numeric, not boolean")
    try:
        out = _coerce_binary_weight(cast(SupportsFloat | SupportsIndex | str, value))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be numeric") from None
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite")
    return out


def _validate_seed(seed: object) -> int | None:
    """Return ``seed`` as an integer, NumPy's included, or None.

    ``random.Random`` takes ``True`` as seed 1 and refuses a NumPy integer;
    neither is what a caller means, so both are settled here, as
    :func:`quport.temporal.optimize_temporal_partition` settles them.
    """
    if seed is not None and not _is_integral_index(seed):
        raise ValueError("seed must be an integer or None")
    return None if seed is None else int(seed)


def _seeded_rng(seed: object) -> random.Random:
    """A generator for ``seed``, validated by :func:`_validate_seed`."""
    return random.Random(_validate_seed(seed))


def _validate_positive_float(value: object, *, label: str) -> float:
    """Return a finite float that is strictly greater than zero."""
    out = float(_coerce_finite_number(value, label=label))
    if out <= 0.0:
        raise ValueError(f"{label} must be positive")
    return out


def _validate_nonnegative_coefficient(value: object, *, label: str) -> int | float:
    """Return a finite nonnegative coefficient with exact integer precision."""
    out = _coerce_finite_number(value, label=label)
    if _is_negative_number(value, out):
        raise ValueError(f"{label} must be non-negative")
    return out


def _validate_probability(value: object, *, label: str) -> float:
    """Return a finite probability in the closed interval [0, 1]."""
    out = float(_coerce_finite_number(value, label=label))
    if _is_negative_number(value, out) or _precise_unit_endpoint(value, out) > 1:
        raise ValueError(f"{label} must be within [0, 1]")
    return out


def _validate_sa_parameters(
    *,
    steps: int,
    temp0: float,
    temp_end: float,
    p_swap: float,
) -> tuple[int, float, float, float]:
    """Validate and normalize simulated-annealing controls for TPCCAP-SA."""
    return (
        _partition_integer(steps, label="steps"),
        _validate_positive_float(temp0, label="temp0"),
        _validate_positive_float(temp_end, label="temp_end"),
        _validate_probability(p_swap, label="p_swap"),
    )


def _validate_tpccap_parameters(
    *,
    comm_ports_per_qpu: int,
    max_passes: int,
    max_candidate_qpus: int,
) -> tuple[int, int, int]:
    """Validate and normalize TPCCAP control parameters."""
    return (
        _partition_integer(comm_ports_per_qpu, label="comm_ports_per_qpu"),
        _partition_integer(max_passes, label="max_passes"),
        _partition_integer(
            max_candidate_qpus, label="max_candidate_qpus", positive=True
        ),
    )


def _validate_tpccap_objective_parameters(
    *,
    w_dist: float,
    w_port: float,
    w_cong: float,
    congestion_routing: Literal["single_path", "ecmp"],
) -> tuple[float, float, float]:
    """Validate and normalize TPCCAP objective/routing parameters."""
    if congestion_routing not in ("single_path", "ecmp"):
        raise ValueError("congestion_routing must be 'single_path' or 'ecmp'")

    return (
        _validate_nonnegative_coefficient(w_dist, label="w_dist"),
        _validate_nonnegative_coefficient(w_port, label="w_port"),
        _validate_nonnegative_coefficient(w_cong, label="w_cong"),
    )


def _validate_packets(
    packets: PacketDecomposition | None, *, n: int
) -> PacketDecomposition | None:
    """Validate that a packet decomposition matches the partitioning instance."""
    if packets is None:
        return None
    if not isinstance(packets, PacketDecomposition):
        raise ValueError("packets must be a PacketDecomposition")
    if packets.n_qubits != n:
        raise ValueError("packets must describe the same number of logical qubits as n")
    return packets


def _validate_congestion_source(
    congestion_source: object, *, packets: PacketDecomposition | None
) -> CongestionSource:
    """Validate the congestion demand model against the inputs it needs."""
    if congestion_source not in ("gates", "ebits"):
        raise ValueError("congestion_source must be 'gates' or 'ebits'")
    if congestion_source == "ebits" and packets is None:
        raise ValueError("congestion_source 'ebits' requires packets")
    return cast(CongestionSource, congestion_source)


def _validate_alpha_balance(alpha_balance: float) -> float:
    """Validate and normalize the greedy balance coefficient."""
    return _validate_nonnegative_coefficient(alpha_balance, label="alpha_balance")


class DSU:
    """Disjoint Set Union (Union-Find) with size tracking."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        return self.union_roots(ra, rb)

    def union_roots(self, ra: int, rb: int) -> bool:
        """Union by precomputed roots (avoids duplicate find operations)."""
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True

    def components(self) -> dict[int, list[int]]:
        comps: dict[int, list[int]] = {}
        for i in range(len(self.parent)):
            r = self.find(i)
            comps.setdefault(r, []).append(i)
        return comps


def heavy_edge_clustering_partition(
    n: int, weights: Mapping[tuple[int, int], float], n_qpus: int, capacity: int
) -> list[int]:
    """Baseline partitioner: heavy-edge clustering + first-fit decreasing bin packing.

    Parameters
    ----------
    weights:
        Logical interaction weights keyed by undirected qubit pairs. Values must
        be finite, non-boolean numerics and are treated as non-negative edge
        strengths.
    """
    n, n_qpus, capacity, edges = _validate_and_normalize_partition_inputs(
        n=n,
        weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
    )
    if n == 0:
        return []

    # Fast path: when one QPU can host everything, first-fit deterministically
    # places all qubits on QPU 0.
    if capacity >= n:
        return [0] * n

    # Fast path: when every logical qubit must remain a singleton cluster
    # (unit capacity) or edges cannot induce merges (empty normalized edge set),
    # first-fit placement is deterministic and equivalent to i // capacity.
    if capacity == 1 or not edges:
        return [i // capacity for i in range(n)]

    dsu = DSU(n)
    find = dsu.find
    size = dsu.size
    union_roots = dsu.union_roots

    _, weighted_edges = _distance_weight_units(edges)
    strengths: dict[tuple[int, int], int] = {}
    for u, v, units in weighted_edges:
        edge = (u, v) if u < v else (v, u)
        strengths[edge] = strengths.get(edge, 0) + units

    # Deterministic tie-breaks by edge endpoints avoid dependence on mapping
    # insertion order when multiple edges have equal weights.
    for u, v in sorted(strengths, key=lambda edge: (-strengths[edge], edge)):
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        if size[ru] + size[rv] <= capacity:
            union_roots(ru, rv)

    clusters = list(dsu.components().values())
    clusters.sort(key=len, reverse=True)

    part = [-1] * n
    # First-fit opens the lowest unused QPU, so n logical qubits can never
    # reach a label at or above n, even when some clusters are split.
    available_qpus = min(n_qpus, n)
    load = [0] * available_qpus

    for cluster in clusters:
        placed = False
        for q in range(available_qpus):
            if load[q] + len(cluster) <= capacity:
                for x in cluster:
                    part[x] = q
                load[q] += len(cluster)
                placed = True
                break
        if not placed:
            # Place individually
            q_cursor = 0
            for x in cluster:
                while q_cursor < available_qpus and load[q_cursor] >= capacity:
                    q_cursor += 1
                if q_cursor >= available_qpus:
                    raise RuntimeError("Insufficient capacity")
                part[x] = q_cursor
                load[q_cursor] += 1

    return part


@dataclass
class PartitionResult:
    part: list[int]
    cut: float
    loads: list[int]


def _balanced_greedy_partition_from_normalized(
    n: int,
    edges: Sequence[tuple[int, int, float]],
    n_qpus: int,
    capacity: int,
    seed: int | None,
    alpha_balance: float,
) -> tuple[list[int], list[int]]:
    """Balanced greedy partitioning core with pre-normalized weights."""
    if n == 0:
        return [], [0] * n_qpus

    weight_scale, weighted_edges = _distance_weight_units(edges)
    neighbors = _build_weighted_adjacency(n, weighted_edges)
    degrees = [sum(weight for _, weight in row) for row in neighbors]
    order = list(range(n))
    order.sort(key=degrees.__getitem__, reverse=True)

    part = [-1] * n
    loads = [0] * n_qpus
    # Keep the exact affinity and the load fraction on one integer scale.
    alpha_numerator, alpha_denominator = alpha_balance.as_integer_ratio()
    affinity_multiplier = capacity * alpha_denominator
    load_penalty = alpha_numerator * weight_scale

    for v in order:
        best_q = None
        best_score = None

        for q in range(n_qpus):
            if loads[q] >= capacity:
                continue

            intra = 0
            for u, w in neighbors[v]:
                if part[u] == q:
                    intra += w

            score = intra * affinity_multiplier - loads[q] * load_penalty

            if best_score is None or score > best_score:
                best_score = score
                best_q = q
            elif score == best_score and best_q is not None:
                if loads[q] < loads[best_q]:
                    best_q = q

        if best_q is None:
            raise RuntimeError("No capacity to place qubit")

        part[v] = best_q
        loads[best_q] += 1

    return _refine_local_moves_with_units(
        part=part,
        loads=loads,
        exact_nbrs=neighbors,
        capacity=capacity,
        max_passes=8,
        rng=_seeded_rng(seed),
    )


def balanced_greedy_partition(
    n: int,
    weights: Mapping[tuple[int, int], float],
    n_qpus: int,
    capacity: int,
    seed: int | None = None,
    alpha_balance: float = 0.25,
) -> PartitionResult:
    """Research-grade heuristic multi-way partitioner.

    Objective (informal):
    - maximize intra-QPU interaction weight (equivalently minimize cut weight),
      while respecting per-QPU capacity

    Approach:
    1) Order qubits by weighted degree
    2) Greedily assign each qubit to the QPU that maximizes:
         score = (sum of weights to already-placed qubits in that QPU)
                 - alpha_balance * load_fraction
    3) Local refinement with greedy moves to reduce cut weight.

    If the cut exceeds the floating-point range, try placing everything on
    one QPU when it fits. Otherwise try successive swaps, using an improving
    move into spare capacity when swaps stall.

    This has no external deps (unlike METIS) but is strong enough for research baselines.
    """
    n, n_qpus, capacity, edges = _validate_and_normalize_partition_inputs(
        n=n,
        weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
    )
    alpha = _validate_alpha_balance(alpha_balance)
    part, loads = _balanced_greedy_partition_from_normalized(
        n=n,
        edges=edges,
        n_qpus=n_qpus,
        capacity=capacity,
        seed=_validate_seed(seed),
        alpha_balance=alpha,
    )
    try:
        cut = cut_weight(weights, part)
    except ValueError:
        if _reportable_cut_weight(weights, part) is not None:
            raise
        if n <= capacity:
            qpu = part[0]
            part = [qpu] * n
            loads = [n if label == qpu else 0 for label in range(n_qpus)]
        elif capacity > 1:
            _recover_reportable_cut(part, loads, edges, capacity)
        cut = cut_weight(weights, part)
    return PartitionResult(part=part, cut=cut, loads=loads)


def _recover_reportable_cut(
    part: list[int],
    loads: list[int],
    weighted_edges: Sequence[tuple[int, int, float]],
    capacity: int,
) -> None:
    """Try capacity-preserving exchanges and moves while the cut overflows."""
    scale, edges = _distance_weight_units(weighted_edges)
    neighbors = _build_weighted_adjacency(len(part), edges)

    def cut_change(
        node: int, source: int, target: int, exchanged: int | None = None
    ) -> int:
        # The edge between the exchanged vertices remains a cut edge.
        return sum(
            units * ((part[other] == source) - (part[other] == target))
            for other, units in neighbors[node]
            if other != exchanged
        )

    current = sum(units for i, j, units in edges if part[i] != part[j])
    for _ in range(8):
        best = current
        swap = None
        for first, second in combinations(range(len(part)), 2):
            a, b = part[first], part[second]
            if a == b:
                continue
            trial = current + cut_change(first, a, b, second)
            trial += cut_change(second, b, a, first)
            if trial < best:
                best, swap = trial, (first, second)
        if swap is not None:
            first, second = swap
            part[first], part[second] = part[second], part[first]
        else:
            move = None
            destinations = [q for q, load in enumerate(loads) if load < capacity]
            for node, source in enumerate(part):
                for target in destinations:
                    if target == source:
                        continue
                    trial = current + cut_change(node, source, target)
                    if trial < best:
                        best, move = trial, (node, source, target)
            if move is None:
                break
            node, source, target = move
            part[node] = target
            loads[source] -= 1
            loads[target] += 1
        current = best
        if math.isfinite(_round_nonnegative_ratio(current, scale)):
            break


def refine_local_moves(
    part: list[int],
    loads: list[int],
    nbrs: list[list[tuple[int, float]]],
    capacity: int,
    max_passes: int = 8,
    seed: int | None = None,
) -> tuple[list[int], list[int]]:
    """Greedily relocate vertices when their cut decreases.

    Each listed arc contributes to the cut when its endpoints lie on different
    QPUs. Weights are finite real numbers and may be negative. Each weight
    affects moves of either endpoint. Self-loops contribute no affinity. The
    starting placement must fit and agree with its QPU loads.
    The pass budget is a nonnegative integer, and zero keeps the placement.
    For a shared list or overlapping NumPy views, the placement receives the
    refined assignments and the returned QPU loads use a separate list. Arrays
    backed by independent memory mappings are treated as potentially overlapping.
    Read-only arrays, arrays with overlapping elements, and results exceeding
    a NumPy integer dtype use separate lists for both outputs.
    """
    rng = _seeded_rng(seed)
    capacity = _partition_integer(capacity, label="capacity")
    max_passes = _partition_integer(max_passes, label="max_passes")
    n = len(part)
    n_qpus = len(loads)
    initial_counts = [0] * n_qpus
    for index, label in enumerate(part):
        qpu = _partition_integer(label, label=f"part[{index}]")
        if qpu >= n_qpus:
            raise ValueError(f"part[{index}] is outside the valid QPU range")
        initial_counts[qpu] += 1
    if initial_counts != [
        _partition_integer(load, label=f"loads[{qpu}]")
        for qpu, load in enumerate(loads)
    ]:
        raise ValueError("loads do not match the starting partition")
    if any(load > capacity for load in initial_counts):
        raise ValueError("part exceeds capacity")

    weighted_edges: list[tuple[int, int, float]] = []
    for vertex, neighbors in enumerate(nbrs):
        for neighbor, weight in neighbors:
            other = _partition_integer(neighbor, label="neighbor")
            if vertex >= n or other >= n:
                raise ValueError("nbrs contains an out-of-range logical index")
            value = _coerce_finite_number(weight, label="neighbor weight")
            if vertex != other:
                weighted_edges.append((vertex, other, value))
    _, edges = _distance_weight_units(weighted_edges)
    exact_nbrs = _build_weighted_adjacency(n, edges)
    shared = part is loads or _refinement_arrays_share_storage(part, loads)
    part_limit = _refinement_dtype_limit(part)
    load_limit = None if shared else _refinement_dtype_limit(loads)
    detach = _refinement_needs_output_copy(part) or _refinement_needs_output_copy(loads)
    stage = max_passes > 0 and (
        detach
        or (part_limit is not None and n_qpus - 1 > part_limit)
        or (load_limit is not None and min(capacity, n) > load_limit)
    )
    working_loads = initial_counts if shared or stage else loads
    refined, counts = _refine_local_moves_with_units(
        list(part) if stage else part,
        working_loads,
        exact_nbrs,
        capacity,
        max_passes,
        rng,
    )
    if not stage:
        return refined, counts
    if (
        detach
        or (part_limit is not None and max(map(int, refined), default=0) > part_limit)
        or (load_limit is not None and max(counts, default=0) > load_limit)
    ):
        return refined, counts

    part[:] = refined
    if not shared:
        loads[:] = counts
        counts = loads
    return part, counts


def _refinement_arrays_share_storage(part: object, loads: object) -> bool:
    """Check for overlapping virtual memory or potentially shared mapped bytes."""
    if not isinstance(part, np.ndarray) or not isinstance(loads, np.ndarray):
        return False
    if np.shares_memory(part, loads):
        return True
    part_mapping = _refinement_memory_mapping(part)
    loads_mapping = _refinement_memory_mapping(loads)
    # Distinct mappings can alias the same file bytes at different addresses.
    return (
        part_mapping is not None
        and loads_mapping is not None
        and part_mapping is not loads_mapping
    )


def _refinement_memory_mapping(values: object) -> mmap | None:
    """Find the memory mapping behind an array or buffer view."""
    seen: set[int] = set()
    while values is not None and id(values) not in seen:
        if isinstance(values, mmap):
            return values
        seen.add(id(values))
        if isinstance(values, np.ndarray):
            values = values.base
        elif isinstance(values, memoryview):
            values = values.obj
        else:
            # NumPy stride views may keep a plain owner with a base link.
            values = getattr_static(values, "base", None)
    return None


def _refinement_dtype_limit(values: object) -> int | None:
    """Return the largest index that a fixed-width integer array can hold."""
    if isinstance(values, np.ndarray) and values.dtype.kind in "iu":
        return int(np.iinfo(values.dtype).max)
    return None


def _refinement_needs_output_copy(values: object) -> bool:
    """Check whether an array can store independent output elements."""
    return isinstance(values, np.ndarray) and (
        not values.flags.writeable
        or (len(values) > 1 and abs(values.strides[0]) < values.itemsize)
    )


def _refine_local_moves_with_units(
    part: list[int],
    loads: list[int],
    exact_nbrs: Sequence[Sequence[tuple[int, int]]],
    capacity: int,
    max_passes: int,
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    """Refine a placement using integer edge weights for each vertex's moves."""
    n = len(part)
    n_qpus = len(loads)

    order = list(range(n))
    for _pass in range(max_passes):
        improved = False
        rng.shuffle(order)

        for v in order:
            # The public entry point accepts integral labels and counters.
            # Score moves using the integer values validated at that boundary.
            old_q = int(part[v])
            best_q = old_q
            # The cut improves by the increase in internal weight for v.
            # Compare in common integer units so a small edge can distinguish
            # two large gains before a move fills the stronger destination.
            affinity = [0] * n_qpus
            for u, unit in exact_nbrs[v]:
                affinity[int(part[u])] += unit

            for q, load in enumerate(loads):
                if int(load) < capacity and affinity[q] > affinity[best_q]:
                    best_q = q

            if best_q != old_q:
                # apply move
                part[v] = best_q
                # Public refinement also receives fixed-width integer counts.
                # A move can exceed that dtype's range before it fills the QPU.
                loads[old_q] = int(loads[old_q]) - 1
                loads[best_q] = int(loads[best_q]) + 1
                improved = True

        if not improved:
            break

    return part, loads


def _empty_partition_result(n_qpus: int) -> PartitionResult:
    """Construct an empty partition result for zero-qubit inputs."""
    return PartitionResult(part=[], cut=0.0, loads=[0] * n_qpus)


def _zero_partition_diagnostics() -> PartitionDiagnostics:
    """Construct zero-valued TPCCAP diagnostics."""
    return PartitionDiagnostics(
        weighted_cut_distance=0.0,
        port_overflow_l2=0.0,
        congestion_l2=0.0,
        congestion_max=0.0,
    )


@dataclass(frozen=True)
class PartitionDiagnostics:
    """Extra diagnostics for advanced partitioners.

    ``ebits`` and ``weighted_ebit_distance`` are populated only when a
    :class:`~quport.hypergraph.PacketDecomposition` is supplied to the
    partitioner; without one they stay at zero, because the e-bit count cannot
    be derived from edge weights alone.
    """

    weighted_cut_distance: float
    port_overflow_l2: float
    congestion_l2: float
    congestion_max: float
    ebits: int = 0
    weighted_ebit_distance: float = 0.0


def _remove_unroutable_traffic(
    traffic: list[list[float]], sp: QpuShortestPaths
) -> list[float]:
    """Remove disconnected-pair traffic and return the load of each pair.

    ``route_link_loads`` is intentionally strict and raises when asked to route
    positive traffic between disconnected QPUs.  TPCCAP evaluates many tentative
    partitions, so an unroutable cut should be represented as a very expensive
    objective value rather than as an exception.

    Each unreachable QPU pair becomes its own virtual link with load
    ``traffic[src][dst] * UNREACHABLE_DISTANCE``.
    """
    unroutable = []

    for src in range(len(traffic)):
        for dst in range(src + 1, len(traffic)):
            load = traffic[src][dst]
            if load <= 0.0 or sp.dist[src][dst] < UNREACHABLE_DISTANCE:
                continue

            unroutable.append(load)
            traffic[src][dst] = 0.0
            traffic[dst][src] = 0.0

    return unroutable


def _objective_float(value: Fraction) -> float:
    """Round a rational score, preserving its sign on overflow."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value >= 0 else -math.inf


def _binary_weight_units(weights: Iterable[float]) -> tuple[int, list[int]]:
    """Express binary floats and integers in common units for placement."""
    ratios = [weight.as_integer_ratio() for weight in weights]
    scale = max((denominator for _, denominator in ratios), default=1)
    return scale, [
        numerator * (scale // denominator) for numerator, denominator in ratios
    ]


def _distance_weight_units(
    edges: Sequence[tuple[int, int, float]],
) -> tuple[int, tuple[tuple[int, int, int], ...]]:
    scale, units = _binary_weight_units(weight for _, _, weight in edges)
    return scale, tuple(
        (i, j, unit) for (i, j, _), unit in zip(edges, units, strict=True)
    )


def _round_nonnegative_ratio(numerator: int, denominator: int) -> float:
    """Round nonnegative objective terms, allowing unreportably large scores."""
    try:
        return numerator / denominator
    except OverflowError:
        return math.inf


def _exact_congestion(
    loads: Iterable[int | float | Fraction],
    unroutable: Iterable[int | float | Fraction],
) -> Fraction:
    return sum((Fraction(load) ** 2 for load in loads), Fraction()) + sum(
        (Fraction(load) * UNREACHABLE_DISTANCE) ** 2 for load in unroutable
    )


_RouteUnits = tuple[int, tuple[tuple[QpuEdge, int], ...]]


def _exact_routed_congestion(
    pairs: Iterable[tuple[int, int, int]],
    scale: int,
    sp: QpuShortestPaths,
    tables: RoutingTables,
    routes: dict[QpuEdge, _RouteUnits],
) -> tuple[Fraction, Fraction]:
    """Square unrounded link loads using common integer units."""
    traffic: dict[QpuEdge, int] = {}
    for a, b, units in pairs:
        if a == b or not units:
            continue
        pair = (a, b) if a < b else (b, a)
        traffic[pair] = traffic.get(pair, 0) + units

    routed: list[tuple[int, _RouteUnits]] = []
    virtual: list[int] = []
    route_scale = 1
    for pair, units in traffic.items():
        src, dst = pair
        if sp.dist[src][dst] >= UNREACHABLE_DISTANCE:
            virtual.append(units)
            continue
        if pair not in routes:
            shares = _route_exact_link_pairs([(src, dst, 1.0)], tables)
            denominator = math.lcm(*(share.denominator for share in shares.values()))
            routes[pair] = denominator, tuple(
                (edge, share.numerator * (denominator // share.denominator))
                for edge, share in shares.items()
            )
        route = routes[pair]
        routed.append((units, route))
        route_scale = math.lcm(route_scale, route[0])

    # Every contribution now uses the same scale, including different
    # ECMP fractions that share one physical link.
    loads: dict[QpuEdge, int] = {}
    for units, (denominator, contributions) in routed:
        scaled_units = units * (route_scale // denominator)
        for edge, numerator in contributions:
            loads[edge] = loads.get(edge, 0) + scaled_units * numerator

    virtual_scale = UNREACHABLE_DISTANCE * route_scale
    peak = max(
        max(loads.values(), default=0),
        max(virtual, default=0) * virtual_scale,
    )
    squared = (
        sum(load * load for load in loads.values())
        + sum(load * load for load in virtual) * virtual_scale**2
    )
    combined_scale = scale * route_scale
    return (
        Fraction(squared, combined_scale**2),
        Fraction(peak, combined_scale),
    )


def _weight_sums_can_lose_small_terms(weights: Sequence[float]) -> bool:
    """Detect demand that floating-point aggregation may lose."""
    if any(isinstance(weight, int) and weight != float(weight) for weight in weights):
        return True
    largest = max(weights, default=0.0)
    if not largest:
        return False
    smallest = min(weight for weight in weights if weight > 0)
    return math.frexp(largest)[1] - math.frexp(smallest)[1] >= float_info.mant_dig - 1


def _reportable_cut_weight(
    weights: Mapping[tuple[int, int], float], part: list[int]
) -> float | None:
    """Report the cut of a validated placement unless the sum overflows."""
    try:
        return _sum_finite_weights(
            [
                w
                for i, j, w in _iter_validated_weights(weights, len(part))
                if part[i] != part[j]
            ]
        )
    except OverflowError:
        return None


def _search_score(
    objective: float | Fraction,
    diagnostics: PartitionDiagnostics,
    weights: Mapping[tuple[int, int], float],
    part: list[int],
) -> tuple[bool, float | Fraction]:
    """Rank a placement with a reportable cut before one exceeding float range."""
    # Every cut edge contributes at least once to weighted cut distance.
    overflowing = (
        diagnostics.weighted_cut_distance > float_info.max / 2
        and _reportable_cut_weight(weights, part) is None
    )
    return overflowing, objective


@dataclass(frozen=True)
class _ObjectiveInputs:
    """Everything the TPCCAP objective needs that does not depend on the partition.

    The search re-scores one fixed instance thousands of times. Edge weights and
    shortest-path tables are validated once here, so each evaluation does only
    the arithmetic that actually changes -- which is roughly half the cost of
    re-validating them per call.
    """

    edges: tuple[tuple[int, int, float], ...]
    distance_edges: tuple[tuple[int, int, int], ...]
    distance_scale: int
    distances: list[list[int]]
    n_logical: int
    tables: RoutingTables
    congestion_can_erase_demand: bool
    exact_routes: dict[QpuEdge, _RouteUnits] = field(default_factory=dict)


def _prepare_objective_inputs(
    edges: tuple[tuple[int, int, float], ...],
    n: int,
    n_qpus: int,
    sp: QpuShortestPaths,
    congestion_routing: Literal["single_path", "ecmp"],
) -> _ObjectiveInputs:
    """Prepare exact edge units and validate the routing tables once."""
    distance_scale, distance_edges = _distance_weight_units(edges)
    return _ObjectiveInputs(
        edges=edges,
        distance_edges=distance_edges,
        distance_scale=distance_scale,
        distances=sp.dist,
        n_logical=n,
        tables=prepare_routing_tables(sp, n_qpus, congestion_routing),
        congestion_can_erase_demand=_weight_sums_can_lose_small_terms(
            tuple(weight for _, _, weight in edges)
        ),
    )


def _objective_tpccap(
    weights: Mapping[tuple[int, int], float],
    part: list[int],
    n_qpus: int,
    comm_ports_per_qpu: int,
    sp: QpuShortestPaths,
    w_dist: float,
    w_port: float,
    w_cong: float,
    congestion_routing: Literal["single_path", "ecmp"],
    packets: PacketDecomposition | None = None,
    w_ebit: float = 0.0,
    congestion_source: CongestionSource = "gates",
    prepared: _ObjectiveInputs | None = None,
    precision: Literal["float", "auto", "exact"] = "float",
) -> tuple[float | Fraction, PartitionDiagnostics]:
    """Compute the TPCCAP objective and diagnostics.

    Objective (minimize):
        w_dist * sum_{cut edges} weight * dist(qpu_i, qpu_j)
      + w_port * sum_q max(0, boundary_q - comm_ports)^2
      + w_cong * sum_{links} load(link)^2
      + w_ebit * (sum_{packet, remote qpu} dist(root_qpu, remote_qpu)
                  + sum_{unpackable gate, off-host operand} 2 * dist(host, qpu))

    Notes
    -----
    - dist term makes the partitioner interconnect-aware.
    - boundary/port term approximates comm-qubit scarcity.
    - congestion term approximates bottlenecks on limited-degree fabrics.
    - e-bit term counts the EPR pairs a cat-entanglement compiler actually
      consumes, which is what cut weight fails to capture: many gates sharing
      one root and one destination cost one e-bit, not one each.
    - ``congestion_source="ebits"`` routes EPR-pair demand instead of gate
      demand, so the congestion term describes the same traffic the e-bit term
      is priced from. The two differ: with uniform weights and gates a cat
      copy can serve, gate demand upper-bounds EPR demand, often by a large
      factor, because aggregation is exactly the business of removing
      transactions; but a teleported gate costs two EPR pairs for one unit of
      gate demand, and decayed weights shrink gate demand below one per gate.
    """
    tables = prepared.tables if prepared is not None else None
    if precision == "auto" and w_cong:
        # Rounded demands and link loads can reverse the ordering of scores
        # even with dyadic routes and similarly sized weights.
        precision = "exact"

    # Fold the hop weights and the objective coefficient into integer units
    # before rounding, including when the unscaled diagnostic would overflow.
    if prepared is None:
        edges = tuple(_iter_validated_weights(weights, len(part)))
        distance_scale, distance_edges = _distance_weight_units(edges)
        wide_weights = _weight_sums_can_lose_small_terms(
            tuple(weight for _, _, weight in edges)
        )
        distances = [list(map(int, row)) for row in sp.dist]
    else:
        distance_scale, distance_edges = (
            prepared.distance_scale,
            prepared.distance_edges,
        )
        distances = prepared.distances
        wide_weights = prepared.congestion_can_erase_demand
    total_units = 0
    for i, j, units in distance_edges:
        qi, qj = part[i], part[j]
        if qi != qj:
            total_units += units * distances[qi][qj]

    wcd = _round_nonnegative_ratio(total_units, distance_scale)
    coefficient_numerator, coefficient_denominator = w_dist.as_integer_ratio()
    distance_numerator = total_units * coefficient_numerator
    distance_denominator = distance_scale * coefficient_denominator
    distance_term = 0.0
    if precision != "exact":
        distance_term = _round_nonnegative_ratio(
            distance_numerator, distance_denominator
        )

    # Port pressure (boundary unique counts)
    if prepared is None:
        boundary = compute_boundary_counts(weights, part, n_qpus)
    else:
        boundary = accumulate_boundary_counts(
            prepared.edges, part, n_qpus, prepared.n_logical
        )
    port_overflow = sum(max(0, count - comm_ports_per_qpu) ** 2 for count in boundary)
    port_overflow_l2 = float(port_overflow)

    # E-bit demand under cat-entanglement aggregation.  Evaluated whenever a
    # packet decomposition is available so the diagnostic is populated even for
    # a pure-diagnostic run with w_ebit == 0.  It runs before congestion because
    # it can supply the traffic the congestion term routes.
    ebits = 0
    hop_count = 0
    weighted_ebits = 0.0
    ebit_traffic: list[list[float]] | None = None
    if packets is not None:
        if congestion_source == "ebits":
            ebit_traffic = [[0.0] * n_qpus for _ in range(n_qpus)]
        ebits, hop_count = _ebit_objective_fast(
            packets, part, n_qpus, distances, ebit_traffic
        )
        weighted_ebits = float(hop_count)

    # Congestion (route traffic along shortest paths).  Disconnected topologies
    # can make some candidate cuts unroutable; remove that traffic before
    # invoking strict shortest-path routing and add virtual high-cost loads to
    # the diagnostics/objective instead.
    def exact_route() -> tuple[Fraction, Fraction]:
        # No QPU pair or link is rounded before an exact score uses it.
        # This also avoids overflow in either intermediate load.
        if ebit_traffic is None:
            pairs = ((part[i], part[j], units) for i, j, units in distance_edges)
            scale = distance_scale
        else:
            pairs = (
                (a, b, int(row[b]))
                for a, row in enumerate(ebit_traffic)
                for b in range(a + 1, n_qpus)
                if row[b]
            )
            scale = 1
        routing = tables or prepare_routing_tables(sp, n_qpus, congestion_routing)
        routes = {} if prepared is None else prepared.exact_routes
        return _exact_routed_congestion(pairs, scale, sp, routing, routes)

    exact_metrics = None
    if precision == "exact" or (
        ebit_traffic is None and (wide_weights or wcd > float_info.max / 2)
    ):
        exact_metrics = exact_route()
        congestion_term = (
            0.0
            if precision == "exact"
            else _objective_float(Fraction(w_cong) * exact_metrics[0])
        )
    else:
        if ebit_traffic is not None:
            traffic = ebit_traffic
        elif prepared is None:
            traffic = compute_traffic_matrix(weights, part, n_qpus)
        else:
            traffic = [[0.0] * n_qpus for _ in range(n_qpus)]
            accumulate_traffic(prepared.edges, part, traffic)
        unroutable = _remove_unroutable_traffic(traffic, sp)
        if tables is None:
            loads = route_link_loads(traffic, sp, mode=congestion_routing)
        else:
            loads = route_prepared_link_loads(traffic, tables)
        if unroutable:
            # Combine physical and virtual link squares before rounding.
            unrounded_congestion = _exact_congestion(loads.values(), unroutable)
            peak = max(
                Fraction(max(loads.values(), default=0.0)),
                Fraction(max(unroutable)) * UNREACHABLE_DISTANCE,
            )
            congestion_max = _objective_float(peak)
            congestion_l2 = _objective_float(unrounded_congestion)
            congestion_term = _objective_float(Fraction(w_cong) * unrounded_congestion)
        else:
            cong = congestion_metrics(loads)
            congestion_l2, congestion_max = cong.l2_load, cong.max_load
            congestion_term = w_cong * congestion_l2 if w_cong else 0.0
            # A small coefficient can recover an overflowing diagnostic,
            # and a large one can recover squares lost in a subnormal sum.
            if (
                w_cong
                and loads
                and (
                    congestion_l2 < float_info.min
                    or (w_cong < 1.0 and math.isinf(congestion_l2))
                )
            ):
                exact_metrics = exact_route()
                congestion_term = _objective_float(Fraction(w_cong) * exact_metrics[0])

    obj: float | Fraction = (
        distance_term
        + (w_port * port_overflow_l2 if w_port else 0.0)
        + congestion_term
        + (w_ebit * weighted_ebits if w_ebit else 0.0)
    )
    if precision == "exact" or (precision == "auto" and math.isinf(obj)):
        # Exact scores distinguish placements when the float objective overflows
        # or when adding the smaller objective terms would discard them.
        distance = Fraction(distance_numerator, distance_denominator)
        congestion = Fraction()
        if w_cong:
            if exact_metrics is None:
                exact_metrics = exact_route()
            congestion = exact_metrics[0]
        obj = (
            distance
            + Fraction(w_port) * port_overflow
            + Fraction(w_cong) * congestion
            + Fraction(w_ebit) * int(hop_count)
        )
    if exact_metrics is not None:
        congestion_l2, congestion_max = map(_objective_float, exact_metrics)
    diag = PartitionDiagnostics(
        weighted_cut_distance=wcd,
        port_overflow_l2=port_overflow_l2,
        congestion_l2=congestion_l2,
        congestion_max=congestion_max,
        ebits=ebits,
        weighted_ebit_distance=weighted_ebits,
    )
    return obj, diag


def _normalize_shortest_paths(
    sp: QpuShortestPaths, n_qpus: int, *, check_routes: bool = False
) -> QpuShortestPaths:
    """Validate shortest-path tables and use the router's unreachable distance."""
    if not isinstance(sp, QpuShortestPaths):
        raise ValueError("sp must be a QpuShortestPaths")

    def checked_rows(table: object, label: str) -> list[Sequence[object]]:
        # Retain NumPy scalars so even unit-bearing entries are validated.
        if isinstance(table, np.ndarray) and table.ndim == 2:
            table = list(table)
        rows = _as_nonstring_sequence(table, label=label)
        return _validate_square_rows(
            [
                list(row) if isinstance(row, np.ndarray) and row.ndim == 1 else row
                for row in rows
            ],
            n_qpus,
            label=label,
            dimensions_error="shortest-path dimensions do not match n_qpus",
        )

    distance_rows = checked_rows(sp.dist, "shortest-path distance")
    next_hop_rows = checked_rows(sp.next_hop, "shortest-path next_hop")
    distances: list[list[int]] = []
    for row in distance_rows:
        normalized: list[int] = []
        for distance in row:
            if not _is_integral_index(distance):
                raise ValueError("shortest-path distances must contain integers")
            value = int(distance)
            if value < 0:
                raise ValueError("shortest-path distances must be non-negative")
            normalized.append(min(value, UNREACHABLE_DISTANCE))
        distances.append(normalized)

    for i in range(n_qpus):
        if distances[i][i] != 0:
            raise ValueError("shortest-path distance diagonal must be zero")
        for j in range(i + 1, n_qpus):
            if distances[i][j] != distances[j][i]:
                raise ValueError("shortest-path distances must be symmetric")
            if distances[i][j] == 0:
                raise ValueError(
                    "shortest-path distances between distinct QPUs must be positive"
                )

    next_hops: list[list[int]] = []
    for i, row in enumerate(next_hop_rows):
        normalized_hops = []
        for j, raw_hop in enumerate(row):
            if not _is_integral_index(raw_hop):
                raise ValueError("shortest-path next_hop must contain integers")
            hop = int(raw_hop)
            if hop < -1 or hop >= n_qpus:
                raise ValueError("shortest-path next_hop contains invalid indices")
            if i == j and hop not in (-1, i):
                raise ValueError("shortest-path next_hop diagonal must be -1 or self")
            if check_routes and i != j:
                distance = distances[i][j]
                if distance == UNREACHABLE_DISTANCE:
                    consistent = hop == -1
                else:
                    consistent = (
                        hop >= 0
                        and distances[i][hop] == 1
                        and distances[hop][j] == distance - 1
                    )
                if not consistent:
                    raise ValueError("shortest-path next_hop must agree with distances")
            normalized_hops.append(hop)
        next_hops.append(normalized_hops)

    normalized_paths = QpuShortestPaths(distances, next_hops, sp.adj)
    if check_routes:
        # A next hop can agree with its declared distance while the matrix
        # still hides a shorter path or falsely disconnects part of the graph.
        prepare_routing_tables(normalized_paths, n_qpus, "ecmp")
    return normalized_paths


def _tpccap_partition_from_normalized(
    n: int,
    edges: tuple[tuple[int, int, float], ...],
    report_weights: Mapping[tuple[int, int], float],
    n_qpus: int,
    capacity: int,
    comm_ports_per_qpu: int,
    sp: QpuShortestPaths,
    seed: int | None,
    w_dist: float,
    w_port: float,
    w_cong: float,
    max_passes: int,
    max_candidate_qpus: int,
    congestion_routing: Literal["single_path", "ecmp"],
    packets: PacketDecomposition | None = None,
    w_ebit: float = 0.0,
    congestion_source: CongestionSource = "gates",
) -> tuple[list[int], list[int], PartitionDiagnostics]:
    """TPCCAP search core operating on validated, normalized weights."""
    part, loads = _balanced_greedy_partition_from_normalized(
        n=n,
        edges=edges,
        n_qpus=n_qpus,
        capacity=capacity,
        seed=seed,
        alpha_balance=0.25,
    )

    prepared = _prepare_objective_inputs(edges, n, n_qpus, sp, congestion_routing)
    nbrs = _build_weighted_adjacency(n, prepared.distance_edges)

    def evaluate() -> tuple[_RecoveryRank, PartitionDiagnostics]:
        objective, diagnostics = _objective_tpccap(
            weights=report_weights,
            part=part,
            n_qpus=n_qpus,
            comm_ports_per_qpu=comm_ports_per_qpu,
            sp=sp,
            w_dist=w_dist,
            w_port=w_port,
            w_cong=w_cong,
            congestion_routing=congestion_routing,
            packets=packets,
            w_ebit=w_ebit,
            congestion_source=congestion_source,
            prepared=prepared,
            precision="exact",
        )
        overflowing, objective = _search_score(
            objective, diagnostics, report_weights, part
        )
        # A move or swap can reduce an overflowing cut and open a later
        # step that brings it into range. Rank those intermediate cuts exactly.
        cut_units = (
            sum(units for i, j, units in prepared.distance_edges if part[i] != part[j])
            if overflowing
            else 0
        )
        return (overflowing, cut_units, objective), diagnostics

    initial_score, initial_diag = evaluate()
    recovery_seed = (
        (part.copy(), loads.copy()) if initial_score[0] and max_passes else None
    )

    topk = min(max_candidate_qpus, n_qpus)

    def candidate_qpus(v: int) -> list[int]:
        cur = part[v]
        available = (q for q in range(n_qpus) if q != cur and loads[q] < capacity)
        # Compare the complete affinity in exact units before the candidate
        # limit discards any of the destinations.
        affinity = [0] * n_qpus
        for u, unit in nbrs[v]:
            affinity[part[u]] += unit
        return heapq.nlargest(topk, available, key=affinity.__getitem__)

    def refine(*, prioritize_cut: bool) -> tuple[_RecoveryRank, PartitionDiagnostics]:
        rng = _seeded_rng(seed)
        order = list(range(n))
        best_score, best_diag = initial_score, initial_diag

        def move_rank(score: _RecoveryRank) -> _RecoveryRank:
            if prioritize_cut or not score[0]:
                return score
            return score[0], 0, score[2]

        for _pass in range(max_passes):
            improved = False
            rng.shuffle(order)

            for v in order:
                old_q = part[v]
                cands = candidate_qpus(v)
                best_q = old_q
                best_here_score = best_score
                best_here_diag = best_diag
                best_here_rank = move_rank(best_score)

                for q in cands:
                    part[v] = q
                    score, diag = evaluate()
                    part[v] = old_q
                    rank = move_rank(score)

                    if rank < best_here_rank:
                        best_here_rank = rank
                        best_here_score = score
                        best_here_diag = diag
                        best_q = q

                if best_q != old_q:
                    part[v] = best_q
                    loads[old_q] -= 1
                    loads[best_q] += 1
                    best_score = best_here_score
                    best_diag = best_here_diag
                    improved = True

            if best_score[0] and 1 < capacity < n:
                # A reportable cut takes priority. If moves have stalled,
                # a swap can reduce the cut and open another recovery step.
                best_swap: tuple[int, int] | None = None
                for first, second in combinations(order, 2):
                    a, b = part[first], part[second]
                    if a == b:
                        continue
                    part[first], part[second] = b, a
                    score, diag = evaluate()
                    if (not improved or not score[0]) and score < best_score:
                        best_swap = first, second
                        best_score, best_diag = score, diag
                    part[first], part[second] = a, b
                if best_swap is not None:
                    first, second = best_swap
                    part[first], part[second] = part[second], part[first]
                    improved = True

            if not improved:
                break
        return best_score, best_diag

    best_score, best_diag = refine(prioritize_cut=False)

    if max_passes and n <= capacity and best_score > (False, 0, 0.0):
        # Every objective term is nonnegative and vanishes when all qubits
        # share a QPU. A sequence of improving single-qubit moves may be
        # unable to reach that placement from the balanced seed.
        qpu = part[0]
        return (
            [qpu] * n,
            [n if i == qpu else 0 for i in range(n_qpus)],
            _zero_partition_diagnostics(),
        )

    if best_score[0] and recovery_seed is not None:
        part, loads = recovery_seed
        _, best_diag = refine(prioritize_cut=True)

    return part, loads, best_diag


def tpccap_partition(
    n: int,
    weights: Mapping[tuple[int, int], float],
    n_qpus: int,
    capacity: int,
    comm_ports_per_qpu: int,
    sp: QpuShortestPaths,
    seed: int | None = None,
    # Objective weights (research knobs)
    w_dist: float = 1.0,
    w_port: float = 5.0,
    w_cong: float = 0.05,
    # Search params
    max_passes: int = 6,
    max_candidate_qpus: int = 4,
    congestion_routing: Literal["single_path", "ecmp"] = "ecmp",
    # Entanglement-aware objective (optional)
    packets: PacketDecomposition | None = None,
    w_ebit: float = 0.0,
    congestion_source: CongestionSource = "gates",
) -> tuple[PartitionResult, PartitionDiagnostics]:
    """Topology- and Port-Constrained Congestion-Aware Partitioning (TPCCAP).

    This is the *novel* partitioning algorithm in QuPort.

    Motivation
    ----------
    Existing DQC compilation frameworks often partition circuits to minimize
    nonlocal interactions (edge cuts), but practical multi-QPU architectures
    have two additional constraints:

    1) **Communication-qubit scarcity**: only a few comm/port qubits exist per QPU.
    2) **Interconnect bottlenecks**: limited-degree topologies create congestion.

    TPCCAP explicitly optimizes for these by:
    - minimizing weighted cut distance (favoring closer QPU pairs)
    - penalizing port overflow via boundary-qubit counts
    - penalizing routed traffic congestion via L2 link-load

    Parameters
    ----------
    n:
        Number of logical qubits.
    weights:
        Undirected interaction weights (logical qubit pairs -> weight).
    n_qpus:
        Number of QPUs.
    capacity:
        Per-QPU logical capacity (compute + comm).
    comm_ports_per_qpu:
        Number of comm qubits (ports) per QPU.
    sp:
        All-pairs shortest paths on the QPU-level interconnect. Distances at
        or above ``UNREACHABLE_DISTANCE`` represent disconnected pairs.
    packets:
        Optional :class:`~quport.hypergraph.PacketDecomposition` of the same
        circuit the weights came from. Supplying it populates the ``ebits``
        diagnostics and enables the e-bit objective term.
    w_ebit:
        Weight on hop-scaled e-bit demand. Zero (the default) reproduces the
        historical objective exactly. A positive value makes the partitioner
        minimise the EPR pairs a cat-entanglement compiler would consume rather
        than the raw number of cut gates -- the two differ whenever several
        gates share a root and a destination QPU.
    congestion_source:
        Which demand the congestion term routes. ``"gates"`` (the default, and
        the historical behaviour) charges one transaction per cut two-qubit
        gate; ``"ebits"`` charges one per EPR pair that survives aggregation,
        and requires ``packets``. With uniform weights and cat-servable gates,
        gate demand upper-bounds e-bit demand, so on an aggregating machine it
        reports congestion that never happens.
    max_candidate_qpus:
        Maximum destinations scored per qubit and pass, selected by interaction
        weight from the other QPUs with free capacity.
    max_passes:
        Maximum refinement sweeps per attempt. An overflowing final cut can
        trigger a second attempt from the same balanced placement.

    Returns
    -------
    (PartitionResult, PartitionDiagnostics)

    Notes
    -----
    This method is dependency-free. For extremely large circuits, consider
    coupling it with external hypergraph partitioners; for NISQ-scale studies
    (tens to low-hundreds of qubits), this is typically sufficient.
    Refinement considers a zero-cost single-QPU placement when the entire
    circuit fits.
    Placements with a cut weight representable as a float take priority over
    candidates whose cut exceeds that range. Refinement checks capacity-preserving
    swaps when a cut overflows. The second attempt also ranks overflowing moves
    by exact cut weight before their objective.
    """
    comm_ports_per_qpu, max_passes, max_candidate_qpus = _validate_tpccap_parameters(
        comm_ports_per_qpu=comm_ports_per_qpu,
        max_passes=max_passes,
        max_candidate_qpus=max_candidate_qpus,
    )
    w_dist_value, w_port_value, w_cong_value = _validate_tpccap_objective_parameters(
        w_dist=w_dist,
        w_port=w_port,
        w_cong=w_cong,
        congestion_routing=congestion_routing,
    )
    w_ebit_value = _validate_nonnegative_coefficient(w_ebit, label="w_ebit")
    n, n_qpus, capacity, edges = _validate_and_normalize_partition_inputs(
        n=n,
        weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
    )
    sp = _normalize_shortest_paths(
        sp, n_qpus, check_routes=congestion_routing == "single_path"
    )
    packets_value = _validate_packets(packets, n=n)
    congestion_source = _validate_congestion_source(
        congestion_source, packets=packets_value
    )
    seed_value = _validate_seed(seed)
    if n == 0:
        if congestion_routing == "ecmp":
            prepare_routing_tables(sp, n_qpus, congestion_routing)
        return _empty_partition_result(n_qpus), _zero_partition_diagnostics()

    part, loads, diagnostics = _tpccap_partition_from_normalized(
        n=n,
        edges=edges,
        report_weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
        comm_ports_per_qpu=comm_ports_per_qpu,
        sp=sp,
        seed=seed_value,
        w_dist=w_dist_value,
        w_port=w_port_value,
        w_cong=w_cong_value,
        max_passes=max_passes,
        max_candidate_qpus=max_candidate_qpus,
        congestion_routing=congestion_routing,
        packets=packets_value,
        w_ebit=w_ebit_value,
        congestion_source=congestion_source,
    )
    return (
        PartitionResult(part=part, cut=cut_weight(weights, part), loads=loads),
        diagnostics,
    )


def _nearby_geometric_temperature(
    start: Fraction, end: Fraction, step: int, intervals: int
) -> float:
    """Use an arithmetic mean whose only rounding ambiguity is a tie."""
    mean = (start * (intervals - step) + end * step) / intervals
    rounded = float(mean)
    if rounded > mean:
        below = math.nextafter(rounded, 0.0)
        if 2 * mean == Fraction(below) + Fraction(rounded):
            # The geometric mean is strictly below an exact rounding midpoint.
            return below
    return rounded


def _geometric_midpoint(start: Fraction, end: Fraction) -> float:
    """Round the geometric mean of two positive binary64 temperatures."""
    square = start * end
    numerator = square.numerator
    shift = square.denominator.bit_length() - 1
    square_exponent = numerator.bit_length() - 1 - shift
    # Use the binary64 spacing around the result, including subnormal spacing.
    unit_exponent = max(
        square_exponent // 2 - float_info.mant_dig + 1,
        float_info.min_exp - float_info.mant_dig,
    )
    shift += 2 * unit_exponent
    if shift < 0:
        numerator <<= -shift
    denominator = 1 << max(shift, 0)
    lower = math.isqrt(numerator // denominator)
    # Compare with the square of the rounding midpoint in these units.
    comparison = 4 * numerator - denominator * (2 * lower + 1) ** 2
    if comparison > 0 or (comparison == 0 and lower % 2):
        lower += 1
    return math.ldexp(float(lower), unit_exponent)


def _round_interpolated_temperature(
    start: Fraction, end: Fraction, step: int, intervals: int, estimate: float
) -> float:
    """Round the geometric temperature by comparing powers at float boundaries."""
    factor = math.gcd(step, intervals)
    step //= factor
    intervals //= factor
    power = start ** (intervals - step) * end**step
    while True:
        below = math.nextafter(estimate, 0.0)
        lower = (Fraction(below) + Fraction(estimate)) / 2
        lower_power = lower**intervals
        if power < lower_power or (power == lower_power and float(lower) == below):
            estimate = below
            continue
        above = math.nextafter(estimate, math.inf)
        if math.isinf(above):
            return estimate
        upper = (Fraction(estimate) + Fraction(above)) / 2
        upper_power = upper**intervals
        if power < upper_power or (power == upper_power and float(upper) == estimate):
            return estimate
        estimate = above


def _accept_uphill_move(
    exponent: Fraction,
    draw: float,
    *,
    cooling: tuple[Fraction, Fraction, int, int, float] | None = None,
) -> bool:
    """Apply the Metropolis decision without rounding the acceptance probability."""
    if draw == 0.0:
        return True

    cutoff = math.log(draw)
    approximate = _objective_float(exponent)
    if cooling is not None:
        estimate = cooling[-1]
        # The fast interpolation combines binary64 logarithms, a weighted sum,
        # and an exponential. Recheck the temperature only when their rounding
        # could affect this decision. Use the actual temperature spacing so
        # the window also covers subnormal temperatures.
        window = 64 * (math.ulp(cutoff) + abs(cutoff) * (math.ulp(estimate) / estimate))
        if abs(approximate - cutoff) <= window:
            temperature = _round_interpolated_temperature(*cooling)
            exponent *= Fraction(estimate) / Fraction(temperature)
            approximate = _objective_float(exponent)
    if abs(approximate - cutoff) > 4 * math.ulp(cutoff):
        return approximate > cutoff

    # Near a seeded draw, use correctly rounded logarithms to enclose the
    # boundary. Increase precision only when it overlaps the exact exponent.
    exact_draw = Decimal.from_float(draw)
    # The logarithm is generally inexact. Keep its working range and traps
    # independent of the application's decimal defaults.
    context = _decimal_work_context(40)
    while True:
        cutoff_decimal = context.ln(exact_draw)
        if exponent <= Fraction(context.next_minus(cutoff_decimal)):
            return False
        if exponent >= Fraction(context.next_plus(cutoff_decimal)):
            return True
        context.prec *= 2


@dataclass(frozen=True)
class AnnealDiagnostics:
    """Diagnostics for the simulated-annealing refinement stage."""

    steps: int
    accepted: int
    improved: int
    best_objective: float


def tpccap_sa_partition(
    n: int,
    weights: Mapping[tuple[int, int], float],
    n_qpus: int,
    capacity: int,
    comm_ports_per_qpu: int,
    sp: QpuShortestPaths,
    seed: int | None = None,
    # objective weights for the TPCCAP seed (research knobs)
    w_dist: float = 1.0,
    w_port: float = 5.0,
    w_cong: float = 0.05,
    # congestion weight the annealing stage optimizes; None means "same as w_cong"
    anneal_w_cong: float | None = 0.2,
    # annealing knobs
    steps: int = 2000,
    temp0: float = 1.0,
    temp_end: float = 0.02,
    p_swap: float = 0.25,
    # Entanglement-aware objective (optional)
    packets: PacketDecomposition | None = None,
    w_ebit: float = 0.0,
    congestion_source: CongestionSource = "gates",
) -> tuple[PartitionResult, PartitionDiagnostics, AnnealDiagnostics]:
    """TPCCAP + simulated annealing refinement (TPCCAP-SA).

    Rationale
    ---------
    Greedy/local-search partitioners can get stuck in poor local minima, especially
    on random circuits where the interaction graph is noisy. Several DQC compilation
    frameworks use annealing-style refinement to improve placements under multi-objective
    cost functions.

    This function:
    1) Runs :func:`tpccap_partition` to get a good initial solution.
    2) Refines the assignment using simulated annealing over move and swap proposals.

    Objective
    ---------
    The same terms as TPCCAP (distance + port overflow + congestion, plus the
    optional e-bit term) -- but by default **not the same weighting**. Capacity is
    not one of the terms: it is a hard constraint, because a move only ever targets
    a QPU with a free slot and a swap leaves every load unchanged, so every state
    the annealing visits is feasible. The seed is built with ``w_cong``
    (default ``0.05``, matching :func:`tpccap_partition`); the annealing stage then
    optimizes ``anneal_w_cong`` (default ``0.2``), four times the congestion penalty.
    Pass ``anneal_w_cong=None`` to anneal on exactly the objective the seed was built
    for.

    That asymmetry decides how results compare. Annealing returns the best state it
    saw under its own objective, so it never loses ground there, but the partition it
    returns can score worse than its seed when measured with the seed's weighting.
    That is uncommon on random circuits -- 4 of 240 instances across 2 to 6 QPUs and
    five interconnects, 4 of 72 at the default 10-QPU configuration with 80 logical
    qubits -- but it happens. Any comparison between
    ``tpccap`` and ``tpccap_sa`` therefore has to say which weighting it scored with,
    or the two are being ranked on different scales.

    The default weights are the ones used in the published comparisons.

    With ``p_swap=1``, annealing preserves every QPU load from its seed.

    ``congestion_source`` selects which demand the congestion term routes, and
    ``w_ebit`` which communication volume the objective prices; see
    :func:`tpccap_partition`. Both default to the historical behaviour.

    Scaling the terms
    -----------------
    ``w_port`` and ``w_cong`` were tuned against a ``w_dist`` term that counts
    every cut gate. Switching the volume term to e-bits shrinks it by the
    aggregation factor -- about 1.6x on random circuits, more on structured ones
    such as a QFT or a GHZ fan-out -- and a penalty left at its old scale then
    weighs correspondingly more against the term it was meant to bias. Whichever
    terms are combined, they have to be commensurate; :func:`ebit_partition`, which
    is QuPort's ``"ebit"`` strategy, sets the penalties accordingly.

    Notes
    -----
    - This is designed for research workloads where n_qpus is small (e.g., 10).
    - A halfway step uses the rounded geometric mean of the exact endpoints.
    - The objective is recomputed in full for every proposal, accepted or not.
      This is still fast for typical random circuits (<= few thousand unique 2Q
      pairs).

    Returns
    -------
    (PartitionResult, PartitionDiagnostics, AnnealDiagnostics)
    """
    rng = _seeded_rng(seed)
    steps, temp0, temp_end, p_swap = _validate_sa_parameters(
        steps=steps,
        temp0=temp0,
        temp_end=temp_end,
        p_swap=p_swap,
    )
    comm_ports_per_qpu = _partition_integer(
        comm_ports_per_qpu, label="comm_ports_per_qpu"
    )
    w_dist, w_port, w_cong = _validate_tpccap_objective_parameters(
        w_dist=w_dist,
        w_port=w_port,
        w_cong=w_cong,
        congestion_routing="ecmp",
    )
    if anneal_w_cong is not None:
        anneal_w_cong = _validate_nonnegative_coefficient(
            anneal_w_cong, label="anneal_w_cong"
        )
    w_ebit = _validate_nonnegative_coefficient(w_ebit, label="w_ebit")
    n, n_qpus, capacity, edges = _validate_and_normalize_partition_inputs(
        n=n,
        weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
    )
    sp = _normalize_shortest_paths(sp, n_qpus)
    packets = _validate_packets(packets, n=n)
    congestion_source = _validate_congestion_source(congestion_source, packets=packets)
    if n == 0:
        prepare_routing_tables(sp, n_qpus, "ecmp")
        return (
            _empty_partition_result(n_qpus),
            _zero_partition_diagnostics(),
            AnnealDiagnostics(steps=steps, accepted=0, improved=0, best_objective=0.0),
        )

    part, loads, _ = _tpccap_partition_from_normalized(
        n=n,
        edges=edges,
        report_weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
        comm_ports_per_qpu=comm_ports_per_qpu,
        sp=sp,
        seed=seed,
        w_dist=w_dist,
        w_port=w_port,
        w_cong=w_cong,
        max_passes=6,
        max_candidate_qpus=4,
        congestion_routing="ecmp",
        packets=packets,
        w_ebit=w_ebit,
        congestion_source=congestion_source,
    )

    anneal_cong = w_cong if anneal_w_cong is None else anneal_w_cong
    prepared = _prepare_objective_inputs(edges, n, n_qpus, sp, "ecmp")

    def objective(
        part_: list[int],
    ) -> tuple[tuple[bool, float | Fraction], PartitionDiagnostics]:
        value, diagnostics = _objective_tpccap(
            weights=weights,
            part=part_,
            n_qpus=n_qpus,
            comm_ports_per_qpu=comm_ports_per_qpu,
            sp=sp,
            w_dist=w_dist,
            w_port=w_port,
            w_cong=anneal_cong,
            congestion_routing="ecmp",
            packets=packets,
            w_ebit=w_ebit,
            congestion_source=congestion_source,
            prepared=prepared,
            precision="exact",
        )
        return _search_score(value, diagnostics, weights, part_), diagnostics

    cur_score, best_diag = objective(part)
    best_part = list(part)
    best_score = cur_score

    accepted = 0
    improved = 0

    # Maintain per-QPU node lists with O(1) updates for swaps/moves.
    nodes_by_qpu: list[list[int]] = [[] for _ in range(n_qpus)]
    node_pos = [0] * n
    for i, q in enumerate(part):
        node_pos[i] = len(nodes_by_qpu[q])
        nodes_by_qpu[q].append(i)

    def move_node(node: int, old_q: int, new_q: int) -> None:
        """Move node between QPU buckets in O(1)."""
        if old_q == new_q:
            return

        idx = node_pos[node]
        last = nodes_by_qpu[old_q][-1]
        nodes_by_qpu[old_q][idx] = last
        node_pos[last] = idx
        nodes_by_qpu[old_q].pop()
        node_pos[node] = len(nodes_by_qpu[new_q])
        nodes_by_qpu[new_q].append(node)

        refresh_nonempty_qpu(old_q)
        refresh_nonempty_qpu(new_q)

    def swap_nodes(node_a: int, node_b: int, q_a: int, q_b: int) -> None:
        """Swap two nodes between QPU buckets in O(1)."""
        if q_a == q_b:
            return
        idx_a = node_pos[node_a]
        idx_b = node_pos[node_b]
        nodes_by_qpu[q_a][idx_a] = node_b
        nodes_by_qpu[q_b][idx_b] = node_a
        node_pos[node_a] = idx_b
        node_pos[node_b] = idx_a

    free_qpus: list[int] = []
    free_qpu_pos = [-1] * n_qpus
    nonempty_qpus: list[int] = []
    nonempty_qpu_pos = [-1] * n_qpus

    def free_qpu_add(q: int) -> None:
        if free_qpu_pos[q] >= 0:
            return
        free_qpu_pos[q] = len(free_qpus)
        free_qpus.append(q)

    def free_qpu_discard(q: int) -> None:
        pos = free_qpu_pos[q]
        if pos < 0:
            return
        last = free_qpus[-1]
        free_qpus[pos] = last
        free_qpu_pos[last] = pos
        free_qpus.pop()
        free_qpu_pos[q] = -1

    def refresh_free_qpu(q: int) -> None:
        if loads[q] < capacity:
            free_qpu_add(q)
        else:
            free_qpu_discard(q)

    def nonempty_qpu_add(q: int) -> None:
        if nonempty_qpu_pos[q] >= 0:
            return
        nonempty_qpu_pos[q] = len(nonempty_qpus)
        nonempty_qpus.append(q)

    def nonempty_qpu_discard(q: int) -> None:
        pos = nonempty_qpu_pos[q]
        if pos < 0:
            return
        last = nonempty_qpus[-1]
        nonempty_qpus[pos] = last
        nonempty_qpu_pos[last] = pos
        nonempty_qpus.pop()
        nonempty_qpu_pos[q] = -1

    def refresh_nonempty_qpu(q: int) -> None:
        if loads[q] > 0:
            nonempty_qpu_add(q)
        else:
            nonempty_qpu_discard(q)

    for q in range(n_qpus):
        refresh_free_qpu(q)
        refresh_nonempty_qpu(q)

    def pick_free_qpu_excluding(exclude: int) -> int | None:
        """Sample a free-capacity QPU excluding ``exclude`` without per-step allocations."""
        m = len(free_qpus)
        if m == 0:
            return None
        ex_pos = free_qpu_pos[exclude]
        available = m - (1 if ex_pos >= 0 else 0)
        if available <= 0:
            return None

        idx = rng.randrange(available)
        if ex_pos >= 0 and idx >= ex_pos:
            idx += 1
        return free_qpus[idx]

    temp_min, temp_max = min(temp0, temp_end), max(temp0, temp_end)
    start_significand, start_exponent = math.frexp(temp0)
    end_significand, end_exponent = math.frexp(temp_end)
    start_log_significand = math.log2(start_significand)
    end_log_significand = math.log2(end_significand)
    exponent_delta = end_exponent - start_exponent
    intervals = steps - 1
    start_exact, end_exact = Fraction(temp0), Fraction(temp_end)
    # All rounding midpoints lie on the half-ULP grid of the smaller endpoint.
    # The arithmetic mean is either on a midpoint or at least ULP / (2 *
    # intervals) away. The arithmetic–harmonic mean gap bounds its deviation
    # from the geometric mean by (end - start)**2 / (4 * temp_min).
    nearby_temperatures = intervals > 1 and (
        end_exact - start_exact
    ) ** 2 * intervals < 2 * min(start_exact, end_exact) * Fraction(math.ulp(temp_min))
    for step in range(steps):
        interpolated = False
        if step == intervals:
            temp = temp_end
        elif step == 0 or temp0 == temp_end:
            temp = temp0
        elif nearby_temperatures:
            temp = _nearby_geometric_temperature(
                start_exact, end_exact, step, intervals
            )
        elif (
            start_significand == end_significand
            and (step * exponent_delta) % intervals == 0
        ):
            # A whole binary exponent shift gives the exact geometric mean.
            temp = math.ldexp(
                start_significand, start_exponent + (step * exponent_delta) // intervals
            )
        elif 2 * step == intervals:
            temp = _geometric_midpoint(start_exact, end_exact)
        else:
            # Interpolate whole binary exponents exactly. The remaining
            # logarithms stay small even for widely separated temperatures.
            shift, remainder = divmod(step * exponent_delta, intervals)
            log_significand = math.fsum(
                (
                    start_log_significand * ((intervals - step) / intervals),
                    end_log_significand * (step / intervals),
                    remainder / intervals,
                )
            )
            significand, carry = math.frexp(math.exp2(log_significand))
            binary_exponent = start_exponent + shift + carry
            # A rounded significand can carry into an exponent past max float.
            temp = (
                temp_max
                if binary_exponent > float_info.max_exp
                else math.ldexp(significand, binary_exponent)
            )
            temp = min(temp_max, max(temp_min, temp))
            interpolated = True

        proposal_swap = rng.random() < p_swap
        v = -1
        u = -1
        q0 = -1
        q1 = -1
        old_q = -1
        new_q = -1
        if proposal_swap and len(nonempty_qpus) < 2:
            # Preserve swap-only mode semantics (e.g., p_swap == 1.0): when a
            # swap is requested but infeasible, skip the step rather than
            # silently falling back to a load-changing move.
            continue

        if proposal_swap:
            # pick two distinct non-empty QPUs without temporary allocations
            nonempty_count = len(nonempty_qpus)
            i0 = rng.randrange(nonempty_count)
            i1 = rng.randrange(nonempty_count - 1)
            if i1 >= i0:
                i1 += 1
            q0 = nonempty_qpus[i0]
            q1 = nonempty_qpus[i1]
            v = rng.choice(nodes_by_qpu[q0])
            u = rng.choice(nodes_by_qpu[q1])
            # swap assignments
            part[v], part[u] = part[u], part[v]
            # loads unchanged
        else:
            v = rng.randrange(n)
            old_q = part[v]
            # choose a new QPU with free capacity
            new_q_opt = pick_free_qpu_excluding(old_q)
            if new_q_opt is None:
                continue
            new_q = new_q_opt
            part[v] = new_q
            loads[old_q] -= 1
            loads[new_q] += 1

            refresh_free_qpu(old_q)
            refresh_free_qpu(new_q)

        new_score, new_diag = objective(part)

        accept = new_score <= cur_score
        if not accept and new_score[0] == cur_score[0]:
            current, proposed = cur_score[1], new_score[1]
            exponent = (Fraction(current) - Fraction(proposed)) / Fraction(temp)
            cooling = (
                (start_exact, end_exact, step, intervals, temp)
                if interpolated
                else None
            )
            accept = _accept_uphill_move(exponent, rng.random(), cooling=cooling)

        if accept:
            accepted += 1
            cur_score = new_score
            if cur_score < best_score:
                best_score = cur_score
                best_part = list(part)
                best_diag = new_diag
                improved += 1
            if proposal_swap:
                swap_nodes(v, u, q0, q1)
            else:
                move_node(v, old_q, new_q)
        else:
            # revert
            if proposal_swap:
                part[v], part[u] = part[u], part[v]
            else:
                loads[new_q] -= 1
                loads[old_q] += 1
                part[v] = old_q
                refresh_free_qpu(old_q)
                refresh_free_qpu(new_q)

    # The annealing congestion coefficient may activate an objective term
    # that was disabled when TPCCAP selected its initial placement. Placing
    # everything on one QPU needs moves, so it is outside a swap-only search.
    if steps and p_swap < 1.0 and n <= capacity and best_score > (False, 0.0):
        best_part = [best_part[0]] * n
        best_score = (False, 0.0)
        best_diag = _zero_partition_diagnostics()

    part = best_part
    loads = [0] * n_qpus
    for x in part:
        loads[x] += 1
    res = PartitionResult(part=part, cut=cut_weight(weights, part), loads=loads)
    best_obj = best_score[1]
    if isinstance(best_obj, Fraction):
        best_obj = _objective_float(best_obj)
    return (
        res,
        best_diag,
        AnnealDiagnostics(
            steps=steps, accepted=accepted, improved=improved, best_objective=best_obj
        ),
    )


def ebit_partition(
    n: int,
    weights: Mapping[tuple[int, int], float],
    n_qpus: int,
    capacity: int,
    comm_ports_per_qpu: int,
    sp: QpuShortestPaths,
    packets: PacketDecomposition,
    seed: int | None = None,
) -> tuple[PartitionResult, PartitionDiagnostics, AnnealDiagnostics]:
    """QuPort's ``"ebit"`` strategy: TPCCAP-SA priced in EPR pairs.

    Every entry point that accepts ``strategy="ebit"`` partitions through this
    function, so the name means one objective wherever it appears rather than
    one per caller.

    Relative to :func:`tpccap_sa_partition`'s defaults it changes four things:

    - Communication volume is measured in e-bits, so the cut-distance term is
      switched off (``w_dist=0``) rather than added on top of hop-scaled e-bit
      demand (``w_ebit=1``).
    - The boundary-qubit port penalty is dropped (``w_port=0``). At its old
      weight it is about as large as the e-bit count with two comm ports per
      QPU and several times larger with one -- a median of 0.8x and 4x on
      random partitions, up to 11x -- so it competes with the term it was meant
      to bias rather than nudging it. It measures the wrong resource anyway:
      what a cat-entanglement compiler needs a port for is a live cat copy, not
      every boundary qubit. A port shortage can evict copies and consume extra
      EPR pairs in the scheduled plan. The partitioner's packet count assumes
      unconstrained ports.
    - Congestion is kept, but routed from EPR demand rather than gate demand
      (``congestion_source="ebits"``), so it describes the same traffic the
      e-bit term prices.
    - Both stages use the same congestion weight (``w_cong=anneal_w_cong=0.05``),
      because the default fourfold annealing asymmetry was tuned against the
      larger gate-traffic scale.

    Parameters
    ----------
    packets:
        Packet decomposition of the same circuit the weights came from. The
        weights still seed the TPCCAP search and rank candidate QPUs, but the
        objective itself is priced from the packets.
    """
    return tpccap_sa_partition(
        n=n,
        weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
        comm_ports_per_qpu=comm_ports_per_qpu,
        sp=sp,
        seed=seed,
        w_dist=0.0,
        w_port=0.0,
        w_cong=0.05,
        anneal_w_cong=0.05,
        packets=packets,
        w_ebit=1.0,
        congestion_source="ebits",
    )
