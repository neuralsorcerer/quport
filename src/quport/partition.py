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
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from numbers import Integral
from sys import float_info
from typing import Literal, SupportsFloat, SupportsIndex, TypeVar, cast

# The unvalidated e-bit evaluator is used deliberately: the public
# `ebit_objective` re-validates the partition and distance table on every call,
# which the annealing loop invokes thousands of times per run. Inputs are
# validated once at the public partitioner boundary instead.
from quport._validation import _sum_finite_floats, is_boolean
from quport.hypergraph import PacketDecomposition, _ebit_objective_fast
from quport.interaction import cut_weight, degree
from quport.network import (
    UNREACHABLE_DISTANCE,
    QpuShortestPaths,
    RoutingTables,
    _route_exact_link_pairs,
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


def _validate_and_normalize_partition_inputs(
    n: int,
    weights: Mapping[tuple[int, int], float],
    n_qpus: int,
    capacity: int,
) -> dict[tuple[int, int], float]:
    """Validate partitioning inputs and normalize undirected edge weights.

    Returns
    -------
    dict[(i, j), w]
        Canonicalized edge map excluding zero weights and self-loops. Opposite
        orientations stay separate if their sum would lose precision.
    """
    if type(n) is not int:
        raise ValueError("n must be an integer")
    if n < 0:
        raise ValueError("n must be non-negative")
    if type(n_qpus) is not int:
        raise ValueError("n_qpus must be an integer")
    if n_qpus <= 0:
        raise ValueError("n_qpus must be positive")
    if type(capacity) is not int:
        raise ValueError("capacity must be an integer")
    if capacity < 0:
        raise ValueError("capacity must be non-negative")
    if n > n_qpus * capacity:
        raise RuntimeError("Insufficient capacity")
    if not isinstance(weights, Mapping):
        raise ValueError("weights must be a mapping of 2-tuples to numeric values")

    if n == 0:
        if weights:
            raise ValueError("weights must be empty when n == 0")
        return {}

    normalized: dict[tuple[int, int], float] = {}
    for edge, w_raw in weights.items():
        if not isinstance(edge, tuple) or len(edge) != 2:
            raise ValueError("weights keys must be 2-tuples of logical indices")
        u, v = edge
        if type(u) is not int or type(v) is not int:
            raise ValueError("weights keys must contain integer logical indices")
        if u < 0 or v < 0 or u >= n or v >= n:
            raise ValueError("weights contain out-of-range logical indices")
        if is_boolean(w_raw):
            raise ValueError("weights must be numeric values, not booleans")
        try:
            w = float(w_raw)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("weights must be numeric") from None
        if not math.isfinite(w):
            raise ValueError("weights must be finite")
        if w < 0.0:
            raise ValueError("weights must be non-negative")
        if u == v or w == 0.0:
            continue
        a, b = (u, v) if u < v else (v, u)
        previous = normalized.get((a, b))
        if previous is None:
            normalized[(a, b)] = w
            continue
        merged = previous + w
        if merged - max(previous, w) != min(previous, w):
            # With a finite sum, subtracting its larger addend is exact.
            # Keep both contributions when their sum was rounded.
            normalized[(b, a)] = w
        else:
            normalized[(a, b)] = merged

    return normalized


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


def _coerce_finite_float(value: object, *, label: str) -> float:
    """Return a finite float for numeric runtime parameters."""
    if is_boolean(value):
        raise ValueError(f"{label} must be numeric, not boolean")
    try:
        out = float(cast(SupportsFloat | SupportsIndex | str, value))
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
    if seed is not None and (is_boolean(seed) or not isinstance(seed, Integral)):
        raise ValueError("seed must be an integer or None")
    return None if seed is None else int(seed)


def _seeded_rng(seed: object) -> random.Random:
    """A generator for ``seed``, validated by :func:`_validate_seed`."""
    return random.Random(_validate_seed(seed))


def _validate_positive_float(value: object, *, label: str) -> float:
    """Return a finite float that is strictly greater than zero."""
    out = _coerce_finite_float(value, label=label)
    if out <= 0.0:
        raise ValueError(f"{label} must be positive")
    return out


def _validate_nonnegative_float(value: object, *, label: str) -> float:
    """Return a finite float that is greater than or equal to zero."""
    out = _coerce_finite_float(value, label=label)
    if out < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return out


def _validate_probability(value: object, *, label: str) -> float:
    """Return a finite probability in the closed interval [0, 1]."""
    out = _coerce_finite_float(value, label=label)
    if out < 0.0 or out > 1.0:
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
    if type(steps) is not int:
        raise ValueError("steps must be an integer")
    if steps < 0:
        raise ValueError("steps must be non-negative")

    return (
        steps,
        _validate_positive_float(temp0, label="temp0"),
        _validate_positive_float(temp_end, label="temp_end"),
        _validate_probability(p_swap, label="p_swap"),
    )


def _validate_comm_ports_per_qpu(comm_ports_per_qpu: int) -> None:
    """Validate the comm-port count both TPCCAP searches share."""
    if type(comm_ports_per_qpu) is not int:
        raise ValueError("comm_ports_per_qpu must be an integer")
    if comm_ports_per_qpu < 0:
        raise ValueError("comm_ports_per_qpu must be non-negative")


def _validate_tpccap_parameters(
    *,
    comm_ports_per_qpu: int,
    max_passes: int,
    max_candidate_qpus: int,
) -> None:
    """Validate TPCCAP control parameters.

    ``None`` is not a pass count or a candidate count; it fails here like any
    other non-integer rather than inside the search.
    """
    _validate_comm_ports_per_qpu(comm_ports_per_qpu)

    if type(max_passes) is not int:
        raise ValueError("max_passes must be an integer")
    if max_passes < 0:
        raise ValueError("max_passes must be non-negative")

    if type(max_candidate_qpus) is not int:
        raise ValueError("max_candidate_qpus must be an integer")
    if max_candidate_qpus <= 0:
        raise ValueError("max_candidate_qpus must be positive")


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
        _validate_nonnegative_float(w_dist, label="w_dist"),
        _validate_nonnegative_float(w_port, label="w_port"),
        _validate_nonnegative_float(w_cong, label="w_cong"),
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
    return _validate_nonnegative_float(alpha_balance, label="alpha_balance")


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
    normalized_weights = _validate_and_normalize_partition_inputs(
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
    if capacity == 1 or not normalized_weights:
        return [i // capacity for i in range(n)]

    dsu = DSU(n)
    find = dsu.find
    size = dsu.size
    union_roots = dsu.union_roots

    def priority(edge: tuple[int, int]) -> tuple[float | Fraction, int, int]:
        u, v = edge
        weight = normalized_weights[edge]
        reverse = normalized_weights.get((v, u))
        total = weight if reverse is None else Fraction(weight) + Fraction(reverse)
        return -total, u, v

    # Deterministic tie-breaks by edge endpoints avoid dependence on mapping
    # insertion order when multiple edges have equal weights.
    for u, v in sorted(
        (edge for edge in normalized_weights if edge[0] < edge[1]),
        key=priority,
    ):
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        if size[ru] + size[rv] <= capacity:
            union_roots(ru, rv)

    clusters = list(dsu.components().values())
    clusters.sort(key=len, reverse=True)

    part = [-1] * n
    load = [0] * n_qpus

    for cluster in clusters:
        placed = False
        for q in range(n_qpus):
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
                while q_cursor < n_qpus and load[q_cursor] >= capacity:
                    q_cursor += 1
                if q_cursor >= n_qpus:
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
    normalized_weights: Mapping[tuple[int, int], float],
    n_qpus: int,
    capacity: int,
    seed: int | None,
    alpha_balance: float,
) -> tuple[list[int], list[int]]:
    """Balanced greedy partitioning core with pre-normalized weights."""
    if n == 0:
        return [], [0] * n_qpus

    edges = tuple((i, j, weight) for (i, j), weight in normalized_weights.items())
    nbrs = _build_weighted_adjacency(n, edges)
    degrees: Sequence[int | float]
    if _weight_sums_can_lose_small_terms(
        normalized_weights, max_terms=max(map(len, nbrs))
    ):
        _, weighted_edges = _distance_weight_units(edges)
        exact_degrees = [0] * n
        for i, j, weight in weighted_edges:
            exact_degrees[i] += weight
            exact_degrees[j] += weight
        degrees = exact_degrees
    else:
        degrees = degree(normalized_weights, n)
    order = list(range(n))
    order.sort(key=degrees.__getitem__, reverse=True)

    part = [-1] * n
    loads = [0] * n_qpus
    inv_capacity = 1 / capacity

    for v in order:
        best_q = None
        best_score = None

        for q in range(n_qpus):
            if loads[q] >= capacity:
                continue

            intra = 0.0
            for u, w in nbrs[v]:
                if part[u] == q:
                    intra += w

            load_frac = loads[q] * inv_capacity
            score = intra - alpha_balance * load_frac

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

    return refine_local_moves(
        part=part,
        loads=loads,
        nbrs=nbrs,
        capacity=capacity,
        max_passes=8,
        seed=seed,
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

    This has no external deps (unlike METIS) but is strong enough for research baselines.
    """
    normalized_weights = _validate_and_normalize_partition_inputs(
        n=n,
        weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
    )
    alpha = _validate_alpha_balance(alpha_balance)
    part, loads = _balanced_greedy_partition_from_normalized(
        n=n,
        normalized_weights=normalized_weights,
        n_qpus=n_qpus,
        capacity=capacity,
        seed=_validate_seed(seed),
        alpha_balance=alpha,
    )
    return PartitionResult(part=part, cut=cut_weight(weights, part), loads=loads)


def refine_local_moves(
    part: list[int],
    loads: list[int],
    nbrs: list[list[tuple[int, float]]],
    capacity: int,
    max_passes: int = 8,
    seed: int | None = None,
) -> tuple[list[int], list[int]]:
    """Greedy refinement: try moving a vertex to another QPU if it reduces cut."""
    rng = _seeded_rng(seed)
    n = len(part)
    n_qpus = len(loads)
    exact_nbrs = []
    for neighbors in nbrs:
        _, units = _binary_weight_units(float(weight) for _, weight in neighbors)
        exact_nbrs.append(
            tuple((u, unit) for (u, _), unit in zip(neighbors, units, strict=True))
        )

    order = list(range(n))
    for _pass in range(max_passes):
        improved = False
        rng.shuffle(order)

        for v in order:
            old_q = part[v]
            best_q = old_q
            # The cut improves by the increase in internal weight for v.
            # Compare in common integer units so a small edge can distinguish
            # two large gains before a move fills the stronger destination.
            affinity = [0] * n_qpus
            for u, unit in exact_nbrs[v]:
                affinity[part[u]] += unit

            for q, load in enumerate(loads):
                if load < capacity and affinity[q] > affinity[best_q]:
                    best_q = q

            if best_q != old_q:
                # apply move
                part[v] = best_q
                loads[old_q] -= 1
                loads[best_q] += 1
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
    """Express float weights in common integer units before a placement search."""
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
    loads: Iterable[float | Fraction], unroutable: Iterable[float | Fraction]
) -> Fraction:
    return sum((Fraction(load) ** 2 for load in loads), Fraction()) + sum(
        (Fraction(load) * UNREACHABLE_DISTANCE) ** 2 for load in unroutable
    )


def _exact_routed_congestion(
    pairs: Iterable[tuple[int, int, float]],
    sp: QpuShortestPaths,
    tables: RoutingTables,
) -> tuple[Fraction, Fraction]:
    """Keep the demands unrounded through all routing and squaring."""
    routed: list[tuple[int, int, float]] = []
    virtual: dict[tuple[int, int], Fraction] = {}
    for a, b, weight in pairs:
        if a == b or not weight:
            continue
        src, dst = (a, b) if a < b else (b, a)
        if sp.dist[src][dst] >= UNREACHABLE_DISTANCE:
            key = (src, dst)
            virtual[key] = virtual.get(key, Fraction()) + Fraction(weight)
        else:
            routed.append((src, dst, weight))
    loads = _route_exact_link_pairs(routed, tables).values()
    peak = max(
        max(loads, default=Fraction()),
        max(virtual.values(), default=Fraction()) * UNREACHABLE_DISTANCE,
    )
    return _exact_congestion(loads, virtual.values()), peak


def _weight_sums_can_lose_small_terms(
    weights: Mapping[tuple[int, int], float], *, max_terms: int = 1
) -> bool:
    """Detect risk of losing small terms or overflowing a sum of edge weights."""
    largest = max(weights.values(), default=0.0)
    if not largest:
        return False
    smallest = min(weight for weight in weights.values() if weight > 0)
    ceiling = math.frexp(largest)[1] + (max_terms - 1).bit_length()
    return ceiling - math.frexp(smallest)[1] >= float_info.mant_dig - 1 or (
        max_terms > 1 and ceiling >= float_info.max_exp
    )


def _search_score(
    objective: float | Fraction,
    diagnostics: PartitionDiagnostics,
    weights: Mapping[tuple[int, int], float],
    part: list[int],
) -> tuple[bool, float | Fraction]:
    """Rank a placement with a reportable cut before one exceeding float range."""
    # Every cut edge contributes at least once to weighted cut distance.
    if diagnostics.weighted_cut_distance > float_info.max / 2:
        try:
            _sum_finite_floats(
                [float(w) for (i, j), w in weights.items() if part[i] != part[j]]
            )
        except OverflowError:
            return True, objective
    return False, objective


def _search_precision(
    weights: Mapping[tuple[int, int], float],
    sp: QpuShortestPaths,
    w_dist: float,
    w_port: float,
    w_cong: float,
    w_ebit: float,
    congestion_source: CongestionSource,
) -> Literal["auto", "exact"]:
    """Choose one score representation for the search's objective term scales."""
    if (
        w_cong
        and congestion_source == "gates"
        and _weight_sums_can_lose_small_terms(weights)
    ):
        return "exact"
    # Congestion squares the total traffic on each routed link. A tiny edge
    # in an otherwise ordinary graph does not set that term's scale.
    largest_weight = max(weights.values(), default=0.0)
    largest_edge_scale = math.frexp(largest_weight)[1]
    smallest_edge_exponent = math.frexp(min(weights.values(), default=0.0))[1] - 1
    max_distance = int(max(map(max, sp.dist)))
    hop_scale = max_distance.bit_length() - 1
    # Candidate cuts can differ on a small edge while retaining their large
    # edges. Bound the spacing at the sum of those large contributions,
    # since comparing individual edges alone misses rounded ties in the sum.
    distance_scales = (
        (
            smallest_edge_exponent + 1,
            largest_edge_scale
            + (max_distance - 1).bit_length()
            + (len(weights) - 1).bit_length(),
        )
        if w_dist and largest_weight and max_distance
        else ()
    )
    congestion_scales: tuple[int, ...] = (
        ((2 * largest_edge_scale,) if largest_weight else ())
        if congestion_source == "gates"
        else (0,)
    )
    if congestion_scales and max_distance == UNREACHABLE_DISTANCE:
        congestion_scales += (congestion_scales[-1] + 2 * hop_scale,)
    congestion_floor = None
    n_qpus = len(sp.dist)
    if w_cong and n_qpus > 1:
        # Even if ECMP spreads one demand over every possible link, the
        # sum of squared loads is at least demand**2 / number of links.
        max_links = n_qpus * (n_qpus - 1) // 2
        link_exponent = (max_links - 1).bit_length()
        if congestion_source == "ebits":
            congestion_floor = -link_exponent
        elif largest_weight:
            congestion_floor = 2 * smallest_edge_exponent - link_exponent
            # Either the raw congestion or its weighted contribution can
            # leave the normal range. The squared total routed load is an
            # upper bound, including the load on virtual unreachable links.
            traffic_ceiling = largest_edge_scale + (len(weights) - 1).bit_length()
            hop_ceiling = (max_distance - 1).bit_length()
            coefficient_ceiling = max(0, math.frexp(w_cong)[1])
            if (
                congestion_floor < float_info.min_exp - 1
                or 2 * (traffic_ceiling + hop_ceiling) + coefficient_ceiling
                >= float_info.max_exp
            ):
                return "exact"

    scales: list[int] = []
    for coefficient, exponents, floor in (
        (w_dist, distance_scales, smallest_edge_exponent if distance_scales else None),
        (w_cong, congestion_scales, congestion_floor),
        (w_port, (0,), 0),
        (w_ebit, (0,), 0),
    ):
        if coefficient:
            coefficient_exponent = math.frexp(coefficient)[1]
            if floor is not None and coefficient_exponent + floor < float_info.min_exp:
                # A positive term can lose its ordering or round all the
                # way to zero even when it is the only term in the score.
                return "exact"
            scales.extend(coefficient_exponent + exponent for exponent in exponents)
    if scales and max(scales) - min(scales) >= float_info.mant_dig - 1:
        # A candidate can eliminate a smaller term entirely, so choose the
        # precision before evaluating any candidate.
        return "exact"
    return "auto"


def _ecmp_has_nondyadic_shares(tables: RoutingTables) -> bool:
    """Detect when a shortest-path share can have an odd denominator factor."""
    if tables.mode != "ecmp":
        return False
    for source, distances in enumerate(tables.dist):
        counts = [0] * tables.n
        counts[source] = 1
        pending = [source]
        # Visit each hop layer after all shortest paths reaching it have
        # been counted. Dividing by a power of two keeps every share binary.
        for node in pending:
            paths = counts[node]
            if paths & (paths - 1):
                return True
            for neighbor in tables.neighbors[node]:
                if distances[neighbor] == distances[node] + 1:
                    if not counts[neighbor]:
                        pending.append(neighbor)
                    counts[neighbor] += paths
    return False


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

    @cached_property
    def ecmp_has_nondyadic_shares(self) -> bool:
        return _ecmp_has_nondyadic_shares(self.tables)


def _prepare_objective_inputs(
    normalized_weights: Mapping[tuple[int, int], float],
    n: int,
    n_qpus: int,
    sp: QpuShortestPaths,
    congestion_routing: Literal["single_path", "ecmp"],
) -> _ObjectiveInputs:
    """Validate the partition-independent objective inputs exactly once.

    Edges are materialised in the mapping's own iteration order, which is the
    order the streaming validator would have yielded them in, so accumulation
    rounds identically.
    """
    edges = tuple(
        (i, j, float(w))
        for (i, j), w in normalized_weights.items()
        if i != j and w != 0.0
    )
    distance_scale, distance_edges = _distance_weight_units(edges)
    return _ObjectiveInputs(
        edges=edges,
        distance_edges=distance_edges,
        distance_scale=distance_scale,
        distances=[list(map(int, row)) for row in sp.dist],
        n_logical=n,
        tables=prepare_routing_tables(sp, n_qpus, congestion_routing),
        congestion_can_erase_demand=_weight_sums_can_lose_small_terms(
            normalized_weights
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
    if precision == "auto" and w_cong and congestion_routing == "ecmp":
        if prepared is None:
            tables = prepare_routing_tables(sp, n_qpus, congestion_routing)
            nondyadic = _ecmp_has_nondyadic_shares(tables)
        else:
            nondyadic = prepared.ecmp_has_nondyadic_shares
        if nondyadic:
            # Use one representation for the whole search: rounding either
            # routes or scores before a comparison can reverse its ordering.
            precision = "exact"

    # Fold the hop weights and the objective coefficient into integer units
    # before rounding, including when the unscaled diagnostic would overflow.
    if prepared is None:
        distance_scale, distance_edges = _distance_weight_units(
            tuple((i, j, float(w)) for (i, j), w in weights.items())
        )
        distances = [list(map(int, row)) for row in sp.dist]
    else:
        distance_scale, distance_edges = (
            prepared.distance_scale,
            prepared.distance_edges,
        )
        distances = prepared.distances
    total_units = 0
    for i, j, units in distance_edges:
        qi, qj = part[i], part[j]
        if qi != qj:
            total_units += units * distances[qi][qj]

    wcd = _round_nonnegative_ratio(total_units, distance_scale)
    coefficient_numerator, coefficient_denominator = w_dist.as_integer_ratio()
    distance_numerator = total_units * coefficient_numerator
    distance_denominator = distance_scale * coefficient_denominator
    distance_term = _round_nonnegative_ratio(distance_numerator, distance_denominator)

    # Port pressure (boundary unique counts)
    if prepared is None:
        boundary = compute_boundary_counts(weights, part, n_qpus)
    else:
        boundary = accumulate_boundary_counts(
            prepared.edges, part, n_qpus, prepared.n_logical
        )
    port_overflow_l2 = 0.0
    for q in range(n_qpus):
        overflow = max(0, boundary[q] - comm_ports_per_qpu)
        port_overflow_l2 += float(overflow * overflow)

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
            edges = (
                ((i, j, float(w)) for (i, j), w in weights.items())
                if prepared is None
                else prepared.edges
            )
            pairs = ((part[i], part[j], weight) for i, j, weight in edges)
        else:
            pairs = (
                (a, b, row[b])
                for a, row in enumerate(ebit_traffic)
                for b in range(a + 1, n_qpus)
                if row[b]
            )
        routing = tables or prepare_routing_tables(sp, n_qpus, congestion_routing)
        return _exact_routed_congestion(pairs, sp, routing)

    exact_metrics = None
    wide_weights = (
        _weight_sums_can_lose_small_terms(weights)
        if prepared is None
        else prepared.congestion_can_erase_demand
    )
    if (precision == "exact" and w_cong) or (
        ebit_traffic is None and (wide_weights or wcd > float_info.max / 2)
    ):
        exact_metrics = exact_route()
        congestion_term = _objective_float(Fraction(w_cong) * exact_metrics[0])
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
            + Fraction(w_port) * Fraction(port_overflow_l2)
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


def _validate_sp_dimensions(
    sp: QpuShortestPaths, n_qpus: int, *, check_routes: bool = False
) -> None:
    """Validate shortest-path tables for shape and basic metric consistency."""
    if not isinstance(sp, QpuShortestPaths):
        raise ValueError("sp must be a QpuShortestPaths")
    if len(sp.dist) != n_qpus or len(sp.next_hop) != n_qpus:
        raise ValueError("shortest-path dimensions do not match n_qpus")

    for row in sp.dist:
        if len(row) != n_qpus:
            raise ValueError("shortest-path dimensions do not match n_qpus")
        for distance in row:
            if is_boolean(distance) or not isinstance(distance, Integral):
                raise ValueError("shortest-path distances must contain integers")
            if distance < 0:
                raise ValueError("shortest-path distances must be non-negative")
            if distance > UNREACHABLE_DISTANCE:
                raise ValueError("shortest-path distance exceeds the unreachable value")

    for i in range(n_qpus):
        if sp.dist[i][i] != 0:
            raise ValueError("shortest-path distance diagonal must be zero")
        for j in range(i + 1, n_qpus):
            if sp.dist[i][j] != sp.dist[j][i]:
                raise ValueError("shortest-path distances must be symmetric")
            if sp.dist[i][j] == 0:
                raise ValueError(
                    "shortest-path distances between distinct QPUs must be positive"
                )

    for i, row in enumerate(sp.next_hop):
        if len(row) != n_qpus:
            raise ValueError("shortest-path dimensions do not match n_qpus")
        for j, hop in enumerate(row):
            if type(hop) is not int:
                raise ValueError("shortest-path next_hop must contain integers")
            if hop < -1 or hop >= n_qpus:
                raise ValueError("shortest-path next_hop contains invalid indices")
            if i == j and hop not in (-1, i):
                raise ValueError("shortest-path next_hop diagonal must be -1 or self")
            if check_routes and i != j:
                distance = sp.dist[i][j]
                if distance == UNREACHABLE_DISTANCE:
                    consistent = hop == -1
                else:
                    consistent = (
                        hop >= 0
                        and sp.dist[i][hop] == 1
                        and sp.dist[hop][j] == distance - 1
                    )
                if not consistent:
                    raise ValueError("shortest-path next_hop must agree with distances")

    if check_routes:
        # A next hop can agree with its declared distance while the matrix
        # still hides a shorter path or falsely disconnects part of the graph.
        prepare_routing_tables(sp, n_qpus, "ecmp")


def _tpccap_partition_from_normalized(
    n: int,
    normalized_weights: Mapping[tuple[int, int], float],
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
    rng = _seeded_rng(seed)

    part, loads = _balanced_greedy_partition_from_normalized(
        n=n,
        normalized_weights=normalized_weights,
        n_qpus=n_qpus,
        capacity=capacity,
        seed=seed,
        alpha_balance=0.25,
    )

    prepared = _prepare_objective_inputs(
        normalized_weights, n, n_qpus, sp, congestion_routing
    )
    nbrs = _build_weighted_adjacency(n, prepared.distance_edges)
    precision = _search_precision(
        normalized_weights, sp, w_dist, w_port, w_cong, w_ebit, congestion_source
    )

    best_obj, best_diag = _objective_tpccap(
        weights=normalized_weights,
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
        precision=precision,
    )
    best_score = _search_score(best_obj, best_diag, report_weights, part)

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

    order = list(range(n))
    for _pass in range(max_passes):
        improved = False
        rng.shuffle(order)

        for v in order:
            old_q = part[v]
            cands = candidate_qpus(v)
            best_q = old_q
            best_here_score = best_score
            best_here_diag = best_diag

            for q in cands:
                part[v] = q
                loads[old_q] -= 1
                loads[q] += 1

                obj, diag = _objective_tpccap(
                    weights=normalized_weights,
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
                    precision=precision,
                )
                score = _search_score(obj, diag, report_weights, part)

                loads[q] -= 1
                loads[old_q] += 1
                part[v] = old_q

                if score < best_here_score:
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

        if not improved:
            break

    if max_passes and n <= capacity and best_score > (False, 0.0):
        # Every objective term is nonnegative and vanishes when all qubits
        # share a QPU. A sequence of improving single-qubit moves may be
        # unable to reach that placement from the balanced seed.
        qpu = part[0]
        return (
            [qpu] * n,
            [n if i == qpu else 0 for i in range(n_qpus)],
            _zero_partition_diagnostics(),
        )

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
        All-pairs shortest paths on the QPU-level interconnect.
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
    candidates whose cut exceeds that range.
    """
    _validate_tpccap_parameters(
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
    w_ebit_value = _validate_nonnegative_float(w_ebit, label="w_ebit")
    normalized_weights = _validate_and_normalize_partition_inputs(
        n=n,
        weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
    )
    _validate_sp_dimensions(
        sp, n_qpus, check_routes=congestion_routing == "single_path"
    )
    packets_value = _validate_packets(packets, n=n)
    congestion_source = _validate_congestion_source(
        congestion_source, packets=packets_value
    )
    seed_value = _validate_seed(seed)
    if n == 0:
        return _empty_partition_result(n_qpus), _zero_partition_diagnostics()

    part, loads, diagnostics = _tpccap_partition_from_normalized(
        n=n,
        normalized_weights=normalized_weights,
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
    _validate_comm_ports_per_qpu(comm_ports_per_qpu)
    w_dist, w_port, w_cong = _validate_tpccap_objective_parameters(
        w_dist=w_dist,
        w_port=w_port,
        w_cong=w_cong,
        congestion_routing="ecmp",
    )
    if anneal_w_cong is not None:
        anneal_w_cong = _validate_nonnegative_float(
            anneal_w_cong, label="anneal_w_cong"
        )
    w_ebit = _validate_nonnegative_float(w_ebit, label="w_ebit")
    normalized_weights = _validate_and_normalize_partition_inputs(
        n=n,
        weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
    )
    _validate_sp_dimensions(sp, n_qpus)
    packets = _validate_packets(packets, n=n)
    congestion_source = _validate_congestion_source(congestion_source, packets=packets)
    if n == 0:
        return (
            _empty_partition_result(n_qpus),
            _zero_partition_diagnostics(),
            AnnealDiagnostics(steps=steps, accepted=0, improved=0, best_objective=0.0),
        )

    part, loads, _ = _tpccap_partition_from_normalized(
        n=n,
        normalized_weights=normalized_weights,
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
    prepared = _prepare_objective_inputs(normalized_weights, n, n_qpus, sp, "ecmp")
    precision = _search_precision(
        normalized_weights, sp, w_dist, w_port, anneal_cong, w_ebit, congestion_source
    )

    def objective(
        part_: list[int],
    ) -> tuple[tuple[bool, float | Fraction], PartitionDiagnostics]:
        value, diagnostics = _objective_tpccap(
            weights=normalized_weights,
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
            precision=precision,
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

    log_start, log_end = math.log(temp0), math.log(temp_end)
    log_min, log_max = min(log_start, log_end), max(log_start, log_end)
    for step in range(steps):
        # Interpolate the logarithms: the ratio of two positive finite
        # temperatures can still overflow or underflow.
        if step == steps - 1:
            temp = temp_end
        elif step == 0:
            temp = temp0
        else:
            fraction = step / (steps - 1)
            log_temp = log_start + fraction * (log_end - log_start)
            temp = math.exp(min(log_max, max(log_min, log_temp)))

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
            exponent = (
                _objective_float(
                    (Fraction(current) - Fraction(proposed)) / Fraction(temp)
                )
                if isinstance(current, Fraction) or isinstance(proposed, Fraction)
                else (current - proposed) / temp
            )
            accept = rng.random() < math.exp(exponent)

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
    # that was disabled when TPCCAP selected its initial placement.
    if steps and n <= capacity and best_score > (False, 0.0):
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
