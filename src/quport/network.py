# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""QPU-level interconnect modeling utilities.

This module provides a lightweight graph model of the *inter-QPU* network.

Why this exists
--------------
Qiskit's :class:`~qiskit.transpiler.CouplingMap` describes connectivity between
*physical qubits* (directed). For multi-QPU research, it is useful to also
reason about connectivity at the *QPU* level, for example:

- distance-aware partitioning (prefer cuts between closer QPUs)
- congestion estimation on limited-degree topologies
- comm-port pressure (how many boundary qubits compete for limited ports)

All routines here are dependency-free and designed for n_qpus ~ O(10..100).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field
from fractions import Fraction
from sys import float_info
from typing import Literal, cast, get_args

from quport._validation import (
    _coerce_binary_weight,
    _is_integral_index,
    _is_negative_number,
    _sum_finite_weights,
    _validate_interaction_weight,
    is_boolean,
)
from quport.config import InterTopology, MultiQPUConfig

QpuEdge = tuple[int, int]  # undirected edge (min, max)

# Finite sentinel used by all-pairs shortest paths for disconnected QPU pairs.
UNREACHABLE_DISTANCE = 10**9

_SUPPORTED_INTER_TOPOLOGIES = frozenset(get_args(InterTopology))


def _is_nonstring_sequence(value: object) -> bool:
    """Return True when value is a sequence suitable for index-based rows."""
    # Exclude string-like/buffer containers that are technically sequences but
    # semantically not valid adjacency/next-hop rows.
    return isinstance(value, Sequence) and not isinstance(
        value, str | bytes | bytearray | memoryview
    )


def _as_nonstring_sequence(value: object, *, label: str) -> Sequence[object]:
    """Validate and return a sequence while excluding string-like containers."""
    if not _is_nonstring_sequence(value):
        raise ValueError(f"{label} must be a sequence of rows")
    return cast(Sequence[object], value)


def _coerce_int(value: object, *, label: str) -> int:
    """Coerce runtime config values to ints with strict typing."""
    if type(value) is bool:
        raise ValueError(f"{label} must be an integer, not boolean")
    if not _is_integral_index(value):
        raise ValueError(f"{label} must be an integer")
    return int(value)


def _require_nonnegative_int(value: object, *, label: str) -> int:
    """Coerce and require a non-negative integer."""
    out = _coerce_int(value, label=label)
    if out < 0:
        raise ValueError(f"{label} must be non-negative")
    return out


def _clamp_nonnegative_int(value: object, *, label: str) -> int:
    """Coerce to int and clamp negatives to zero."""
    return max(0, _coerce_int(value, label=label))


def build_qpu_graph(cfg: MultiQPUConfig) -> list[list[int]]:
    """Build an undirected adjacency list for the inter-QPU network."""
    n = _require_nonnegative_int(cfg.n_qpus, label="n_qpus")
    comm_qubits_per_qpu = _require_nonnegative_int(
        cfg.comm_qubits_per_qpu, label="comm_qubits_per_qpu"
    )
    adj_sets: list[set[int]] = [set() for _ in range(n)]

    def add_all_to_all() -> None:
        for u in range(n):
            for v in range(u + 1, n):
                add(u, v)

    def add(u: int, v: int) -> None:
        if u == v:
            return
        adj_sets[u].add(v)
        adj_sets[v].add(u)

    topo = cfg.inter_topology
    if not isinstance(topo, str) or topo not in _SUPPORTED_INTER_TOPOLOGIES:
        raise ValueError(f"Unknown inter_topology={topo}")

    if comm_qubits_per_qpu == 0 or n <= 1:
        return [sorted(neighbors) for neighbors in adj_sets]

    if topo in ("switch", "mesh"):
        # All-to-all at QPU level
        add_all_to_all()

    elif topo == "ring":
        for u in range(n):
            add(u, (u + 1) % n)

    elif topo == "degree_d":
        # Circulant ring-lattice approximation with bounded degree.
        #
        # For even target degrees, connect k neighbors on each side (2k total).
        # For odd target degrees on even n, add a diametric matching edge to
        # realize the extra +1 degree exactly.
        target_degree = _clamp_nonnegative_int(cfg.inter_degree, label="inter_degree")
        max_degree = n - 1
        d = min(target_degree, max_degree)

        # Fast path: requested degree saturates the graph to complete.
        if d == max_degree:
            add_all_to_all()
        elif d > 0:
            k = min(d // 2, (n - 1) // 2)
            for u in range(n):
                for step in range(1, k + 1):
                    add(u, (u + step) % n)

            # Odd regular ring-lattice is only exactly realizable when n is even.
            if d % 2 == 1 and n % 2 == 0:
                half = n // 2
                for u in range(half):
                    add(u, u + half)

    elif topo == "clos":
        # QPU-level abstraction of the Clos approximation used in architecture.py.
        # With at least two comm ports per QPU, port0 provides within-pod links and
        # port1 provides spine links across all QPUs, which is all-to-all at the
        # QPU level.  With only one comm port, architecture.py deliberately falls
        # back to a ring, so the analysis graph must do the same.
        if comm_qubits_per_qpu < 2:
            for u in range(n):
                add(u, (u + 1) % n)
        else:
            add_all_to_all()

    elif topo == "fat_tree":
        # Lightweight k-ary fat-tree style approximation at QPU level.
        #
        # We do not model switches as explicit nodes; instead we create a 3-tier graph:
        # - edge layer: groups of size g (pods) fully connect to an implicit ToR
        # - aggregation layer: ToRs connect to aggregation nodes
        # - core layer: aggregation nodes connect to cores
        #
        # The resulting QPU graph has multiple short paths and good path diversity,
        # capturing key scheduling/congestion behaviors.
        #
        # Parameters are derived from n; override by editing config if desired.
        g = max(2, round(math.sqrt(n)))
        pods = (n + g - 1) // g

        # Connect QPUs within each pod densely (models in-pod switching)
        for p in range(pods):
            start = p * g
            end = min(n, (p + 1) * g)
            for u in range(start, end):
                for v in range(u + 1, end):
                    add(u, v)

        # Add sparse inter-pod connectivity (models core/aggregation)
        reps = [min(p * g, n - 1) for p in range(pods)]
        for i in range(pods):
            add(reps[i], reps[(i + 1) % pods])
        if pods >= 4:
            for i in range(pods):
                add(reps[i], reps[(i + 2) % pods])

    # normalize ordering
    return [sorted(neighbors) for neighbors in adj_sets]


def _normalize_partition_inputs(
    weights: Mapping[tuple[int, int], float], part: list[int], n_qpus: int
) -> tuple[list[int], int]:
    n_qpus = _coerce_int(n_qpus, label="n_qpus")
    if n_qpus <= 0:
        raise ValueError("n_qpus must be positive")
    if not isinstance(weights, Mapping):
        raise ValueError("weights must be a mapping of 2-tuples to numeric values")
    invalid_part = "part must be a sequence of integer QPU indices"
    if isinstance(part, str | bytes | bytearray | Mapping | Set):
        raise ValueError(invalid_part)
    try:
        labels = iter(part)
    except TypeError:
        raise ValueError(invalid_part) from None
    assignments: list[int] = []
    for idx, qpu in enumerate(labels):
        if not _is_integral_index(qpu):
            raise ValueError(
                f"partition assignment must be an integer at logical qubit {idx}: {qpu}"
            )
        index = int(qpu)
        if index < 0 or index >= n_qpus:
            raise ValueError(
                f"partition assignment out of range at logical qubit {idx}: {qpu}"
            )
        assignments.append(index)
    return assignments, n_qpus


def _iter_validated_positive_weight_edges(
    weights: Mapping[tuple[int, int], float],
    *,
    part_len: int,
) -> Iterator[tuple[int, int, float]]:
    """Yield validated positive non-self-loop logical edges.

    Emits edges as provided by ``weights`` (orientation preserved). The helper is
    shared by callers that either need orientation-preserving iteration or their
    own aggregation strategy.
    """
    if part_len <= 0:
        if weights:
            raise ValueError("partition cannot be empty when weights are provided")
        return

    for edge, w_raw in weights.items():
        if not isinstance(edge, tuple) or len(edge) != 2:
            raise ValueError("weights keys must be 2-tuples of logical indices")
        i_raw, j_raw = edge
        if not _is_integral_index(i_raw) or not _is_integral_index(j_raw):
            raise ValueError("weights keys must contain integer logical indices")
        i, j = int(i_raw), int(j_raw)
        if i < 0 or j < 0:
            raise ValueError("weights contain negative logical index")
        if i >= part_len or j >= part_len:
            raise ValueError("partition length is smaller than max logical index")
        w = _validate_interaction_weight(w_raw)
        if w == 0.0 or i == j:
            continue
        yield i, j, w


@dataclass(frozen=True)
class QpuShortestPaths:
    """All-pairs shortest path result for an undirected unweighted QPU graph."""

    dist: list[list[int]]
    next_hop: list[list[int]]
    adj: list[list[int]] | None = None

    def path(self, src: int, dst: int) -> list[int]:
        """Return one shortest path from src to dst (inclusive).

        Return an empty list for an unreachable destination. Raise when the
        route is incomplete or disagrees with the recorded distance or graph.
        """
        next_hop = self.next_hop
        if not _is_nonstring_sequence(next_hop):
            raise ValueError("shortest-path next_hop must be a sequence of rows")
        n = len(next_hop)
        if not _is_integral_index(src) or not _is_integral_index(dst):
            raise ValueError("src and dst must be integer QPU indices")
        src, dst = int(src), int(dst)
        if src < 0 or dst < 0 or src >= n or dst >= n:
            raise ValueError("src and dst must be valid QPU indices")

        adjacency = self.adj
        if adjacency is not None and (
            not _is_nonstring_sequence(adjacency) or len(adjacency) != n
        ):
            raise ValueError("shortest-path adjacency dimensions are inconsistent")
        if not _is_nonstring_sequence(self.dist) or len(self.dist) != n:
            raise ValueError("shortest-path distance dimensions are inconsistent")
        distance_row = self.dist[src]
        if not _is_nonstring_sequence(distance_row) or len(distance_row) != n:
            raise ValueError("shortest-path distance dimensions are inconsistent")
        expected_length = _require_nonnegative_int(
            distance_row[dst], label="shortest-path distance"
        )

        out = [src]
        cur = src
        for _ in range(n):
            if cur == dst:
                if len(out) - 1 != expected_length:
                    raise ValueError(
                        "shortest-path next_hop does not match the recorded distance"
                    )
                if adjacency is not None:
                    _require_no_shorter_graph_path(adjacency, src, dst, len(out) - 1)
                return out
            row = next_hop[cur]
            if not _is_nonstring_sequence(row):
                raise ValueError("shortest-path next_hop rows must be sequences")
            if len(row) != n:
                raise ValueError("shortest-path next_hop dimensions are inconsistent")
            hop = row[dst]
            if not _is_integral_index(hop):
                raise ValueError("shortest-path next_hop must contain integer indices")
            nxt = int(hop)
            if nxt == -1:
                if expected_length < UNREACHABLE_DISTANCE:
                    raise ValueError(
                        "shortest-path next_hop ends before reaching a connected QPU"
                    )
                if adjacency is not None:
                    _require_no_shorter_graph_path(
                        adjacency, src, dst, UNREACHABLE_DISTANCE
                    )
                if cur != src:
                    raise ValueError(
                        "shortest-path next_hop starts a route to an unreachable QPU"
                    )
                return []
            if nxt < -1 or nxt >= n:
                raise ValueError("shortest-path next_hop contains invalid indices")
            if adjacency is not None and not (
                _has_graph_neighbor(adjacency[cur], nxt)
                and _has_graph_neighbor(adjacency[nxt], cur)
            ):
                raise ValueError(
                    f"shortest-path next_hop uses link ({cur}, {nxt}), "
                    "which is missing from the graph"
                )
            out.append(nxt)
            cur = nxt

        raise ValueError("shortest-path next_hop contains a cycle")


def _has_graph_neighbor(row: Sequence[int], neighbor: int) -> bool:
    return _is_nonstring_sequence(row) and any(
        _is_integral_index(index) and int(index) == neighbor for index in row
    )


def _require_no_shorter_graph_path(
    adjacency: Sequence[Sequence[int]], src: int, dst: int, recorded: int
) -> None:
    """Check for a shortcut, stopping before the recorded distance."""
    if recorded <= 1:
        return
    n = len(adjacency)
    seen = {src}
    frontier = [src]
    for length in range(1, min(recorded, n)):
        following: list[int] = []
        for node in frontier:
            row = adjacency[node]
            if not _is_nonstring_sequence(row):
                raise ValueError("shortest-path adjacency rows must be sequences")
            for raw_neighbor in row:
                if not _is_integral_index(raw_neighbor):
                    raise ValueError("shortest-path adjacency contains invalid indices")
                neighbor = int(raw_neighbor)
                if not 0 <= neighbor < n:
                    raise ValueError("shortest-path adjacency contains invalid indices")
                if neighbor == dst:
                    raise ValueError(
                        f"shortest-path distance {recorded} between QPU {src} and {dst} "
                        f"does not match the graph's distance ({length})"
                    )
                if neighbor not in seen:
                    seen.add(neighbor)
                    following.append(neighbor)
        if not following:
            break
        frontier = following


def all_pairs_shortest_paths(adj: list[list[int]]) -> QpuShortestPaths:
    """Compute all-pairs shortest paths using repeated BFS (unweighted)."""
    norm_adj = _normalize_undirected_adjacency(adj)
    n = len(norm_adj)
    inf = UNREACHABLE_DISTANCE
    dist = [[inf] * n for _ in range(n)]
    nxt = [[-1] * n for _ in range(n)]

    from collections import deque

    for s in range(n):
        dist_s = dist[s]
        nxt_s = nxt[s]
        dist_s[s] = 0
        nxt_s[s] = s
        q = deque([s])
        while q:
            u = q.popleft()
            dist_u = dist_s[u]
            first_hop = nxt_s[u]
            for v in norm_adj[u]:
                if dist_s[v] == inf:
                    dist_s[v] = dist_u + 1
                    nxt_s[v] = v if u == s else first_hop
                    q.append(v)

    return QpuShortestPaths(
        dist=dist, next_hop=nxt, adj=[list(row) for row in norm_adj]
    )


def _normalize_undirected_adjacency(
    adj: Sequence[Sequence[int]],
    *,
    label: str = "adjacency",
) -> list[tuple[int, ...]]:
    """Validate and normalize an undirected adjacency list.

    - enforces top-level sequence type
    - enforces row sequence type
    - normalizes integral indices to Python integers and rejects bool
    - enforces index bounds
    - removes self loops and duplicates
    - enforces undirected symmetry
    """
    if not _is_nonstring_sequence(adj):
        raise ValueError(f"{label} must be a sequence of rows")

    n = len(adj)
    normalized: list[set[int]] = [set() for _ in range(n)]

    for u, row in enumerate(adj):
        if not _is_nonstring_sequence(row):
            raise ValueError(f"{label} rows must be sequences")
        for index in row:
            if not _is_integral_index(index):
                raise ValueError(f"{label} must contain integer indices")
            v = int(index)
            if v < 0 or v >= n:
                raise ValueError(f"{label} contains invalid indices")
            if v == u:
                continue
            normalized[u].add(v)

    for u, nbrs in enumerate(normalized):
        for v in nbrs:
            if u not in normalized[v]:
                raise ValueError(f"{label} must be symmetric for undirected graphs")

    return [tuple(sorted(nbrs)) for nbrs in normalized]


def _validate_square_rows(
    rows: Sequence[object],
    n: int,
    *,
    label: str,
    dimensions_error: str,
) -> list[Sequence[object]]:
    """Validate that rows is an n x n matrix of non-string sequences."""
    if len(rows) != n:
        raise ValueError(dimensions_error)

    validated_rows: list[Sequence[object]] = []
    for row in rows:
        if not _is_nonstring_sequence(row):
            raise ValueError(f"{label} rows must be sequences")
        row_seq = cast(Sequence[object], row)
        if len(row_seq) != n:
            raise ValueError(dimensions_error)
        validated_rows.append(row_seq)
    return validated_rows


def _coerce_traffic_value(value: object) -> int | float:
    """Validate a traffic entry without losing precision in integer demands."""
    if is_boolean(value):
        raise ValueError("traffic matrix must contain numeric values, not booleans")
    try:
        out = _coerce_binary_weight(value, allow_text=False)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("traffic matrix must contain numeric values") from None
    if not math.isfinite(out):
        raise ValueError("traffic matrix must contain finite values")
    return out


def compute_traffic_matrix(
    weights: Mapping[tuple[int, int], float], part: list[int], n_qpus: int
) -> list[list[float]]:
    """Compute symmetric QPU-to-QPU traffic matrix from a logical partition.

    traffic[a][b] is the total 2Q interaction weight between logical qubits
    assigned to QPU a and those assigned to QPU b (a != b). Diagonal is 0.
    """
    part, n_qpus = _normalize_partition_inputs(weights, part, n_qpus)
    traffic = [[0.0] * n_qpus for _ in range(n_qpus)]
    if not weights:
        return traffic

    accumulate_traffic(
        _iter_validated_positive_weight_edges(weights, part_len=len(part)),
        part,
        traffic,
    )
    return traffic


def accumulate_traffic(
    edges: Iterable[tuple[int, int, float]],
    part: Sequence[int],
    traffic: list[list[float]],
) -> None:
    """Add already-validated weighted edges into a QPU traffic matrix.

    Split out so a caller that has validated its edges once -- the partition
    search evaluates thousands of candidates against one fixed edge set -- can
    reuse them instead of re-validating every edge on every evaluation. Each
    QPU pair's weights are summed together before rounding into the matrix.
    If any sum overflows, the matrix is left unchanged. Repeated references to
    the same row are copied before a successful update.
    """
    by_source: list[dict[int, list[float]]] = [{} for _ in traffic]
    for i, j, w in edges:
        a, b = part[i], part[j]
        if a == b or w == 0.0:
            continue
        if a > b:
            a, b = b, a
        by_source[a].setdefault(b, []).append(w)

    updates: list[tuple[int, int, float, float]] = []
    for a, by_destination in enumerate(by_source):
        for b, weights in by_destination.items():
            try:
                # Compare normalized numbers so a NumPy integer is not rounded
                # to a float by equality before deciding whether to reuse a sum.
                previous_forward = _coerce_binary_weight(traffic[a][b])
                previous_backward = _coerce_binary_weight(traffic[b][a])
                forward = _sum_finite_weights(
                    [previous_forward, *weights] if previous_forward else weights
                )
                backward = (
                    forward
                    if previous_backward == previous_forward
                    else _sum_finite_weights([previous_backward, *weights])
                )
            except OverflowError:
                raise ValueError(
                    f"traffic between QPU {a} and {b} must be finite"
                ) from None
            if not math.isfinite(forward) or not math.isfinite(backward):
                raise ValueError(f"traffic between QPU {a} and {b} must be finite")
            updates.append((a, b, forward, backward))

    if not updates:
        return

    # A matrix built by repeating one list can be valid until the first
    # write. Separate repeated row references before changing any cells.
    row_ids: set[int] = set()
    copies: list[tuple[int, list[float]]] = []
    for index, row in enumerate(traffic):
        identity = id(row)
        if identity in row_ids:
            copies.append((index, row.copy()))
        row_ids.add(identity)
    for index, row in copies:
        traffic[index] = row

    for a, b, forward, backward in updates:
        traffic[a][b], traffic[b][a] = forward, backward


def compute_boundary_counts(
    weights: Mapping[tuple[int, int], float], part: list[int], n_qpus: int
) -> list[int]:
    """Count boundary logical qubits per QPU.

    A logical qubit is a boundary qubit for its QPU if it has at least one
    interaction edge to a qubit in another QPU.
    """
    part, n_qpus = _normalize_partition_inputs(weights, part, n_qpus)
    if not weights:
        return [0] * n_qpus

    part_len = len(part)
    return accumulate_boundary_counts(
        _iter_validated_positive_weight_edges(weights, part_len=part_len),
        part,
        n_qpus,
        part_len,
    )


def accumulate_boundary_counts(
    edges: Iterable[tuple[int, int, float]],
    part: Sequence[int],
    n_qpus: int,
    part_len: int,
) -> list[int]:
    """Count boundary qubits per QPU from already-validated weighted edges.

    The counterpart of :func:`accumulate_traffic`, split out for the same
    reason: the partition search re-scores one fixed edge set many times.
    """
    # Track boundary membership per logical qubit with O(1) checks and compact
    # storage (0/1 byte markers).
    is_boundary = bytearray(part_len)
    counts = [0] * n_qpus
    for i, j, w in edges:
        a, b = part[i], part[j]
        if a == b or w == 0.0:
            continue
        if not is_boundary[i]:
            is_boundary[i] = 1
            counts[a] += 1
        if not is_boundary[j]:
            is_boundary[j] = 1
            counts[b] += 1
    return counts


def _validate_distance_matrix(
    dist: object,
    *,
    n: int,
) -> list[list[int]]:
    """Validate a shortest-path distance matrix."""
    dist_rows = _as_nonstring_sequence(dist, label="shortest-path")
    dist_matrix_raw = _validate_square_rows(
        dist_rows,
        n,
        label="shortest-path",
        dimensions_error="shortest-path dimensions do not match traffic matrix",
    )
    dist_matrix: list[list[int]] = []
    max_finite_distance = n - 1
    unreachable = UNREACHABLE_DISTANCE
    for row_idx, dist_row in enumerate(dist_matrix_raw):
        out_row: list[int] = []
        for col_idx, d in enumerate(dist_row):
            out_raw = _require_nonnegative_int(d, label="shortest-path distances")
            out = unreachable if out_raw >= unreachable else out_raw
            if row_idx == col_idx and out != 0:
                raise ValueError("shortest-path distances must have zero diagonal")
            if row_idx != col_idx and out == 0:
                raise ValueError(
                    "shortest-path distances must be positive off-diagonal"
                )
            if col_idx < row_idx:
                if out != dist_matrix[col_idx][row_idx]:
                    raise ValueError("shortest-path distances must be symmetric")
                # Validate the finite-distance bound exactly once per undirected
                # pair (on lower triangle) after symmetry is confirmed so error
                # ordering remains deterministic.
                if 0 < out < unreachable and out > max_finite_distance:
                    raise ValueError(
                        "shortest-path distances exceed maximum finite graph distance"
                    )
            out_row.append(out)
        dist_matrix.append(out_row)

    return dist_matrix


def _add_link_load(
    loads: dict[QpuEdge, list[float]], u: int, v: int, weight: float
) -> None:
    edge = (u, v) if u < v else (v, u)
    loads.setdefault(edge, []).append(weight)


def _round_link_loads(
    loads: dict[QpuEdge, list[float]], exact_shares: dict[QpuEdge, Fraction]
) -> dict[QpuEdge, float]:
    rounded: dict[QpuEdge, float] = {}
    for edge, terms in loads.items():
        exact = exact_shares.get(edge)
        try:
            load = (
                _sum_finite_weights(terms)
                if exact is None
                else float(sum(map(Fraction, terms), exact))
            )
        except OverflowError:
            raise ValueError(f"routed load for link {edge} must be finite") from None
        if load:
            rounded[edge] = load
    return rounded


def _rounded_traffic_midpoint(forward: float, backward: float) -> float:
    """Average mirrored loads with one rounding, including float extremes."""
    return float((Fraction(forward) + Fraction(backward)) / 2)


def _traffic_pair_is_close(forward: int | float, backward: int | float) -> bool:
    """Compare mirrored traffic against the exact relative tolerance of 1e-12."""
    first, second = Fraction(forward), Fraction(backward)
    return abs(first - second) * 10**12 <= max(first, second)


def route_link_loads(
    traffic: list[list[float]],
    sp: QpuShortestPaths,
    mode: Literal["single_path", "ecmp"] = "single_path",
) -> dict[QpuEdge, float]:
    """Route traffic along shortest paths and accumulate per-link loads.

    For each QPU pair ``(a, b)``, ``single_path`` follows one shortest path
    and ``ecmp`` splits traffic equally among all shortest paths. Loads are
    accumulated on undirected edges. Mirrored traffic entries within a
    relative tolerance of 1e-12 are rounded to a shared midpoint before routing.

    Returns
    -------
    loads: dict[(u,v) -> load]
        where (u,v) is sorted (min,max)
    """
    traffic_rows = _as_nonstring_sequence(traffic, label="traffic matrix")
    n = len(traffic_rows)

    traffic_matrix = _validate_square_rows(
        traffic_rows,
        n,
        label="traffic matrix",
        dimensions_error="traffic matrix must be square",
    )
    if mode not in ("single_path", "ecmp"):
        raise ValueError("routing mode must be 'single_path' or 'ecmp'")

    coerce_traffic = _coerce_traffic_value

    def iter_routed_pairs() -> Iterator[tuple[int, int, float]]:
        for a in range(n):
            row_a = traffic_matrix[a]
            diagonal = row_a[a]
            diag = coerce_traffic(diagonal)
            if _is_negative_number(diagonal, diag):
                raise ValueError("traffic matrix must be non-negative")
            if not math.isclose(diag, 0.0, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("traffic matrix diagonal must be zero")
            for b in range(a + 1, n):
                forward, backward = row_a[b], traffic_matrix[b][a]
                w, w_back = coerce_traffic(forward), coerce_traffic(backward)
                if _is_negative_number(forward, w) or _is_negative_number(
                    backward, w_back
                ):
                    raise ValueError("traffic matrix must be non-negative")
                if w != w_back:
                    if not _traffic_pair_is_close(w, w_back):
                        raise ValueError("traffic matrix must be symmetric")
                    w = _rounded_traffic_midpoint(w, w_back)
                if w:
                    yield a, b, w

    tables = prepare_routing_tables(sp, n, mode)
    return _route_link_pairs(iter_routed_pairs(), tables)


@dataclass(frozen=True)
class RoutingTables:
    """Validated shortest-path tables, prepared once for repeated routing.

    :func:`route_link_loads` validates its shortest-path input on every call,
    which is the right default for a public entry point but pure overhead for a
    partition search that routes thousands of candidate traffic matrices over
    one fixed interconnect. Preparing the tables once hoists that work out of
    the loop without weakening any check.
    """

    n: int
    mode: Literal["single_path", "ecmp"]
    dist: list[list[int]]
    neighbors: list[tuple[int, ...]]
    next_hop: list[tuple[int, ...]]
    #: Per-edge shares of each pair's shortest-path DAG, filled in as pairs
    #: are first routed. The shares depend on the interconnect alone, so the
    #: search builds each one once instead of once per evaluation.
    #:
    #: One entry per multi-hop pair, sized by the number of edges on its
    #: shortest paths. A topology sweep pays for one network's cache at a time.
    ecmp_dags: dict[QpuEdge, "EcmpDag | None"] = field(default_factory=dict)


def prepare_routing_tables(
    sp: QpuShortestPaths,
    n: int,
    mode: Literal["single_path", "ecmp"] = "single_path",
) -> RoutingTables:
    """Validate shortest-path tables once for reuse across many routings.

    Performs exactly the checks :func:`route_link_loads` performs inline, in the
    same order, so preparing tables and routing with them reports the same
    errors as routing directly.

    A supplied adjacency list is authoritative for both distances and next
    hops in single-path routing. Two-table inputs without adjacency route
    from their next-hop table alone.
    """
    if mode not in ("single_path", "ecmp"):
        raise ValueError("routing mode must be 'single_path' or 'ecmp'")
    n = _require_nonnegative_int(n, label="routing table size")

    if mode == "ecmp":
        dist_matrix = _validate_distance_matrix(sp.dist, n=n)
        neighbors = _neighbors_from_distance_matrix(dist_matrix)
        if sp.adj is not None:
            adj_rows = _as_nonstring_sequence(sp.adj, label="shortest-path adjacency")
            if len(adj_rows) != n:
                raise ValueError(
                    "shortest-path adjacency dimensions do not match traffic matrix"
                )
            normalized_adj = _normalize_undirected_adjacency(
                cast(Sequence[Sequence[int]], adj_rows),
                label="shortest-path adjacency",
            )
            if normalized_adj != neighbors:
                raise ValueError(
                    "shortest-path adjacency must align with unit distances"
                )
        _require_graph_distances(dist_matrix, neighbors)
        return RoutingTables(
            n=n, mode=mode, dist=dist_matrix, neighbors=neighbors, next_hop=[]
        )

    hop_rows = _as_nonstring_sequence(sp.next_hop, label="shortest-path")
    hop_matrix = _validate_square_rows(
        hop_rows,
        n,
        label="shortest-path",
        dimensions_error="shortest-path dimensions do not match traffic matrix",
    )
    next_hops: list[tuple[int, ...]] = []
    for hop_row in hop_matrix:
        row: list[int] = []
        for value in hop_row:
            if not _is_integral_index(value):
                raise ValueError("shortest-path next_hop must contain integer indices")
            hop = int(value)
            if hop < -1 or hop >= n:
                raise ValueError("shortest-path next_hop contains invalid indices")
            row.append(hop)
        next_hops.append(tuple(row))
    if sp.adj is not None:
        adj_rows = _as_nonstring_sequence(sp.adj, label="shortest-path adjacency")
        if len(adj_rows) != n:
            raise ValueError(
                "shortest-path adjacency dimensions do not match traffic matrix"
            )
        _require_shortest_next_hops(
            next_hops,
            _normalize_undirected_adjacency(
                cast(Sequence[Sequence[int]], adj_rows),
                label="shortest-path adjacency",
            ),
            _validate_distance_matrix(sp.dist, n=n),
        )
    return RoutingTables(
        n=n,
        mode=mode,
        dist=[],
        neighbors=[],
        next_hop=next_hops,
    )


def _require_shortest_next_hops(
    next_hop: Sequence[Sequence[int]],
    neighbors: Sequence[Sequence[int]],
    distances: Sequence[Sequence[int]],
) -> None:
    """Require both shortest-path tables to agree with the supplied graph.

    Single-path routing follows the next-hop table and nothing else, so a table
    that steps across a link the graph lacks, or the long way round, would be
    routed without complaint. When the adjacency is known it is the network,
    and every route and distance the tables describe must agree with it.
    """
    n = len(next_hop)
    for dst in range(n):
        # Distances to ``dst``; the graph is undirected, so a search from it.
        found = [UNREACHABLE_DISTANCE] * n
        found[dst] = 0
        queue = deque([dst])
        while queue:
            u = queue.popleft()
            for v in neighbors[u]:
                if found[v] == UNREACHABLE_DISTANCE:
                    found[v] = found[u] + 1
                    queue.append(v)
        for src in range(n):
            if distances[src][dst] != found[src]:
                actual = (
                    "unreachable"
                    if found[src] == UNREACHABLE_DISTANCE
                    else str(found[src])
                )
                raise ValueError(
                    f"shortest-path distance {distances[src][dst]} between QPU {src} "
                    f"and {dst} does not match the graph's distance ({actual})"
                )
            if src == dst:
                continue
            hop = next_hop[src][dst]
            if found[src] == UNREACHABLE_DISTANCE:
                if hop != -1:
                    raise ValueError(
                        f"shortest-path next_hop routes QPU {src} towards {dst}, "
                        "which the graph does not connect"
                    )
            elif hop not in neighbors[src] or found[hop] != found[src] - 1:
                raise ValueError(
                    f"shortest-path next_hop from QPU {src} towards {dst} is {hop}, "
                    "not a neighbour one step closer"
                )


def _require_consistent_qpu_route_tables(sp: QpuShortestPaths, n: int) -> None:
    """Check distances and next hops when a consumer uses both tables."""
    prepared = prepare_routing_tables(sp, n)
    if sp.adj is None:
        distances = _validate_distance_matrix(sp.dist, n=n)
        _require_shortest_next_hops(
            prepared.next_hop,
            _neighbors_from_distance_matrix(distances),
            distances,
        )


def route_prepared_link_loads(
    traffic: list[list[float]],
    tables: RoutingTables,
) -> dict[QpuEdge, float]:
    """Route an already-valid traffic matrix over prepared shortest-path tables.

    Skips the per-call validation of :func:`route_link_loads`, so the caller
    owns the guarantee that ``traffic`` meets its input contract. Both functions
    round near-equal mirrored traffic to the same midpoint before routing.
    """
    n = tables.n

    def iter_routed_pairs() -> Iterator[tuple[int, int, float]]:
        for a in range(n):
            row_a = traffic[a]
            for b in range(a + 1, n):
                w = _coerce_binary_weight(row_a[b])
                if w == 0.0:
                    continue
                w_back = _coerce_binary_weight(traffic[b][a])
                if w != w_back:
                    w = _rounded_traffic_midpoint(w, w_back)
                yield a, b, w

    return _route_link_pairs(iter_routed_pairs(), tables)


def _route_link_pairs(
    pairs: Iterable[tuple[int, int, float]], tables: RoutingTables
) -> dict[QpuEdge, float]:
    return _round_link_loads(*_link_load_terms(pairs, tables))


def _route_exact_link_pairs(
    pairs: Iterable[tuple[int, int, float]], tables: RoutingTables
) -> dict[QpuEdge, Fraction]:
    """Route individual demands without rounding before scores use the loads."""
    loads, exact_shares = _link_load_terms(pairs, tables)
    return {
        edge: sum(map(Fraction, terms), exact_shares.get(edge, Fraction()))
        for edge, terms in loads.items()
    }


def _link_load_terms(
    pairs: Iterable[tuple[int, int, float]], tables: RoutingTables
) -> tuple[dict[QpuEdge, list[float]], dict[QpuEdge, Fraction]]:
    loads: dict[QpuEdge, list[float]] = {}
    exact_shares: dict[QpuEdge, Fraction] = {}
    if tables.mode == "ecmp":
        dist_matrix = tables.dist
        neighbors = tables.neighbors
        # Cache dist[:, dst] columns for pairs with the same destination.
        dist_to_dst_cache: list[list[int] | None] = [None] * tables.n
        dags = tables.ecmp_dags
        for a, b, w in pairs:
            if dist_matrix[a][b] == 1:
                _add_link_load(loads, a, b, w)
                continue
            dist_to_dst = dist_to_dst_cache[b]
            if dist_to_dst is None:
                dist_to_dst = [dist_row[b] for dist_row in dist_matrix]
                dist_to_dst_cache[b] = dist_to_dst
            _route_ecmp_pair(
                a,
                b,
                w,
                dist_matrix,
                dist_to_dst,
                neighbors,
                loads,
                exact_shares,
                dags,
            )
        return loads, exact_shares

    hop_matrix = tables.next_hop
    for a, b, weight in pairs:
        cur = a
        steps = 0
        while cur != b:
            nxt = hop_matrix[cur][b]
            if nxt < 0:
                raise ValueError(
                    f"no path between QPU {a} and {b} for traffic load {weight}"
                )
            _add_link_load(loads, cur, nxt, weight)
            cur = nxt
            steps += 1
            if steps > tables.n:
                raise ValueError("shortest-path routing contains a cycle")
    return loads, exact_shares


def _require_graph_distances(
    dist: Sequence[Sequence[int]], neighbors: Sequence[tuple[int, ...]]
) -> None:
    """Require ``dist`` to be the shortest-path distances of its own graph.

    The unit entries define the graph; every other entry must then be what a
    breadth-first search over it finds. A table that overstates a distance a
    longer walk can realise would otherwise be routed along that walk without
    complaint, charging links no shortest path uses.
    """
    n = len(dist)
    for src in range(n):
        found = [UNREACHABLE_DISTANCE] * n
        found[src] = 0
        queue = deque([src])
        while queue:
            u = queue.popleft()
            for v in neighbors[u]:
                if found[v] == UNREACHABLE_DISTANCE:
                    found[v] = found[u] + 1
                    queue.append(v)
        for dst in range(n):
            if found[dst] != dist[src][dst]:
                actual = (
                    "unreachable"
                    if found[dst] == UNREACHABLE_DISTANCE
                    else str(found[dst])
                )
                raise ValueError(
                    f"shortest-path distance {dist[src][dst]} between QPU {src} and "
                    f"{dst} does not match the graph's distance ({actual})"
                )


def _neighbors_from_distance_matrix(
    dist: Sequence[Sequence[int]],
) -> list[tuple[int, ...]]:
    """Build neighbor lists from a validated shortest-path distance matrix."""
    return [
        tuple(v for v, d in enumerate(row) if v != u and d == 1)
        for u, row in enumerate(dist)
    ]


#: Per-edge fractions of one QPU pair's shortest paths. An exact power of
#: two can be stored as a float and usually scales the load without rounding.
EcmpDag = tuple[tuple[int, int, float | Fraction], ...]


def _build_ecmp_dag(
    src: int,
    dst: int,
    dist: Sequence[Sequence[int]],
    dist_to_dst: Sequence[int],
    neighbors: list[tuple[int, ...]],
) -> EcmpDag | None:
    """Build shortest-path edge shares from ``src`` to ``dst``.

    Nothing here depends on how much traffic the pair carries, which is what
    lets a search that routes one interconnect thousands of times build it once
    per pair. ``None`` means the pair needs no DAG: it is unreachable, the same
    node, or a single hop, all of which the caller handles directly.
    """
    dist_src = dist[src]
    n = len(dist)
    d = dist_src[dst]
    if d >= UNREACHABLE_DISTANCE or d <= 1:
        return None

    layers: list[list[int]] = [[] for _ in range(d + 1)]
    pred: list[list[int]] = [[] for _ in range(n)]
    seen = [False] * n
    prefixes = [0] * n
    layers[0].append(src)
    seen[src] = True
    prefixes[src] = 1
    for depth in range(d):
        for u in layers[depth]:
            dist_src_u = dist_src[u]
            for v in neighbors[u]:
                if dist_src[v] != dist_src_u + 1:
                    continue
                if dist_to_dst[v] + dist_src_u + 1 != d:
                    continue
                pred[v].append(u)
                prefixes[v] += prefixes[u]
                if not seen[v]:
                    seen[v] = True
                    layers[depth + 1].append(v)

    total = prefixes[dst]
    if total == 0:
        raise ValueError(f"no shortest path between QPU {src} and {dst}")

    # Every prefix reaching u combines with every suffix leaving v to form a
    # shortest path using (u, v). Count paths before scaling by traffic weight,
    # so rounding on branch edges cannot erase traffic along a shared edge.
    suffixes = [0] * n
    suffixes[dst] = 1
    shares: list[tuple[int, int, float | Fraction]] = []
    for depth in range(d, 0, -1):
        for v in layers[depth]:
            for u in pred[v]:
                suffixes[u] += suffixes[v]
                count = prefixes[u] * suffixes[v]
                denominator, remainder = divmod(total, count)
                if not remainder and (denominator & (denominator - 1)) == 0:
                    # The exponent check keeps the scale exact even if a
                    # very large interconnect has many shortest paths.
                    exponent = 1 - denominator.bit_length()
                    if exponent >= -1074:
                        shares.append((u, v, math.ldexp(1.0, exponent)))
                        continue
                shares.append((u, v, Fraction(count, total)))
    if suffixes[src] != total:
        raise ValueError("ecmp path-count check failed")
    return tuple(shares)


def _route_ecmp_pair(
    src: int,
    dst: int,
    weight: float,
    dist: Sequence[Sequence[int]],
    dist_to_dst: Sequence[int],
    neighbors: list[tuple[int, ...]],
    loads: dict[QpuEdge, list[float]],
    exact_shares: dict[QpuEdge, Fraction],
    dag_cache: dict[QpuEdge, EcmpDag | None],
) -> None:
    """Split traffic equally across all shortest paths for a single pair.

    ``dag_cache`` keeps the pair's shortest-path DAG between calls. The DAG is a
    property of the interconnect, so a partition search that routes the same
    fabric thousands of times need only count the paths over each edge once.
    """
    dist_src = dist[src]
    d = dist_src[dst]
    if d >= UNREACHABLE_DISTANCE:
        raise ValueError(
            f"no path between QPU {src} and {dst} for traffic load {weight}"
        )
    key = (src, dst)
    if key not in dag_cache:
        built = _build_ecmp_dag(src, dst, dist, dist_to_dst, neighbors)
        dag_cache[key] = built
    else:
        built = dag_cache[key]
    if built is None:  # pragma: no cover - d > 1 always builds a DAG
        raise ValueError(
            f"no path between QPU {src} and {dst} for traffic load {weight}"
        )
    exact_weight: Fraction | None = None
    for u, v, scale in built:
        if isinstance(scale, float):
            if not isinstance(weight, int):
                share = weight * scale
                if share > float_info.min or share / scale == weight:
                    _add_link_load(loads, u, v, share)
                    continue
            scale = Fraction(scale)
        # The link may receive several shares smaller than a float, so keep
        # a share that cannot be represented exactly until final aggregation.
        if exact_weight is None:
            exact_weight = Fraction(weight)
        edge = (u, v) if u < v else (v, u)
        loads.setdefault(edge, [])
        exact_shares[edge] = exact_shares.get(edge, 0) + exact_weight * scale


@dataclass(frozen=True)
class CongestionMetrics:
    """Congestion metrics derived from routed link loads."""

    max_load: float
    l2_load: float


def congestion_metrics(loads: Mapping[QpuEdge, float]) -> CongestionMetrics:
    """Compute max and L2 link-load metrics with strict key/value validation.

    Edge keys may be provided in either orientation for undirected links.
    Opposite orientations of the same edge are aggregated.
    """
    if not isinstance(loads, Mapping):
        raise TypeError("link loads must be provided as a mapping")
    if not loads:
        return CongestionMetrics(max_load=0.0, l2_load=0.0)

    edge_totals: dict[QpuEdge, float | Fraction] = {}
    for edge, w_raw in loads.items():
        if not isinstance(edge, tuple) or len(edge) != 2:
            raise ValueError("link-load keys must be 2-tuples of QPU indices")
        u_raw, v_raw = edge
        if not _is_integral_index(u_raw) or not _is_integral_index(v_raw):
            raise ValueError("link-load keys must contain integer QPU indices")
        u, v = int(u_raw), int(v_raw)
        if u < 0 or v < 0:
            raise ValueError("link-load keys must contain non-negative QPU indices")
        if u == v:
            raise ValueError("link-load keys cannot be self-loops")

        if is_boolean(w_raw):
            raise ValueError("link loads must be numeric values, not booleans")
        try:
            w = _coerce_binary_weight(w_raw)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("link loads must be numeric") from None
        if not math.isfinite(w):
            raise ValueError("link loads must be finite")
        if _is_negative_number(w_raw, w):
            raise ValueError("link loads must be non-negative")

        key = (u, v) if u < v else (v, u)
        previous = edge_totals.get(key)
        edge_totals[key] = w if previous is None else Fraction(previous) + Fraction(w)

    totals = edge_totals.values()
    maximum = max(totals)
    try:
        max_load = float(maximum)
    except OverflowError:
        max_load = math.inf

    # Align binary exponents before adding squares, which may individually
    # underflow even when their total is representable.
    squares = 0
    exponent = 0
    for total in totals:
        numerator, denominator = total.as_integer_ratio()
        square_exponent = 2 * (denominator.bit_length() - 1)
        if square_exponent > exponent:
            squares <<= square_exponent - exponent
            exponent = square_exponent
        squares += numerator * numerator << (exponent - square_exponent)
    try:
        l2_load = squares / (1 << exponent)
    except OverflowError:
        l2_load = math.inf
    return CongestionMetrics(max_load=max_load, l2_load=l2_load)


def path_edges(sp: QpuShortestPaths, src: int, dst: int) -> list[QpuEdge]:
    """Return the undirected edges along one shortest path from src to dst."""
    path = sp.path(src, dst)
    if len(path) < 2:
        return []
    out: list[QpuEdge] = []
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        out.append((u, v) if u < v else (v, u))
    return out


@dataclass(frozen=True)
class TopologyMetrics:
    """Structural metrics for an inter-QPU topology.

    ``diameter`` and ``average_shortest_path`` ignore unreachable QPU pairs;
    ``unreachable_pairs`` records how many unordered pairs have no path.
    This keeps disconnected or zero-port designs analyzable without silently
    treating the finite reachable subgraph as globally connected.
    """

    n_qpus: int
    edges: int
    min_degree: int
    max_degree: int
    average_degree: float
    connected: bool
    components: int
    diameter: int
    average_shortest_path: float
    unreachable_pairs: int


def topology_metrics(adj: Sequence[Sequence[int]]) -> TopologyMetrics:
    """Compute validated structural metrics for an undirected QPU graph.

    The helper is useful for comparing candidate interconnects before running an
    expensive compile/sweep. It validates the same undirected adjacency contract
    used by routing helpers, so malformed custom graphs fail early with clear
    errors.
    """
    norm_adj = _normalize_undirected_adjacency(adj)
    n = len(norm_adj)
    if n == 0:
        return TopologyMetrics(
            n_qpus=0,
            edges=0,
            min_degree=0,
            max_degree=0,
            average_degree=0.0,
            connected=True,
            components=0,
            diameter=0,
            average_shortest_path=0.0,
            unreachable_pairs=0,
        )

    degrees = [len(row) for row in norm_adj]
    edges = sum(degrees) // 2
    components = 0
    assigned_component = [False] * n
    finite_pairs = 0
    distance_sum = 0
    diameter = 0
    unreachable_pairs = 0

    for src in range(n):
        dist = [-1] * n
        dist[src] = 0
        queue: deque[int] = deque([src])
        if not assigned_component[src]:
            components += 1
            assigned_component[src] = True

        while queue:
            u = queue.popleft()
            for v in norm_adj[u]:
                if dist[v] >= 0:
                    continue
                dist[v] = dist[u] + 1
                assigned_component[v] = True
                queue.append(v)

        for dst in range(src + 1, n):
            d = dist[dst]
            if d < 0:
                unreachable_pairs += 1
            else:
                finite_pairs += 1
                distance_sum += d
                diameter = max(diameter, d)

    return TopologyMetrics(
        n_qpus=n,
        edges=edges,
        min_degree=min(degrees),
        max_degree=max(degrees),
        average_degree=(sum(degrees) / n),
        connected=components <= 1,
        components=components,
        diameter=diameter,
        average_shortest_path=(distance_sum / finite_pairs if finite_pairs else 0.0),
        unreachable_pairs=unreachable_pairs,
    )
