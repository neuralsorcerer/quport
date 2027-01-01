# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

# mypy: disable-error-code="arg-type,list-item,dict-item,var-annotated"
# These tests intentionally pass malformed runtime values to verify validation errors.
import math
from collections.abc import Callable
from decimal import Decimal
from enum import IntEnum
from fractions import Fraction
from sys import float_info
from typing import Literal, SupportsIndex, get_args

import numpy as np
import pytest

from quport.config import InterTopology, MultiQPUConfig
from quport.network import (
    UNREACHABLE_DISTANCE,
    QpuShortestPaths,
    all_pairs_shortest_paths,
    build_qpu_graph,
    compute_boundary_counts,
    compute_traffic_matrix,
    congestion_metrics,
    path_edges,
    prepare_routing_tables,
    route_link_loads,
    route_prepared_link_loads,
    topology_metrics,
)

ALL_INTER_TOPOLOGIES: tuple[InterTopology, ...] = get_args(InterTopology)


class _IndexLike:
    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value


def test_build_qpu_graph_degree_d_respects_requested_odd_degree_on_even_n() -> None:
    cfg = MultiQPUConfig(
        n_qpus=6,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=3,
    )
    adj = build_qpu_graph(cfg)
    assert all(len(nbrs) == 3 for nbrs in adj)


def test_build_qpu_graph_degree_d_caps_degree_for_small_networks() -> None:
    cfg = MultiQPUConfig(
        n_qpus=3,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=99,
    )
    adj = build_qpu_graph(cfg)
    assert adj == [[1, 2], [0, 2], [0, 1]]


def test_build_qpu_graph_degree_d_handles_odd_degree_on_odd_n_without_over_degree() -> (
    None
):
    cfg = MultiQPUConfig(
        n_qpus=5,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=3,
    )
    adj = build_qpu_graph(cfg)
    assert all(len(nbrs) == 2 for nbrs in adj)


@pytest.mark.parametrize("topo", ALL_INTER_TOPOLOGIES)
def test_build_qpu_graph_single_qpu_returns_empty_for_all_topologies(
    topo: InterTopology,
) -> None:
    cfg = MultiQPUConfig(
        n_qpus=1,
        comm_qubits_per_qpu=2,
        inter_topology=topo,
        inter_degree=3,
    )
    assert build_qpu_graph(cfg) == [[]]


def test_build_qpu_graph_degree_d_complete_graph_fast_path() -> None:
    cfg = MultiQPUConfig(
        n_qpus=7,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=6,
    )
    adj = build_qpu_graph(cfg)
    for u, nbrs in enumerate(adj):
        assert len(nbrs) == 6
        assert u not in nbrs


@pytest.mark.parametrize("topo", ALL_INTER_TOPOLOGIES)
def test_build_qpu_graph_zero_comm_ports_returns_empty_adjacency_for_all_topologies(
    topo: InterTopology,
) -> None:
    cfg = MultiQPUConfig(
        n_qpus=4,
        comm_qubits_per_qpu=0,
        inter_topology=topo,
        inter_degree=3,
    )
    assert build_qpu_graph(cfg) == [[], [], [], []]


@pytest.mark.parametrize("topo", ALL_INTER_TOPOLOGIES)
def test_build_qpu_graph_zero_qpus_returns_empty_for_all_topologies(
    topo: InterTopology,
) -> None:
    cfg = MultiQPUConfig(
        n_qpus=0,
        comm_qubits_per_qpu=1,
        inter_topology=topo,
        inter_degree=3,
    )
    assert build_qpu_graph(cfg) == []


def test_build_qpu_graph_rejects_unknown_topology_even_for_zero_qpus() -> None:
    cfg = MultiQPUConfig(n_qpus=0, comm_qubits_per_qpu=1, inter_topology="switch")
    object.__setattr__(cfg, "inter_topology", "unknown")
    with pytest.raises(ValueError, match="Unknown inter_topology"):
        build_qpu_graph(cfg)


def test_build_qpu_graph_rejects_unknown_topology_even_for_zero_comm_ports() -> None:
    cfg = MultiQPUConfig(n_qpus=4, comm_qubits_per_qpu=0, inter_topology="switch")
    object.__setattr__(cfg, "inter_topology", "unknown")
    with pytest.raises(ValueError, match="Unknown inter_topology"):
        build_qpu_graph(cfg)


def test_build_qpu_graph_degree_d_allows_zero_degree() -> None:
    cfg = MultiQPUConfig(
        n_qpus=5,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=0,
    )
    assert build_qpu_graph(cfg) == [[], [], [], [], []]


def test_build_qpu_graph_degree_d_clamps_negative_degree_to_zero() -> None:
    cfg = MultiQPUConfig(
        n_qpus=4,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=-3,
    )
    assert build_qpu_graph(cfg) == [[], [], [], []]


@pytest.mark.parametrize(
    ("field", "value", "msg"),
    [
        ("inter_degree", True, "inter_degree must be an integer"),
        ("inter_degree", "3", "inter_degree must be an integer"),
        ("inter_degree", 3.0, "inter_degree must be an integer"),
        ("n_qpus", True, "n_qpus must be an integer"),
        (
            "comm_qubits_per_qpu",
            True,
            "comm_qubits_per_qpu must be an integer",
        ),
    ],
)
def test_build_qpu_graph_rejects_invalid_integer_field_values(
    field: str, value: object, msg: str
) -> None:
    cfg = MultiQPUConfig(
        n_qpus=4,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=3,
    )
    object.__setattr__(cfg, field, value)
    with pytest.raises(ValueError, match=msg):
        build_qpu_graph(cfg)


def test_build_qpu_graph_accepts_integer_subclass_values() -> None:
    class FancyInt(int):
        pass

    cfg = MultiQPUConfig(
        n_qpus=4,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=2,
    )
    object.__setattr__(cfg, "n_qpus", FancyInt(4))
    object.__setattr__(cfg, "comm_qubits_per_qpu", FancyInt(1))
    object.__setattr__(cfg, "inter_degree", FancyInt(2))
    adj = build_qpu_graph(cfg)
    assert all(len(row) == 2 for row in adj)


@pytest.mark.parametrize(
    ("field", "msg"),
    [
        ("n_qpus", "n_qpus must be non-negative"),
        ("comm_qubits_per_qpu", "comm_qubits_per_qpu must be non-negative"),
    ],
)
def test_build_qpu_graph_rejects_negative_size_fields(field: str, msg: str) -> None:
    cfg = MultiQPUConfig(
        n_qpus=4,
        comm_qubits_per_qpu=1,
        inter_topology="switch",
    )
    object.__setattr__(cfg, field, -1)
    with pytest.raises(ValueError, match=msg):
        build_qpu_graph(cfg)


def test_partition_validation_rejects_out_of_range_assignment() -> None:
    weights = {(0, 1): 1.0}
    part = [0, 2]
    with pytest.raises(ValueError, match="out of range"):
        compute_traffic_matrix(weights, part, n_qpus=2)


@pytest.mark.parametrize("report", [compute_traffic_matrix, compute_boundary_counts])
@pytest.mark.parametrize(
    "part", [{0: 0, 1: 0, 2: 1}, {0, 1, 2}, b"\x00\x00\x01", None, np.array(0)]
)
def test_network_diagnostics_require_ordered_partition_labels(
    report: Callable[..., object], part: object
) -> None:
    with pytest.raises(
        ValueError, match="part must be a sequence of integer QPU indices"
    ):
        report({(0, 1): 4.0}, part, 3)


@pytest.mark.parametrize("report", [compute_traffic_matrix, compute_boundary_counts])
@pytest.mark.parametrize("weights", [[], [(0, 1)], None])
def test_network_diagnostics_require_weight_mappings(
    report: Callable[..., object], weights: object
) -> None:
    with pytest.raises(ValueError, match="weights must be a mapping"):
        report(weights, [0, 1], 2)


def test_network_diagnostics_use_integer_array_labels_in_order() -> None:
    weights = {(0, 1): 4.0, (1, 2): 1.0}
    part = np.array([0, 0, 1], dtype=np.int8)

    assert compute_traffic_matrix(weights, part, 3) == [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
    assert compute_boundary_counts(weights, part, 3) == [1, 1, 0]


def test_partition_validation_rejects_too_short_partition() -> None:
    weights = {(0, 2): 1.0}
    part = [0, 1]
    with pytest.raises(ValueError, match="partition length"):
        compute_boundary_counts(weights, part, n_qpus=3)


def test_partition_validation_rejects_non_positive_qpu_count() -> None:
    weights = {(0, 1): 1.0}
    part = [0, 0]
    with pytest.raises(ValueError, match="n_qpus must be positive"):
        compute_traffic_matrix(weights, part, n_qpus=0)


@pytest.mark.parametrize("invalid_count", [True, 1.0, "1"])
def test_network_matrix_sizes_require_integer_counts(invalid_count: object) -> None:
    with pytest.raises(ValueError, match="n_qpus must be an integer"):
        compute_traffic_matrix({}, [], n_qpus=invalid_count)
    with pytest.raises(ValueError, match="n_qpus must be an integer"):
        compute_boundary_counts({}, [], n_qpus=invalid_count)
    with pytest.raises(ValueError, match="routing table size must be an integer"):
        prepare_routing_tables(all_pairs_shortest_paths([[]]), invalid_count)


def test_partition_validation_rejects_negative_logical_index() -> None:
    weights = {(-1, 0): 1.0}
    part = [0]
    with pytest.raises(ValueError, match="negative logical index"):
        compute_boundary_counts(weights, part, n_qpus=1)


def test_partition_validation_rejects_non_tuple_weight_key() -> None:
    weights = {0: 1.0}
    part = [0, 0]
    with pytest.raises(ValueError, match="2-tuples"):
        compute_traffic_matrix(weights, part, n_qpus=1)


def test_partition_validation_rejects_bool_logical_index() -> None:
    weights = {(True, 1): 1.0}
    part = [0, 0]
    with pytest.raises(ValueError, match="integer logical indices"):
        compute_boundary_counts(weights, part, n_qpus=1)


class _LogicalIndex(IntEnum):
    FIRST = 0
    SECOND = 1
    THIRD = 2


@pytest.mark.parametrize("index", [_LogicalIndex, np.int64])
def test_network_diagnostics_accept_integral_logical_and_qpu_indices(
    index: type[_LogicalIndex] | type[np.int64],
) -> None:
    from quport.interaction import cut_weight

    weights = {(index(0), index(1)): 1.25, (index(0), index(2)): 0.75}
    part = [index(0), index(1), index(1)]

    assert cut_weight(weights, part) == 2.0
    assert compute_traffic_matrix(weights, part, index(2)) == [[0.0, 2.0], [2.0, 0.0]]
    assert compute_boundary_counts(weights, part, index(2)) == [1, 2]
    assert congestion_metrics({(index(1), index(0)): 2.0}) == congestion_metrics(
        {(0, 1): 2.0}
    )


@pytest.mark.parametrize("index", [_LogicalIndex, np.int64])
def test_network_routes_with_integral_adjacency_and_next_hops(
    index: type[_LogicalIndex] | type[np.int64],
) -> None:
    adjacency = [[index(1)], [index(0), index(2)], [index(1)]]
    canonical = all_pairs_shortest_paths(adjacency)
    assert canonical.adj == [[1], [0, 2], [1]]
    assert topology_metrics(adjacency).diameter == 2
    recorded = QpuShortestPaths(
        canonical.dist,
        [[index(hop) for hop in row] for row in canonical.next_hop],
        adjacency,
    )

    path = recorded.path(index(0), index(2))
    assert path == [0, 1, 2]
    assert all(type(node) is int for node in path)
    traffic = [[0.0, 0.0, 2.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    loads = {(0, 1): 2.0, (1, 2): 2.0}
    assert route_link_loads(traffic, recorded) == loads
    assert route_link_loads(traffic, recorded, "ecmp") == loads
    tables = prepare_routing_tables(recorded, 3)
    assert all(type(hop) is int for row in tables.next_hop for hop in row)
    assert route_prepared_link_loads(traffic, tables) == loads


def test_compute_traffic_matrix_merges_mirrored_edges_once() -> None:
    weights = {(0, 1): 1.0, (1, 0): 2.0}
    part = [0, 1]
    traffic = compute_traffic_matrix(weights, part, n_qpus=2)
    assert traffic == [[0.0, 3.0], [3.0, 0.0]]


def test_compute_traffic_matrix_rejects_non_finite_weight() -> None:
    weights = {(0, 1): math.nan}
    part = [0, 1]
    with pytest.raises(ValueError, match="finite"):
        compute_traffic_matrix(weights, part, n_qpus=2)


def test_compute_traffic_matrix_rejects_bool_weight() -> None:
    weights = {(0, 1): True}
    part = [0, 1]
    with pytest.raises(ValueError, match="not booleans"):
        compute_traffic_matrix(weights, part, n_qpus=2)


def test_compute_traffic_matrix_rejects_non_numeric_weight() -> None:
    weights = {(0, 1): "abc"}
    part = [0, 1]
    with pytest.raises(ValueError, match="weights must be numeric"):
        compute_traffic_matrix(weights, part, n_qpus=2)


def test_compute_traffic_matrix_rejects_weight_float_overflow() -> None:
    class FloatOverflow:
        def __float__(self) -> float:
            raise OverflowError("overflow")

    weights = {(0, 1): FloatOverflow()}
    part = [0, 1]
    with pytest.raises(ValueError, match="weights must be numeric"):
        compute_traffic_matrix(weights, part, n_qpus=2)


def test_compute_traffic_matrix_rejects_non_finite_self_loop_weight() -> None:
    weights = {(0, 0): math.nan}
    part = [0]
    with pytest.raises(ValueError, match="finite"):
        compute_traffic_matrix(weights, part, n_qpus=1)


def test_compute_traffic_matrix_empty_weights_returns_zero_matrix() -> None:
    part = [0, 1, 0]
    assert compute_traffic_matrix({}, part, n_qpus=3) == [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]


def test_compute_boundary_counts_rejects_non_finite_self_loop_weight() -> None:
    weights = {(0, 0): math.inf}
    part = [0]
    with pytest.raises(ValueError, match="finite"):
        compute_boundary_counts(weights, part, n_qpus=1)


def test_compute_boundary_counts_rejects_negative_weight() -> None:
    weights = {(0, 1): -1.0}
    part = [0, 1]
    with pytest.raises(ValueError, match="non-negative"):
        compute_boundary_counts(weights, part, n_qpus=2)


def test_compute_boundary_counts_rejects_non_numeric_weight() -> None:
    weights = {(0, 1): object()}
    part = [0, 1]
    with pytest.raises(ValueError, match="weights must be numeric"):
        compute_boundary_counts(weights, part, n_qpus=2)


def test_compute_boundary_counts_empty_weights_returns_zero_counts() -> None:
    assert compute_boundary_counts({}, [0, 1, 0], n_qpus=3) == [0, 0, 0]


def test_compute_boundary_counts_preserves_tiny_positive_remote_edge() -> None:
    tiny = 5e-13
    counts = compute_boundary_counts({(0, 1): tiny}, [0, 1], n_qpus=2)
    assert counts == [1, 1]


def test_compute_boundary_counts_deduplicates_mirrored_remote_edges() -> None:
    counts = compute_boundary_counts(
        {(0, 1): 1.0, (1, 0): 2.0, (0, 2): 3.0},
        [0, 1, 0],
        n_qpus=2,
    )
    assert counts == [1, 1]


def test_compute_boundary_counts_keeps_zero_for_uninvolved_qpus() -> None:
    counts = compute_boundary_counts({(0, 1): 1.0}, [0, 1], n_qpus=4)
    assert counts == [1, 1, 0, 0]


def test_compute_traffic_matrix_preserves_tiny_positive_weight() -> None:
    tiny = 5e-13
    traffic = compute_traffic_matrix({(0, 1): tiny}, [0, 1], n_qpus=2)
    assert traffic[0][1] == pytest.approx(tiny)
    assert traffic[1][0] == pytest.approx(tiny)


def test_compute_traffic_matrix_rejects_aggregate_overflow() -> None:
    weights = {(0, 1): 1e308, (1, 0): 1e308}
    with pytest.raises(ValueError, match="traffic between QPU .* must be finite"):
        compute_traffic_matrix(weights, [0, 1], n_qpus=2)


def test_traffic_accumulates_small_weights_before_rounding() -> None:
    large = 2.0**53
    traffic = compute_traffic_matrix(
        {(0, 3): large, (3, 1): 1.0, (2, 3): 1.0},
        [0, 0, 0, 1],
        n_qpus=2,
    )
    assert traffic == [[0.0, large + 2.0], [large + 2.0, 0.0]]


@pytest.mark.parametrize("integer", [int, np.int64])
def test_traffic_rounds_large_integer_weights_after_combining_edges(
    integer: Callable[[int], SupportsIndex],
) -> None:
    large = 2**53
    traffic = compute_traffic_matrix(
        {(0, 1): integer(large + 1), (1, 0): 1.0}, [0, 1], n_qpus=2
    )
    load = float(large + 2)
    assert traffic == [[0.0, load], [load, 0.0]]


def test_graph_aggregates_round_finite_totals_at_the_float_ceiling() -> None:
    from quport.exact import optimal_partition
    from quport.interaction import cut_weight, degree

    largest = float_info.max
    # The exact sum is half a spacing above the largest float minus 2**865.
    # A rounded intermediate partial can hit the overflow threshold first.
    terms = (
        largest - 2.0**971,
        math.nextafter(2.0**971, 0.0),
        math.nextafter(2.0**918, 0.0),
        2.0**970,
    )
    weights = {(0, node): weight for node, weight in enumerate(terms, 1)}
    separate = list(range(5))
    assert cut_weight(weights, separate) == largest
    assert degree(weights, 5)[0] == largest
    result = optimal_partition(5, 5, 1, weights=weights)
    assert result.proved_optimal and result.objective == largest

    together = [0, 1, 1, 1, 1]
    assert compute_traffic_matrix(weights, together, 2) == [
        [0.0, largest],
        [largest, 0.0],
    ]
    paths = all_pairs_shortest_paths([[1], [0, 2, 3, 4], [1], [1], [1]])
    traffic = compute_traffic_matrix(weights, separate, 5)
    for mode in ("single_path", "ecmp"):
        assert route_link_loads(traffic, paths, mode)[(0, 1)] == largest

    weights[0, 4] = math.nextafter(terms[-1], math.inf)
    assert math.isinf(degree(weights, 5)[0])
    with pytest.raises(ValueError, match="cut weight must be finite"):
        cut_weight(weights, separate)
    result = optimal_partition(5, 5, 1, weights=weights)
    assert result.proved_optimal and result.objective == math.inf
    with pytest.raises(ValueError, match="traffic between QPU .* must be finite"):
        compute_traffic_matrix(weights, together, 2)
    traffic = compute_traffic_matrix(weights, separate, 5)
    for mode in ("single_path", "ecmp"):
        with pytest.raises(ValueError, match=r"routed load for link \(0, 1\)"):
            route_link_loads(traffic, paths, mode)


@pytest.mark.parametrize("mode", ["single_path", "ecmp"])
def test_routing_preserves_tiny_positive_load(
    mode: Literal["single_path", "ecmp"],
) -> None:
    sp = all_pairs_shortest_paths([[1], [0, 2], [1]])
    tiny = 5e-13
    traffic = compute_traffic_matrix({(0, 1): tiny}, [0, 2], n_qpus=3)
    expected = {(0, 1): tiny, (1, 2): tiny}
    assert route_link_loads(traffic, sp, mode) == expected
    assert route_prepared_link_loads(traffic, prepare_routing_tables(sp, 3, mode)) == (
        expected
    )


@pytest.mark.parametrize("mode", ["single_path", "ecmp"])
def test_routing_accumulates_small_loads_before_rounding(
    mode: Literal["single_path", "ecmp"],
) -> None:
    sp = all_pairs_shortest_paths([[1], [0, 2, 3], [1], [1]])
    large = 2.0**53
    traffic = compute_traffic_matrix(
        {(0, 1): large, (0, 2): 1.0, (0, 3): 1.0}, [0, 1, 2, 3], n_qpus=4
    )
    expected = {(0, 1): large + 2.0, (1, 2): 1.0, (1, 3): 1.0}
    assert route_link_loads(traffic, sp, mode) == expected
    assert route_prepared_link_loads(traffic, prepare_routing_tables(sp, 4, mode)) == (
        expected
    )


@pytest.mark.parametrize("mode", ["single_path", "ecmp"])
def test_routing_rejects_aggregate_link_overflow(
    mode: Literal["single_path", "ecmp"],
) -> None:
    sp = all_pairs_shortest_paths([[1], [0, 2], [1]])
    traffic = [[0.0, 1e308, 1e308], [1e308, 0.0, 0.0], [1e308, 0.0, 0.0]]
    with pytest.raises(
        ValueError, match=r"routed load for link \(0, 1\) must be finite"
    ):
        route_link_loads(traffic, sp, mode)
    with pytest.raises(
        ValueError, match=r"routed load for link \(0, 1\) must be finite"
    ):
        route_prepared_link_loads(traffic, prepare_routing_tables(sp, 3, mode))


def test_routing_rejects_tiny_traffic_in_only_one_direction() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="symmetric"):
        route_link_loads([[0.0, 1e-13], [0.0, 0.0]], sp)


@pytest.mark.parametrize(
    "value",
    [Decimal("-1e-400"), Fraction(-1, 10**400), np.array(Decimal("-1e-400"))],
)
def test_network_weights_are_nonnegative_before_rounding(value: object) -> None:
    paths = all_pairs_shortest_paths([[1], [0]])
    weights = {(0, 1): value}
    traffic = [[0.0, value], [value, 0.0]]
    for evaluate in (
        lambda: compute_traffic_matrix(weights, [0, 1], 2),
        lambda: compute_boundary_counts(weights, [0, 1], 2),
        lambda: route_link_loads(traffic, paths),
        lambda: congestion_metrics(weights),
    ):
        with pytest.raises(ValueError, match="must be non-negative"):
            evaluate()


def test_network_weights_still_accept_signed_zero() -> None:
    paths = all_pairs_shortest_paths([[1], [0]])
    zero = Decimal("-0")
    weights = {(0, 1): zero}
    assert compute_traffic_matrix(weights, [0, 1], 2) == [[0.0, 0.0], [0.0, 0.0]]
    assert compute_boundary_counts(weights, [0, 1], 2) == [0, 0]
    assert route_link_loads([[zero, zero], [zero, zero]], paths) == {}
    assert congestion_metrics(weights).max_load == 0.0


def test_routing_rejects_asymmetric_positive_traffic_at_small_scales() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    for forward, backward in ((1e-13, 1e-100), (1e-100, 1e-13)):
        with pytest.raises(ValueError, match="symmetric"):
            route_link_loads([[0.0, forward], [backward, 0.0]], sp)


def test_routing_checks_symmetry_before_rounding_a_subnormal_tolerance() -> None:
    paths = all_pairs_shortest_paths([[1], [0]])
    larger = 4e-312
    smaller = math.nextafter(larger, 0.0)
    assert (Fraction(larger) - Fraction(smaller)) * 10**12 > Fraction(larger)

    with pytest.raises(ValueError, match="traffic matrix must be symmetric"):
        route_link_loads([[0.0, larger], [smaller, 0.0]], paths)


def test_routing_accepts_traffic_at_the_symmetry_tolerance() -> None:
    paths = all_pairs_shortest_paths([[1], [0]])
    larger = 1e12
    smaller = larger - 1.0
    assert route_link_loads([[0.0, larger], [smaller, 0.0]], paths) == {
        (0, 1): larger - 0.5
    }

    outside_tolerance = math.nextafter(smaller, 0.0)
    with pytest.raises(ValueError, match="traffic matrix must be symmetric"):
        route_link_loads([[0.0, larger], [outside_tolerance, 0.0]], paths)


@pytest.mark.parametrize("weight", [1.0, 1e308])
@pytest.mark.parametrize("mode", ["single_path", "ecmp"])
def test_routing_uses_the_same_load_for_nearly_symmetric_entries(
    weight: float, mode: Literal["single_path", "ecmp"]
) -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    tables = prepare_routing_tables(sp, 2, mode)
    neighbor = math.nextafter(weight, math.inf)
    traffic = [[0.0, weight], [neighbor, 0.0]]
    reversed_traffic = [[0.0, neighbor], [weight, 0.0]]
    forward = route_link_loads(traffic, sp, mode)
    backward = route_link_loads(reversed_traffic, sp, mode)

    assert forward == backward
    assert weight <= forward[(0, 1)] <= neighbor
    assert route_prepared_link_loads(traffic, tables) == forward
    assert route_prepared_link_loads(reversed_traffic, tables) == backward


@pytest.mark.parametrize("mode", ["single_path", "ecmp"])
@pytest.mark.parametrize("integer", [int, np.uint64])
def test_routing_checks_the_symmetry_tolerance_before_rounding_large_integers(
    mode: Literal["single_path", "ecmp"], integer: Callable[[int], SupportsIndex]
) -> None:
    paths = all_pairs_shortest_paths([[1], [0]])
    tables = prepare_routing_tables(paths, 2, mode)
    tolerance = Fraction(1, 10**12)

    first, second = 2**53 + 1, 2**53 + 9008
    assert second - first < tolerance * second
    expected = {(0, 1): float(Fraction(first + second, 2))}
    for forward, backward in ((first, second), (second, first)):
        traffic = [[0.0, integer(forward)], [integer(backward), 0.0]]
        assert route_link_loads(traffic, paths, mode) == expected
        assert route_prepared_link_loads(traffic, tables) == expected

    first, second = 2**54 + 3, 2**54 + 18018
    assert second - first > tolerance * second
    for forward, backward in ((first, second), (second, first)):
        traffic = [[0.0, integer(forward)], [integer(backward), 0.0]]
        with pytest.raises(ValueError, match="traffic matrix must be symmetric"):
            route_link_loads(traffic, paths, mode)


def test_routing_rounds_a_subnormal_midpoint_to_the_even_neighbor() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    smallest_float = math.ulp(0.0)
    lower = smallest_float * (2**45 + 1)
    upper = lower + smallest_float
    traffic = [[0.0, lower], [upper, 0.0]]
    expected = {(0, 1): upper}
    assert route_link_loads(traffic, sp) == expected
    assert route_prepared_link_loads(traffic, prepare_routing_tables(sp, 2)) == expected


def test_ecmp_preserves_subnormal_traffic_on_a_shared_edge() -> None:
    # Every shortest path uses 0-1 before splitting evenly through 2 or 3.
    sp = all_pairs_shortest_paths([[1], [0, 2, 3], [1, 4], [1, 4], [2, 3]])
    smallest_float = math.ulp(0.0)
    traffic = compute_traffic_matrix({(0, 1): smallest_float}, [0, 4], n_qpus=5)
    tables = prepare_routing_tables(sp, 5, "ecmp")

    # Each branch's share is too small for a float. On 0-1 the full weight
    # is representable and must survive, even when both branch shares round away.
    expected = {(0, 1): smallest_float}
    assert route_link_loads(traffic, sp, "ecmp") == expected
    assert route_prepared_link_loads(traffic, tables) == expected


@pytest.mark.parametrize(
    "weight", [math.ulp(0.0), math.nextafter(2.0 * float_info.min, 0.0)]
)
def test_ecmp_accumulates_subnormal_path_shares_before_rounding(weight: float) -> None:
    # Each edge of the square carries half of each opposite pair's weight.
    sp = all_pairs_shortest_paths([[1, 2], [0, 3], [0, 3], [1, 2]])
    traffic = compute_traffic_matrix(
        {(0, 3): weight, (1, 2): weight},
        [0, 1, 2, 3],
        n_qpus=4,
    )
    expected = dict.fromkeys(((0, 1), (0, 2), (1, 3), (2, 3)), weight)
    assert route_link_loads(traffic, sp, "ecmp") == expected
    assert route_prepared_link_loads(
        traffic, prepare_routing_tables(sp, 4, "ecmp")
    ) == (expected)


def test_ecmp_scales_by_exact_path_counts() -> None:
    sp = all_pairs_shortest_paths([[1, 2, 3], [0, 4], [0, 4], [0, 4], [1, 2, 3]])
    traffic = compute_traffic_matrix({(0, 1): 5.0}, [0, 4], n_qpus=5)
    loads = route_link_loads(traffic, sp, "ecmp")
    assert len(loads) == 6
    assert all(load == 5.0 / 3.0 for load in loads.values())


@pytest.mark.parametrize("mode", ["single_path", "ecmp"])
def test_prepared_routing_accepts_numeric_matrix_entries(
    mode: Literal["single_path", "ecmp"],
) -> None:
    sp = all_pairs_shortest_paths([[1], [0, 2], [1]])
    traffic = [
        [0, np.float32(2.5), np.int64(3)],
        [np.float32(2.5), 0, 1],
        [np.int64(3), 1, 0],
    ]
    expected = {(0, 1): 5.5, (1, 2): 4.0}
    assert route_link_loads(traffic, sp, mode) == expected
    assert route_prepared_link_loads(traffic, prepare_routing_tables(sp, 3, mode)) == (
        expected
    )


@pytest.mark.parametrize("mode", ["single_path", "ecmp"])
@pytest.mark.parametrize("integer", [int, np.int64, _IndexLike])
@pytest.mark.parametrize("large_pair", [1, 2])
def test_routing_accumulates_large_integer_demands_before_rounding(
    mode: Literal["single_path", "ecmp"],
    integer: Callable[[int], SupportsIndex],
    large_pair: int,
) -> None:
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])
    large = 2**53
    demands: list[SupportsIndex] = [1, 1]
    demands[large_pair - 1] = integer(large + 1)
    near, far = demands
    traffic = [[0, near, far], [near, 0, 0], [far, 0, 0]]
    expected = {(0, 1): float(large + 2), (1, 2): float(far)}

    assert route_link_loads(traffic, paths, mode) == expected
    tables = prepare_routing_tables(paths, 3, mode)
    assert route_prepared_link_loads(traffic, tables) == expected


@pytest.mark.parametrize("branches", [2, 3])
def test_ecmp_preserves_large_integer_demands_when_splitting(branches: int) -> None:
    destination = branches + 1
    middle = list(range(1, destination))
    paths = all_pairs_shortest_paths([middle, *([[0, destination]] * branches), middle])
    large = 2**53 + 1
    traffic = [[0.0] * (branches + 2) for _ in paths.dist]
    traffic[0][destination] = traffic[destination][0] = large
    traffic[0][1] = traffic[1][0] = 1.0 / 2

    share = Fraction(large, branches)
    expected = {
        edge: float(share + Fraction(1, 2) if edge == (0, 1) else share)
        for qpu in middle
        for edge in ((0, qpu), (qpu, destination))
    }
    assert route_link_loads(traffic, paths, "ecmp") == expected
    tables = prepare_routing_tables(paths, len(traffic), "ecmp")
    assert route_prepared_link_loads(traffic, tables) == expected


def test_prepared_next_hops_are_independent_of_the_original_table() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    tables = prepare_routing_tables(sp, 2)
    sp.next_hop[0][1] = -1

    traffic = [[0.0, 1.0], [1.0, 0.0]]
    assert route_prepared_link_loads(traffic, tables) == {(0, 1): 1.0}


def test_routing_path_rejects_a_negative_index_below_the_unreachable_marker() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0, -2], [0, 1]])
    with pytest.raises(ValueError, match="invalid indices"):
        sp.path(0, 1)


def test_congestion_squares_the_total_for_a_bidirectional_link() -> None:
    metrics = congestion_metrics({(0, 1): 1e200, (1, 0): 1e200})
    assert metrics.max_load == 2e200
    assert metrics.l2_load == math.inf


@pytest.mark.parametrize("integer", [int, np.int64])
def test_congestion_preserves_large_integer_link_totals(
    integer: Callable[[int], SupportsIndex],
) -> None:
    large = 2**53
    metrics = congestion_metrics({(0, 1): integer(large + 1), (1, 0): 1.0})

    assert metrics.max_load == float(large + 2)
    assert metrics.l2_load == float((large + 2) ** 2)


def test_congestion_accumulates_subnormal_squares_before_rounding() -> None:
    load = 2.0**-538
    metrics = congestion_metrics(dict.fromkeys(((0, 1), (0, 2), (1, 2)), load))
    assert metrics.max_load == load
    assert metrics.l2_load == math.ulp(0.0)


def test_partition_validation_rejects_bool_partition_assignment() -> None:
    weights = {}
    part = [True]
    with pytest.raises(ValueError, match="partition assignment must be an integer"):
        compute_traffic_matrix(weights, part, n_qpus=2)


def test_partition_validation_rejects_non_integer_partition_assignment() -> None:
    weights = {}
    part = ["0"]
    with pytest.raises(ValueError, match="partition assignment must be an integer"):
        compute_boundary_counts(weights, part, n_qpus=2)


def test_partition_validation_allows_empty_partition_without_weights() -> None:
    assert compute_traffic_matrix({}, [], n_qpus=2) == [[0.0, 0.0], [0.0, 0.0]]
    assert compute_boundary_counts({}, [], n_qpus=2) == [0, 0]


def test_partition_validation_rejects_empty_partition_with_weights_for_boundary_counts() -> (
    None
):
    with pytest.raises(ValueError, match="partition cannot be empty"):
        compute_boundary_counts({(0, 0): 1.0}, [], n_qpus=2)


def test_partition_validation_rejects_empty_partition_with_weights_for_traffic_matrix() -> (
    None
):
    with pytest.raises(ValueError, match="partition cannot be empty"):
        compute_traffic_matrix({(0, 0): 1.0}, [], n_qpus=2)


def test_route_link_loads_rejects_non_sequence_traffic_matrix() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="traffic matrix must be a sequence of rows"):
        route_link_loads(0, sp)


def test_route_link_loads_rejects_non_sequence_traffic_row() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="traffic matrix rows must be sequences"):
        route_link_loads([0, [0.0, 0.0]], sp)


def test_route_link_loads_rejects_non_sequence_shortest_path_table() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=0, next_hop=[[0, 1], [0, 1]])
    with pytest.raises(ValueError, match="shortest-path must be a sequence of rows"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_non_sequence_shortest_path_row() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[0, [1, 0]], next_hop=[[0, 1], [0, 1]])
    with pytest.raises(ValueError, match="shortest-path rows must be sequences"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_negative_traffic() -> None:
    traffic = [[0.0, -1.0], [0.0, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="non-negative"):
        route_link_loads(traffic, sp)


@pytest.mark.parametrize("mode", ["single_path", "ecmp"])
@pytest.mark.parametrize("diagonal", [-5e-13, Decimal("-1e-400")])
def test_route_link_loads_rejects_negative_diagonal_within_zero_tolerance(
    mode: Literal["single_path", "ecmp"], diagonal: float | Decimal
) -> None:
    paths = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="traffic matrix must be non-negative"):
        route_link_loads([[diagonal, 1.0], [1.0, 0.0]], paths, mode)

    assert route_link_loads([[5e-13, 1.0], [1.0, 0.0]], paths, mode) == {(0, 1): 1.0}


def test_route_link_loads_rejects_disconnected_paths() -> None:
    traffic = [[0.0, 2.0], [2.0, 0.0]]
    sp = all_pairs_shortest_paths([[], []])
    with pytest.raises(ValueError, match="no path"):
        route_link_loads(traffic, sp)


def test_route_link_loads_rejects_shape_mismatch() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    with pytest.raises(ValueError, match="dimensions"):
        route_link_loads(traffic, sp)


def test_route_link_loads_rejects_asymmetric_traffic() -> None:
    traffic = [[0.0, 1.0], [2.0, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="symmetric"):
        route_link_loads(traffic, sp)


def test_route_link_loads_rejects_diagonal_traffic() -> None:
    traffic = [[1.0, 0.0], [0.0, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="diagonal"):
        route_link_loads(traffic, sp)


def test_route_link_loads_rejects_non_numeric_traffic_entries() -> None:
    traffic = [[0.0, "x"], ["x", 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="numeric values"):
        route_link_loads(traffic, sp)


@pytest.mark.parametrize(
    "value",
    [
        np.array(np.timedelta64(2, "ns")),
        np.array(np.datetime64(2, "ns"), dtype=object),
        np.array([np.timedelta64(2, "ns")], dtype=object),
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_route_link_loads_rejects_numpy_time_arrays(
    value: np.ndarray, nested: bool
) -> None:
    if nested:
        outer = np.empty((), dtype=object)
        outer[()] = value
        value = outer
    traffic = [[0.0, value], [value, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="traffic matrix must contain numeric values"):
        route_link_loads(traffic, sp)


def test_route_link_loads_rejects_bool_traffic_entries() -> None:
    traffic = [[0.0, True], [True, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="not booleans"):
        route_link_loads(traffic, sp)


@pytest.mark.parametrize(
    "value",
    [
        "1.0",
        b"1.0",
        bytearray(b"1.0"),
        memoryview(b"1.0"),
        np.array("1.0"),
        np.array(b"1.0"),
        np.array("1.0", dtype=object),
    ],
)
def test_route_link_loads_rejects_string_like_numeric_traffic_entries(
    value: object,
) -> None:
    traffic = [[0.0, value], [value, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="numeric values"):
        route_link_loads(traffic, sp)


class _FloatLike:
    def __init__(self, value: float) -> None:
        self.value = value

    def __float__(self) -> float:
        return self.value


@pytest.mark.parametrize(
    ("value", "expected"),
    [(_FloatLike(2.5), 2.5), (_IndexLike(3), 3.0)],
)
def test_route_link_loads_accepts_numeric_protocol_traffic_entries(
    value: object, expected: float
) -> None:
    traffic = [[0.0, value], [value, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    loads = route_link_loads(traffic, sp)
    assert loads == {(0, 1): pytest.approx(expected)}


def test_route_link_loads_rejects_traffic_entry_float_overflow() -> None:
    class FloatOverflow:
        def __float__(self) -> float:
            raise OverflowError("overflow")

    value = FloatOverflow()
    traffic = [[0.0, value], [value, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="numeric values"):
        route_link_loads(traffic, sp)


def test_route_link_loads_rejects_non_finite_traffic() -> None:
    traffic = [[0.0, math.nan], [math.nan, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="finite"):
        route_link_loads(traffic, sp)

    traffic = [[0.0, math.inf], [math.inf, 0.0]]
    with pytest.raises(ValueError, match="finite"):
        route_link_loads(traffic, sp)


def test_route_link_loads_rejects_cyclic_next_hop() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0, 0], [1, 1]])
    with pytest.raises(ValueError, match="cycle"):
        route_link_loads(traffic, sp)


def test_route_link_loads_rejects_invalid_next_hop_indices() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0, 2], [1, 1]])
    with pytest.raises(ValueError, match="next_hop"):
        route_link_loads(traffic, sp)


def test_route_link_loads_rejects_non_integer_next_hop_entries() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0, 1.0], [0, 1]])
    with pytest.raises(ValueError, match="must contain integer indices"):
        route_link_loads(traffic, sp)


def test_route_link_loads_rejects_non_integer_distance_entries() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, 1.0], [1, 0]], next_hop=[[0, 1], [0, 1]])
    with pytest.raises(ValueError, match="shortest-path distances must be an integer"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_bool_distance_entries() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, True], [1, 0]], next_hop=[[0, 1], [0, 1]])
    with pytest.raises(
        ValueError, match="shortest-path distances must be an integer, not boolean"
    ):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_negative_distance_entries() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, -1], [1, 0]], next_hop=[[0, 1], [0, 1]])
    with pytest.raises(
        ValueError, match="shortest-path distances must be non-negative"
    ):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_nonzero_distance_diagonal_in_ecmp() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[[1, 1], [1, 0]], next_hop=[[0, 1], [0, 1]])
    with pytest.raises(ValueError, match="zero diagonal"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_zero_off_diagonal_distance_in_ecmp() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, 0], [0, 0]], next_hop=[[0, 1], [0, 1]])
    with pytest.raises(ValueError, match="positive off-diagonal"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_overlong_finite_distance_in_ecmp() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(
        dist=[[0, UNREACHABLE_DISTANCE - 1], [UNREACHABLE_DISTANCE - 1, 0]],
        next_hop=[[0, 1], [0, 1]],
    )
    with pytest.raises(ValueError, match="maximum finite graph distance"):
        route_link_loads(traffic, sp, mode="ecmp")


@pytest.mark.parametrize(
    "unreachable_like",
    [UNREACHABLE_DISTANCE, UNREACHABLE_DISTANCE + 1],
)
def test_route_link_loads_treats_unreachable_like_distances_as_disconnected_in_ecmp(
    unreachable_like: int,
) -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(
        dist=[[0, unreachable_like], [unreachable_like, 0]],
        next_hop=[[0, 1], [0, 1]],
    )
    with pytest.raises(ValueError, match="no path between QPU 0 and 1"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_asymmetric_distance_matrix_in_ecmp() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, 1], [2, 0]], next_hop=[[0, 1], [0, 1]])
    with pytest.raises(ValueError, match="distances must be symmetric"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_ecmp_adjacency_inconsistent_with_distance() -> None:
    traffic = [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    sp = QpuShortestPaths(
        dist=[[0, 1, 2], [1, 0, 1], [2, 1, 0]],
        next_hop=[[0, 1, 1], [0, 1, 2], [1, 1, 2]],
        adj=[[2], [], [0]],
    )
    with pytest.raises(ValueError, match="align with unit distances"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_ecmp_adjacency_missing_unit_distance_edge() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(
        dist=[[0, 1], [1, 0]],
        next_hop=[[0, 1], [0, 1]],
        adj=[[], []],
    )
    with pytest.raises(ValueError, match="align with unit distances"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_single_path_ignores_unused_distance_values() -> None:
    traffic = [[0.0, 2.0], [2.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, -1], [1.0, 0]], next_hop=[[0, 1], [0, 1]])
    loads = route_link_loads(traffic, sp, mode="single_path")
    assert loads == {(0, 1): 2.0}


def test_route_link_loads_ecmp_ignores_invalid_next_hop_table() -> None:
    traffic = [[0.0, 2.0], [2.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0, "bad"], [None, 1]])
    loads = route_link_loads(traffic, sp, mode="ecmp")
    assert loads == {(0, 1): 2.0}


def test_route_link_loads_rejects_bool_next_hop_entries() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0, True], [0, 1]])
    with pytest.raises(ValueError, match="must contain integer indices"):
        route_link_loads(traffic, sp)


def test_qpu_shortest_paths_path_rejects_invalid_src_dst_indices() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="valid QPU indices"):
        sp.path(-1, 0)
    with pytest.raises(ValueError, match="valid QPU indices"):
        sp.path(0, 2)


def test_qpu_shortest_paths_path_rejects_next_hop_cycle() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0, 0], [1, 1]])
    with pytest.raises(ValueError, match="contains a cycle"):
        sp.path(0, 1)


def test_qpu_shortest_paths_reject_off_graph_hops() -> None:
    sp = all_pairs_shortest_paths([[1], [0, 2], [1]])
    assert path_edges(sp, 0, 2) == [(0, 1), (1, 2)]

    sp.next_hop[0][2] = 2
    with pytest.raises(ValueError, match=r"link \(0, 2\).*missing from the graph"):
        path_edges(sp, 0, 2)


@pytest.mark.parametrize(
    "adjacency", [[[1], []], [[True], [0]], [[1], [False]], [[1.0], [0]]]
)
def test_qpu_shortest_paths_require_reciprocal_integer_links(
    adjacency: list[list[int]],
) -> None:
    paths = all_pairs_shortest_paths([[1], [0]])
    assert paths.adj is not None
    paths.adj[:] = adjacency

    with pytest.raises(ValueError, match=r"link \(0, 1\).*missing from the graph"):
        paths.path(0, 1)


@pytest.mark.parametrize("include_adjacency", [False, True])
def test_qpu_shortest_paths_reject_a_known_detour_or_disconnection(
    include_adjacency: bool,
) -> None:
    sp = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    if not include_adjacency:
        sp = QpuShortestPaths(sp.dist, sp.next_hop)
    sp.next_hop[0][2] = 1
    with pytest.raises(ValueError, match="does not match the recorded distance"):
        sp.path(0, 2)

    sp.next_hop[0][2] = -1
    with pytest.raises(ValueError, match="before reaching a connected QPU"):
        sp.path(0, 2)


@pytest.mark.parametrize("include_adjacency", [False, True])
def test_qpu_shortest_paths_reject_partial_routes_to_unreachable_qpus(
    include_adjacency: bool,
) -> None:
    paths = all_pairs_shortest_paths([[1], [0], []])
    if not include_adjacency:
        paths = QpuShortestPaths(paths.dist, paths.next_hop)
    assert paths.path(0, 2) == []
    assert path_edges(paths, 0, 2) == []

    paths.next_hop[0][2] = 1
    with pytest.raises(ValueError, match="starts a route to an unreachable QPU"):
        paths.path(0, 2)
    with pytest.raises(ValueError, match="starts a route to an unreachable QPU"):
        path_edges(paths, 0, 2)


@pytest.mark.parametrize(
    ("adjacency", "link", "new_path"),
    [
        ([[1], [0, 2], [1, 3], [2, 4], [3]], (1, 4), [0, 1, 4]),
        ([[1], [0], []], (1, 2), [0, 1, 2]),
    ],
)
def test_path_edges_reject_stale_routes_after_an_interconnect_link_is_added(
    adjacency: list[list[int]], link: tuple[int, int], new_path: list[int]
) -> None:
    paths = all_pairs_shortest_paths(adjacency)
    assert paths.adj is not None
    a, b = link
    paths.adj[a].append(b)
    paths.adj[b].append(a)

    with pytest.raises(ValueError, match="does not match the graph's distance"):
        path_edges(paths, new_path[0], new_path[-1])

    refreshed = all_pairs_shortest_paths(paths.adj)
    assert refreshed.path(new_path[0], new_path[-1]) == new_path


def test_qpu_shortest_paths_path_rejects_non_integer_src_dst_indices() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="integer QPU indices"):
        sp.path(0.0, 1)
    with pytest.raises(ValueError, match="integer QPU indices"):
        sp.path(0, True)


@pytest.mark.parametrize("row", [[0], [0, 1], [0, 1, 2, 0]])
def test_qpu_shortest_paths_path_rejects_inconsistent_next_hop_dimensions(
    row: list[int],
) -> None:
    sp = QpuShortestPaths(
        dist=[[0, 1, 1], [1, 0, 1], [1, 1, 0]],
        next_hop=[row, [0, 1, 2], [0, 1, 2]],
    )
    with pytest.raises(ValueError, match="dimensions are inconsistent"):
        sp.path(0, 1)


def test_qpu_shortest_paths_path_rejects_non_sequence_next_hop_row() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[0, [0, 1]])
    with pytest.raises(ValueError, match="rows must be sequences"):
        sp.path(0, 1)


def test_qpu_shortest_paths_path_rejects_string_like_next_hop_row() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=["01", [0, 1]])
    with pytest.raises(ValueError, match="rows must be sequences"):
        sp.path(0, 1)


def test_qpu_shortest_paths_path_rejects_buffer_like_next_hop_row() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[bytearray(b"01"), [0, 1]])
    with pytest.raises(ValueError, match="rows must be sequences"):
        sp.path(0, 1)


def test_qpu_shortest_paths_path_rejects_non_sequence_next_hop_table() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=0)
    with pytest.raises(ValueError, match="must be a sequence of rows"):
        sp.path(0, 1)


def test_qpu_shortest_paths_path_rejects_string_like_next_hop_table() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop="01")
    with pytest.raises(ValueError, match="must be a sequence of rows"):
        sp.path(0, 1)


def test_qpu_shortest_paths_path_rejects_buffer_like_next_hop_table() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=bytearray(b"01"))
    with pytest.raises(ValueError, match="must be a sequence of rows"):
        sp.path(0, 1)


def test_qpu_shortest_paths_path_rejects_non_integer_next_hop_index() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0, 1.0], [0, 1]])
    with pytest.raises(ValueError, match="must contain integer indices"):
        sp.path(0, 1)


def test_qpu_shortest_paths_path_rejects_invalid_next_hop_index() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0, 2], [0, 1]])
    with pytest.raises(ValueError, match="contains invalid indices"):
        sp.path(0, 1)


def test_qpu_shortest_paths_path_src_eq_dst_does_not_depend_on_row_shape() -> None:
    sp = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0], [0, 1]])
    assert sp.path(1, 1) == [1]


def test_route_link_loads_ecmp_balances_parallel_paths() -> None:
    # 0-1-3 and 0-2-3 are two equal shortest paths between 0 and 3.
    adj = [[1, 2], [0, 3], [0, 3], [1, 2]]
    sp = all_pairs_shortest_paths(adj)
    traffic = [
        [0.0, 0.0, 0.0, 10.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0, 0.0],
    ]

    loads_single = route_link_loads(traffic, sp, mode="single_path")
    loads_ecmp = route_link_loads(traffic, sp, mode="ecmp")

    assert loads_single[(0, 1)] == pytest.approx(10.0)
    assert loads_single[(1, 3)] == pytest.approx(10.0)
    assert (0, 2) not in loads_single

    assert loads_ecmp[(0, 1)] == pytest.approx(5.0)
    assert loads_ecmp[(1, 3)] == pytest.approx(5.0)
    assert loads_ecmp[(0, 2)] == pytest.approx(5.0)
    assert loads_ecmp[(2, 3)] == pytest.approx(5.0)


def test_route_link_loads_rejects_invalid_routing_mode() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="routing mode"):
        route_link_loads(traffic, sp, mode="invalid")


def test_route_link_loads_rejects_bad_ecmp_adjacency_shape() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(
        dist=[[0, 1], [1, 0]],
        next_hop=[[0, 1], [0, 1]],
        adj=[[1]],
    )
    with pytest.raises(ValueError, match="adjacency dimensions"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_all_pairs_shortest_paths_rejects_non_sequence_adjacency_table() -> None:
    with pytest.raises(ValueError, match="adjacency must be a sequence of rows"):
        all_pairs_shortest_paths(0)


def test_all_pairs_shortest_paths_rejects_string_like_adjacency_table() -> None:
    with pytest.raises(ValueError, match="adjacency must be a sequence of rows"):
        all_pairs_shortest_paths("01")


def test_route_link_loads_ecmp_deduplicates_adjacency_rows() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(
        dist=[[0, 1], [1, 0]],
        next_hop=[[0, 1], [0, 1]],
        adj=[[1, 1, 1], [0, 0]],
    )
    loads = route_link_loads(traffic, sp, mode="ecmp")
    assert loads[(0, 1)] == pytest.approx(1.0)


def test_route_link_loads_rejects_bad_ecmp_adjacency_indices() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(
        dist=[[0, 1], [1, 0]],
        next_hop=[[0, 1], [0, 1]],
        adj=[[2], [0]],
    )
    with pytest.raises(ValueError, match="adjacency contains invalid indices"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_asymmetric_ecmp_adjacency() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(
        dist=[[0, 1], [1, 0]],
        next_hop=[[0, 1], [0, 1]],
        adj=[[1], []],
    )
    with pytest.raises(ValueError, match="must be symmetric"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_non_sequence_ecmp_adjacency_row() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(
        dist=[[0, 1], [1, 0]],
        next_hop=[[0, 1], [0, 1]],
        adj=[1, [0]],
    )
    with pytest.raises(ValueError, match="rows must be sequences"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_route_link_loads_rejects_bool_ecmp_adjacency_indices() -> None:
    traffic = [[0.0, 1.0], [1.0, 0.0]]
    sp = QpuShortestPaths(
        dist=[[0, 1], [1, 0]],
        next_hop=[[0, 1], [0, 1]],
        adj=[[True], [0]],
    )
    with pytest.raises(ValueError, match="must contain integer indices"):
        route_link_loads(traffic, sp, mode="ecmp")


def test_all_pairs_shortest_paths_rejects_asymmetric_adjacency() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        all_pairs_shortest_paths([[1], []])


def test_all_pairs_shortest_paths_rejects_non_sequence_row() -> None:
    with pytest.raises(ValueError, match="rows must be sequences"):
        all_pairs_shortest_paths([1, [0]])


def test_all_pairs_shortest_paths_rejects_bool_index() -> None:
    with pytest.raises(ValueError, match="integer indices"):
        all_pairs_shortest_paths([[True], [0]])


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_routing_rejects_numpy_durations_as_geometry(unit: str) -> None:
    index = np.timedelta64(1, unit)
    size = np.timedelta64(2, unit)
    with pytest.raises(ValueError, match="integer indices"):
        all_pairs_shortest_paths([[index], [0]])
    paths = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="integer QPU indices"):
        paths.path(0, index)
    with pytest.raises(ValueError, match="routing table size must be an integer"):
        prepare_routing_tables(paths, size)


def test_all_pairs_shortest_paths_deduplicates_and_strips_self_loops() -> None:
    sp = all_pairs_shortest_paths([[0, 1, 1], [0, 1]])
    assert sp.adj is not None
    assert sp.adj == [[1], [0]]


def test_route_link_loads_ecmp_conserves_source_outflow() -> None:
    adj = [[1, 2], [0, 3, 4], [0, 3, 4], [1, 2, 5], [1, 2, 5], [3, 4]]
    sp = all_pairs_shortest_paths(adj)
    traffic = [[0.0] * 6 for _ in range(6)]
    traffic[0][5] = 7.0
    traffic[5][0] = 7.0

    loads = route_link_loads(traffic, sp, mode="ecmp")
    src_outflow = sum(w for (u, v), w in loads.items() if u == 0 or v == 0)
    assert src_outflow == pytest.approx(7.0)


def test_build_qpu_graph_rejects_unhashable_topology_value() -> None:
    cfg = MultiQPUConfig(n_qpus=2, comm_qubits_per_qpu=1, inter_topology="ring")
    object.__setattr__(cfg, "inter_topology", ["ring"])
    with pytest.raises(ValueError, match="Unknown inter_topology"):
        build_qpu_graph(cfg)


def test_all_pairs_shortest_paths_prefers_first_bfs_parent_for_equal_paths() -> None:
    # Two equal shortest paths 0-1-3 and 0-2-3; normalized adjacency is sorted,
    # so BFS should pick 1 as deterministic first hop.
    sp = all_pairs_shortest_paths([[2, 1], [0, 3], [0, 3], [1, 2]])
    assert sp.path(0, 3) == [0, 1, 3]


def test_all_pairs_shortest_paths_marks_disconnected_pairs_unreachable() -> None:
    sp = all_pairs_shortest_paths([[1], [0], []])
    assert sp.dist[0][2] >= UNREACHABLE_DISTANCE
    assert sp.next_hop[0][2] == -1


def test_congestion_metrics_empty_loads_returns_zero_metrics() -> None:
    metrics = congestion_metrics({})
    assert metrics.max_load == 0.0
    assert metrics.l2_load == 0.0


def test_congestion_metrics_computes_max_and_l2_load() -> None:
    metrics = congestion_metrics({(0, 1): 1.5, (1, 2): 2.0, (0, 2): 0.5})
    assert metrics.max_load == pytest.approx(2.0)
    assert metrics.l2_load == pytest.approx(1.5 * 1.5 + 2.0 * 2.0 + 0.5 * 0.5)


def test_congestion_metrics_rejects_non_mapping_inputs() -> None:
    with pytest.raises(TypeError, match="provided as a mapping"):
        congestion_metrics([(0, 1, 1.0)])  # type: ignore[arg-type]


def test_congestion_metrics_accepts_non_dict_mapping() -> None:
    from collections import OrderedDict

    loads = OrderedDict([((0, 1), 2), ((1, 2), 3.5)])
    metrics = congestion_metrics(loads)
    assert metrics.max_load == pytest.approx(3.5)
    assert metrics.l2_load == pytest.approx(2.0 * 2.0 + 3.5 * 3.5)


def test_congestion_metrics_aggregates_reverse_oriented_edges() -> None:
    metrics = congestion_metrics({(0, 1): 1.25, (1, 0): 0.75, (1, 2): 2.0})
    assert metrics.max_load == pytest.approx(2.0)
    assert metrics.l2_load == pytest.approx(2.0 * 2.0 + 2.0 * 2.0)


@pytest.mark.parametrize(
    ("bad_load", "error"),
    [
        (True, "not booleans"),
        (-1.0, "non-negative"),
        (float("inf"), "finite"),
        (float("nan"), "finite"),
        ("bad", "numeric"),
    ],
)
def test_congestion_metrics_rejects_invalid_link_load_values(
    bad_load: object, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        congestion_metrics({(0, 1): bad_load})


@pytest.mark.parametrize(
    ("bad_edge", "error"),
    [
        (0, "2-tuples"),
        ((0, 1, 2), "2-tuples"),
        ((True, 1), "integer"),
        ((-1, 1), "non-negative"),
        ((1, 1), "self-loops"),
    ],
)
def test_congestion_metrics_rejects_invalid_edge_keys(
    bad_edge: object, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        congestion_metrics({bad_edge: 1.0})  # type: ignore[dict-item]


def test_topology_metrics_for_ring_reports_expected_structure() -> None:
    cfg = MultiQPUConfig(n_qpus=6, comm_qubits_per_qpu=1, inter_topology="ring")

    metrics = topology_metrics(build_qpu_graph(cfg))

    assert metrics.n_qpus == 6
    assert metrics.edges == 6
    assert metrics.min_degree == 2
    assert metrics.max_degree == 2
    assert metrics.average_degree == 2.0
    assert metrics.connected is True
    assert metrics.components == 1
    assert metrics.diameter == 3
    assert metrics.average_shortest_path == pytest.approx(1.8)
    assert metrics.unreachable_pairs == 0


def test_topology_metrics_reports_disconnected_zero_degree_topology() -> None:
    cfg = MultiQPUConfig(
        n_qpus=4,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=0,
    )

    metrics = topology_metrics(build_qpu_graph(cfg))

    assert metrics.connected is False
    assert metrics.components == 4
    assert metrics.edges == 0
    assert metrics.diameter == 0
    assert metrics.average_shortest_path == 0.0
    assert metrics.unreachable_pairs == 6


def test_topology_metrics_empty_graph_uses_zero_metrics() -> None:
    metrics = topology_metrics([])

    assert metrics.n_qpus == 0
    assert metrics.edges == 0
    assert metrics.min_degree == 0
    assert metrics.max_degree == 0
    assert metrics.average_degree == 0.0
    assert metrics.connected is True
    assert metrics.components == 0
    assert metrics.diameter == 0
    assert metrics.average_shortest_path == 0.0
    assert metrics.unreachable_pairs == 0


def test_topology_metrics_single_qpu_graph_is_connected_without_pairs() -> None:
    metrics = topology_metrics([[]])

    assert metrics.n_qpus == 1
    assert metrics.edges == 0
    assert metrics.min_degree == 0
    assert metrics.max_degree == 0
    assert metrics.average_degree == 0.0
    assert metrics.connected is True
    assert metrics.components == 1
    assert metrics.diameter == 0
    assert metrics.average_shortest_path == 0.0
    assert metrics.unreachable_pairs == 0


def test_topology_metrics_complete_graph_reports_unit_distances() -> None:
    cfg = MultiQPUConfig(n_qpus=5, comm_qubits_per_qpu=1, inter_topology="switch")

    metrics = topology_metrics(build_qpu_graph(cfg))

    assert metrics.edges == 10
    assert metrics.min_degree == 4
    assert metrics.max_degree == 4
    assert metrics.average_degree == 4.0
    assert metrics.connected is True
    assert metrics.components == 1
    assert metrics.diameter == 1
    assert metrics.average_shortest_path == 1.0
    assert metrics.unreachable_pairs == 0


def test_topology_metrics_normalizes_duplicate_edges_and_self_loops() -> None:
    metrics = topology_metrics([[0, 1, 1], [0, 1]])

    assert metrics.n_qpus == 2
    assert metrics.edges == 1
    assert metrics.min_degree == 1
    assert metrics.max_degree == 1
    assert metrics.diameter == 1
    assert metrics.average_shortest_path == 1.0


@pytest.mark.parametrize(
    ("adj", "error"),
    [
        ("01", "adjacency must be a sequence of rows"),
        ([[1], []], "adjacency must be symmetric"),
        ([[2], []], "adjacency contains invalid indices"),
        ([[True], []], "adjacency must contain integer indices"),
        ([1, []], "adjacency rows must be sequences"),
    ],
)
def test_topology_metrics_rejects_malformed_adjacency(adj: object, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        topology_metrics(adj)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_qpus", [12, 16, 20, 25, 36, 64])
def test_fat_tree_stays_connected_at_scales_that_add_inter_pod_chords(
    n_qpus: int,
) -> None:
    """Fat-tree pods gain ``+2`` representative chords once there are 4+ pods.

    Smaller fat-trees only get the representative ring, so the chord branch is
    reachable only at these larger QPU counts.
    """
    cfg = MultiQPUConfig(
        n_qpus=n_qpus, comm_qubits_per_qpu=1, inter_topology="fat_tree"
    )
    adjacency = build_qpu_graph(cfg)
    metrics = topology_metrics(adjacency)

    group = max(2, round(math.sqrt(n_qpus)))
    assert (n_qpus + group - 1) // group >= 4

    assert metrics.n_qpus == n_qpus
    assert metrics.connected is True
    assert metrics.components == 1
    assert metrics.unreachable_pairs == 0
    # Pod cliques plus representative chords keep the network shallow.
    assert 0 < metrics.diameter <= 4
    assert metrics.min_degree >= 1


@pytest.mark.parametrize("inter_topology", ALL_INTER_TOPOLOGIES)
@pytest.mark.parametrize("n_qpus", [1, 2, 3, 4, 8])
def test_build_qpu_graph_is_symmetric_and_free_of_self_loops(
    inter_topology: InterTopology, n_qpus: int
) -> None:
    cfg = MultiQPUConfig(
        n_qpus=n_qpus,
        comm_qubits_per_qpu=2,
        inter_topology=inter_topology,
        inter_degree=3,
    )
    adjacency = build_qpu_graph(cfg)

    assert len(adjacency) == n_qpus
    for node, neighbors in enumerate(adjacency):
        assert node not in neighbors
        assert sorted(neighbors) == list(neighbors)
        assert len(set(neighbors)) == len(neighbors)
        for neighbor in neighbors:
            assert 0 <= neighbor < n_qpus
            assert node in adjacency[neighbor]


def test_ecmp_splits_flow_by_path_count_not_evenly_across_predecessors() -> None:
    """ECMP shares must be proportional to how many shortest paths reach each hop.

    Node 5 is reached through node 3 (two shortest paths) and node 4 (one), so a
    load of 6 must divide 4/2, not 3/3 as an even per-predecessor split gives.
    """
    adjacency = [[1, 2], [0, 3, 4], [0, 3], [1, 2, 5], [1, 5], [3, 4]]
    paths = all_pairs_shortest_paths(adjacency)
    assert paths.dist[0][5] == 3

    traffic = [[0.0] * 6 for _ in range(6)]
    traffic[0][5] = traffic[5][0] = 6.0

    loads = route_link_loads(traffic, paths, mode="ecmp")

    assert loads[(3, 5)] == pytest.approx(4.0)
    assert loads[(4, 5)] == pytest.approx(2.0)
    # Flow is conserved across the cut just below the source.
    assert loads[(0, 1)] + loads[(0, 2)] == pytest.approx(6.0)


def test_topology_metrics_average_path_ignores_unreachable_pairs() -> None:
    """The average shortest path is taken over reachable pairs only.

    Two disjoint edges give four unreachable pairs out of six; averaging over
    all six would report 1/3 instead of the reachable-only distance of 1.
    """
    adjacency = [[1], [0], [3], [2]]

    metrics = topology_metrics(adjacency)

    assert metrics.components == 2
    assert metrics.connected is False
    assert metrics.unreachable_pairs == 4
    assert metrics.diameter == 1
    assert metrics.average_shortest_path == pytest.approx(1.0)


def test_fat_tree_is_pod_structured_rather_than_all_to_all() -> None:
    """The pod size is ~sqrt(n); collapsing it to n would make one big clique."""
    n_qpus = 16
    cfg = MultiQPUConfig(
        n_qpus=n_qpus, comm_qubits_per_qpu=1, inter_topology="fat_tree"
    )

    metrics = topology_metrics(build_qpu_graph(cfg))

    complete_edges = n_qpus * (n_qpus - 1) // 2
    assert metrics.edges < complete_edges // 2
    assert metrics.max_degree < n_qpus - 1
    assert metrics.connected is True
    # Pods plus representative links keep it shallow but not fully connected.
    assert metrics.diameter > 1


def test_path_edges_returns_canonically_oriented_undirected_links() -> None:
    """Edges are undirected, so traversal direction must not change the key.

    Callers aggregate per-link utilisation from these tuples; leaving them in
    traversal order would file one physical link under two different keys.
    """
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])

    assert path_edges(paths, 0, 2) == [(0, 1), (1, 2)]
    assert path_edges(paths, 2, 0) == [(1, 2), (0, 1)]
    assert path_edges(paths, 1, 0) == [(0, 1)]
    assert path_edges(paths, 0, 0) == []
    for src in range(3):
        for dst in range(3):
            for u, v in path_edges(paths, src, dst):
                assert u < v


def test_zero_weight_edges_do_not_create_boundary_qubits() -> None:
    """A zero-weight edge is not an interaction, so it implies no port pressure.

    Counting it would inflate the boundary tally that TPCCAP turns into a
    port-overflow penalty.
    """
    assert compute_boundary_counts({(0, 1): 0.0}, [0, 1], 2) == [0, 0]
    assert compute_traffic_matrix({(0, 1): 0.0}, [0, 1], 2) == [[0.0, 0.0], [0.0, 0.0]]

    # A positive edge across the same cut does count.
    assert compute_boundary_counts({(0, 1): 2.0}, [0, 1], 2) == [1, 1]


def test_route_link_loads_rejects_a_ragged_traffic_matrix() -> None:
    """Row lengths are validated, so malformed input fails cleanly."""
    paths = all_pairs_shortest_paths([[1], [0]])

    with pytest.raises(ValueError, match="traffic matrix must be square"):
        route_link_loads([[0.0, 1.0], [1.0]], paths)


def test_shortest_path_walk_is_empty_for_an_unreachable_pair() -> None:
    """A next_hop of -1 marks "no route"; the walk must stop, not loop or raise."""
    paths = QpuShortestPaths(
        dist=[[0, UNREACHABLE_DISTANCE], [UNREACHABLE_DISTANCE, 0]],
        next_hop=[[0, -1], [-1, 1]],
    )

    assert paths.path(0, 1) == []
    assert paths.path(1, 0) == []
    assert paths.path(0, 0) == [0]


@pytest.mark.parametrize("distance", [1, UNREACHABLE_DISTANCE])
def test_shortest_path_rejects_a_nonzero_distance_to_itself(distance: int) -> None:
    paths = QpuShortestPaths(dist=[[distance]], next_hop=[[0]], adj=[[]])

    with pytest.raises(ValueError, match="does not match the recorded distance"):
        paths.path(0, 0)


def test_ecmp_rejects_traffic_between_disconnected_qpus() -> None:
    """ECMP cannot route across components, and must say so rather than drop load."""
    adjacency = [[1], [0], [3], [2]]
    paths = all_pairs_shortest_paths(adjacency)

    traffic = [[0.0] * 4 for _ in range(4)]
    traffic[0][2] = traffic[2][0] = 3.0

    with pytest.raises(ValueError, match="no path between QPU"):
        route_link_loads(traffic, paths, mode="ecmp")

    # the reachable pair on its own still routes
    traffic = [[0.0] * 4 for _ in range(4)]
    traffic[0][1] = traffic[1][0] = 3.0
    assert route_link_loads(traffic, paths, mode="ecmp") == {(0, 1): 3.0}


def test_ecmp_rejects_a_distance_matrix_no_path_can_satisfy() -> None:
    """A hand-built distance table can claim a distance the graph cannot realize.

    Here every pair claims distance 2, so no pair is adjacent and no midpoint
    exists. The entry check passes -- 2 is a finite distance -- but the table
    is not the graph's own shortest-path distances, which is checked before
    anything is routed. Routing anyway would silently account the load onto no
    links at all.
    """
    distances = [[0, 2, 2], [2, 0, 2], [2, 2, 0]]
    paths = QpuShortestPaths(
        dist=distances,
        next_hop=[[0, 1, 2], [0, 1, 2], [0, 1, 2]],
    )

    traffic = [[0.0] * 3 for _ in range(3)]
    traffic[0][2] = traffic[2][0] = 5.0

    with pytest.raises(ValueError, match="does not match the graph's distance"):
        route_link_loads(traffic, paths, mode="ecmp")


# ---------------------------------------------------------------------------
# Prepared (hoisted-validation) routing helpers
# ---------------------------------------------------------------------------


def _random_symmetric_traffic(n: int, seed: int) -> list[list[float]]:
    import random

    rng = random.Random(seed)
    traffic = [[0.0] * n for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            weight = rng.choice([0.0, 1.0, 2.5, 7.25])
            traffic[a][b] = weight
            traffic[b][a] = weight
    return traffic


@pytest.mark.parametrize("mode", ["single_path", "ecmp"])
@pytest.mark.parametrize("topology", ["switch", "ring", "degree_d", "fat_tree"])
def test_prepared_routing_matches_the_validating_path_exactly(
    mode: str, topology: str
) -> None:
    """Hoisting validation out of the loop must not change a single load.

    The partition search routes thousands of candidate matrices over one fixed
    interconnect, so the tables are prepared once. That is only sound if the
    prepared path reproduces the validating one bit for bit, including the
    order loads accumulate in.
    """
    from quport.network import prepare_routing_tables, route_prepared_link_loads

    cfg = MultiQPUConfig(
        n_qpus=6,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        inter_topology=topology,  # type: ignore[arg-type]
        inter_degree=3,
    )
    sp = all_pairs_shortest_paths(build_qpu_graph(cfg))
    tables = prepare_routing_tables(sp, cfg.n_qpus, mode)  # type: ignore[arg-type]

    for seed in range(4):
        traffic = _random_symmetric_traffic(cfg.n_qpus, seed)
        expected = route_link_loads(traffic, sp, mode=mode)  # type: ignore[arg-type]
        actual = route_prepared_link_loads(traffic, tables)
        assert actual == expected
        # Insertion order matters downstream: congestion_metrics folds the dict.
        assert list(actual) == list(expected)


def test_prepare_routing_tables_rejects_what_routing_rejects() -> None:
    from quport.network import QpuShortestPaths, prepare_routing_tables

    with pytest.raises(ValueError, match="routing mode must be"):
        prepare_routing_tables(
            all_pairs_shortest_paths([[1], [0]]), 2, "nonsense"  # type: ignore[arg-type]
        )

    broken = QpuShortestPaths(dist=[[0, 1], [1, 0]], next_hop=[[0, 9], [1, 1]])
    with pytest.raises(ValueError, match="next_hop contains invalid indices"):
        prepare_routing_tables(broken, 2, "single_path")

    mismatched = QpuShortestPaths(
        dist=[[0, 1], [1, 0]], next_hop=[[0, 1], [0, 1]], adj=[[], []]
    )
    with pytest.raises(ValueError, match="adjacency must align with unit distances"):
        prepare_routing_tables(mismatched, 2, "ecmp")


def test_accumulate_helpers_match_their_validating_wrappers() -> None:
    from quport.network import accumulate_boundary_counts, accumulate_traffic

    weights = {(0, 1): 2.0, (1, 2): 3.5, (0, 3): 1.25, (2, 3): 0.75, (1, 4): 0.0}
    part = [0, 1, 1, 2, 0]
    n_qpus = 3

    edges = tuple((i, j, float(w)) for (i, j), w in weights.items())
    traffic = [[0.0] * n_qpus for _ in range(n_qpus)]
    accumulate_traffic(edges, part, traffic)

    assert traffic == compute_traffic_matrix(weights, part, n_qpus)
    assert accumulate_boundary_counts(
        edges, part, n_qpus, len(part)
    ) == compute_boundary_counts(weights, part, n_qpus)


def test_accumulate_traffic_is_additive_into_an_existing_matrix() -> None:
    from quport.network import accumulate_traffic

    traffic = [[0.0] * 2 for _ in range(2)]
    accumulate_traffic([(0, 1, 1.5)], [0, 1], traffic)
    accumulate_traffic([(0, 1, 2.5)], [0, 1], traffic)

    assert traffic == [[0.0, 4.0], [4.0, 0.0]]


def test_accumulate_traffic_does_not_round_existing_loads_for_zero_weight() -> None:
    from quport.network import accumulate_traffic

    exact = 2**53 + 1
    traffic = [[0.0, exact], [exact, 0.0]]
    accumulate_traffic([(0, 1, 0.0)], [0, 1], traffic)

    assert traffic == [[0.0, exact], [exact, 0.0]]


@pytest.mark.parametrize("integer", [np.int64, np.uint64])
def test_accumulate_traffic_rounds_large_integral_edges_after_summing(
    integer: Callable[[int], SupportsIndex],
) -> None:
    from quport.network import accumulate_traffic

    large = 2**53
    weights = {(0, 1): integer(large + 1), (1, 0): 1.0}
    edges = [(i, j, weight) for (i, j), weight in weights.items()]
    traffic = [[0.0, 0.0], [0.0, 0.0]]

    accumulate_traffic(iter(edges), [0, 1], traffic)

    load = float(large + 2)
    assert traffic == compute_traffic_matrix(weights, [0, 1], 2)
    assert traffic == [[0.0, load], [load, 0.0]]


@pytest.mark.parametrize("integer", [np.int64, np.uint64])
def test_accumulate_traffic_preserves_distinct_integral_initial_loads(
    integer: Callable[[int], SupportsIndex],
) -> None:
    from quport.network import accumulate_traffic

    large = 2**53
    traffic = [[0.0, integer(large + 1)], [float(large), 0.0]]

    accumulate_traffic([(0, 1, 1.0)], [0, 1], traffic)

    assert traffic == [[0.0, float(large + 2)], [float(large), 0.0]]


def test_accumulate_traffic_keeps_a_matrix_with_shared_rows_routable() -> None:
    from quport.network import accumulate_traffic

    traffic = [[0.0] * 3] * 3
    part = [0, 1, 2]
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])

    accumulate_traffic([(0, 1, 2.0)], part, traffic)
    accumulate_traffic([(1, 2, 3.0)], part, traffic)

    assert traffic == [[0.0, 2.0, 0.0], [2.0, 0.0, 3.0], [0.0, 3.0, 0.0]]
    assert route_link_loads(traffic, paths) == {(0, 1): 2.0, (1, 2): 3.0}


def test_accumulate_traffic_leaves_the_matrix_unchanged_on_overflow() -> None:
    from quport.network import accumulate_traffic

    largest = float_info.max
    traffic = [
        [0.0, 2.0, largest / 2],
        [2.0, 0.0, 0.0],
        [largest / 2, 0.0, 0.0],
    ]
    original = [row.copy() for row in traffic]
    part = [0, 1, 2]

    with pytest.raises(ValueError, match="traffic between QPU 0 and 2 must be finite"):
        accumulate_traffic([(0, 1, 1.5), (0, 2, largest)], part, traffic)

    assert traffic == original

    accumulate_traffic([(0, 1, 1.5), (0, 2, largest / 4)], part, traffic)
    assert traffic == [
        [0.0, 3.5, 0.75 * largest],
        [3.5, 0.0, 0.0],
        [0.75 * largest, 0.0, 0.0],
    ]


def test_cached_shortest_path_dags_route_bit_for_bit_like_fresh_ones() -> None:
    """Reusing tables across routings must not change a single load.

    A pair's shortest-path DAG depends on the interconnect, not on the traffic,
    so prepared tables build each one once and keep it -- which is what makes a
    partition search that routes the same fabric thousands of times affordable.
    The flow accumulation still runs per call on the same values in the same
    order, so a table reused across many traffic matrices has to agree exactly
    with tables built fresh for each one, and with the validating path that
    keeps no cache at all.
    """
    import random

    from quport.architecture import MultiQPUArchitecture
    from quport.network import (
        prepare_routing_tables,
        route_link_loads,
        route_prepared_link_loads,
    )

    # A degree-limited fabric with multi-hop paths and ties, so the DAGs are
    # non-trivial and equal-cost splits actually happen.
    cfg = MultiQPUConfig(
        n_qpus=16,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        inter_topology="degree_d",
        inter_degree=3,
    )
    shortest = MultiQPUArchitecture(cfg).qpu_shortest_paths()
    assert max(max(row) for row in shortest.dist) > 1, "the fabric must be multi-hop"

    reused = prepare_routing_tables(shortest, cfg.n_qpus, "ecmp")
    rng = random.Random(11)

    for _ in range(8):
        traffic = [[0.0] * cfg.n_qpus for _ in range(cfg.n_qpus)]
        for a in range(cfg.n_qpus):
            for b in range(a + 1, cfg.n_qpus):
                if rng.random() < 0.5:
                    weight = float(rng.randint(1, 97))
                    traffic[a][b] = weight
                    traffic[b][a] = weight

        from_reused = route_prepared_link_loads(traffic, reused)
        from_fresh = route_prepared_link_loads(
            traffic, prepare_routing_tables(shortest, cfg.n_qpus, "ecmp")
        )
        validating = route_link_loads(traffic, shortest, mode="ecmp")

        assert from_reused == from_fresh
        assert from_reused == validating

    assert reused.ecmp_dags, "the fixture must actually populate the cache"


def test_ecmp_refuses_a_table_that_overstates_a_realizable_distance() -> None:
    """A longer walk exists, so the old checks passed and routed along it."""
    from quport.network import QpuShortestPaths, all_pairs_shortest_paths

    adjacency = [[1, 4], [0, 2], [1, 3], [2, 4], [3, 0]]  # a 5-cycle
    good = all_pairs_shortest_paths(adjacency)
    distances = [row[:] for row in good.dist]
    distances[0][2] = distances[2][0] = 3  # the graph's distance is 2
    bad = QpuShortestPaths(dist=distances, next_hop=good.next_hop, adj=adjacency)

    traffic = [[0.0] * 5 for _ in range(5)]
    traffic[0][2] = traffic[2][0] = 1.0
    assert route_link_loads(traffic, good, mode="ecmp") == {(0, 1): 1.0, (1, 2): 1.0}
    with pytest.raises(ValueError, match=r"distance 3 between QPU 0 and 2"):
        route_link_loads(traffic, bad, mode="ecmp")


def test_a_non_sequence_adjacency_is_a_value_error() -> None:
    from quport.network import QpuShortestPaths, all_pairs_shortest_paths

    paths = all_pairs_shortest_paths([[1], [0]])
    broken = QpuShortestPaths(dist=paths.dist, next_hop=paths.next_hop, adj=5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="adjacency must be a sequence of rows"):
        route_link_loads([[0.0, 1.0], [1.0, 0.0]], broken, mode="ecmp")


def test_single_path_routing_refuses_next_hops_off_the_graph() -> None:
    """ECMP checked its distances against the graph; single-path did not."""
    traffic = [[0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
    sp = all_pairs_shortest_paths([[1], [0, 2], [1]])  # path graph, no 0-2 link
    assert route_link_loads(traffic, sp, "single_path") == {(0, 1): 5.0, (1, 2): 5.0}

    hops = [list(row) for row in sp.next_hop]
    hops[0][2] = 2
    hops[2][0] = 0
    across = QpuShortestPaths(dist=sp.dist, next_hop=hops, adj=sp.adj)
    with pytest.raises(ValueError, match="not a neighbour one step closer"):
        route_link_loads(traffic, across, "single_path")


@pytest.mark.parametrize("claimed", [1, UNREACHABLE_DISTANCE])
def test_single_path_routing_refuses_distances_inconsistent_with_adjacency(
    claimed: int,
) -> None:
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])
    distances = [list(row) for row in paths.dist]
    distances[0][2] = distances[2][0] = claimed
    conflicting = QpuShortestPaths(distances, paths.next_hop, paths.adj)
    traffic = [[0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]

    assert route_link_loads(traffic, paths) == {(0, 1): 5.0, (1, 2): 5.0}
    with pytest.raises(ValueError, match="does not match the graph's distance"):
        route_link_loads(traffic, conflicting)


def test_single_path_routing_refuses_the_long_way_round() -> None:
    from quport.network import prepare_routing_tables

    cycle = all_pairs_shortest_paths([[1, 3], [0, 2], [1, 3], [0, 2]])
    hops = [list(row) for row in cycle.next_hop]
    hops[0][1] = 3
    hops[3][1] = 2
    detour = QpuShortestPaths(dist=cycle.dist, next_hop=hops, adj=cycle.adj)
    with pytest.raises(ValueError, match="not a neighbour one step closer"):
        prepare_routing_tables(detour, 4, "single_path")


def test_single_path_routing_refuses_a_route_between_disconnected_qpus() -> None:
    from quport.network import prepare_routing_tables

    sp = all_pairs_shortest_paths([[1], [0], []])
    hops = [list(row) for row in sp.next_hop]
    hops[0][2] = 1
    bridged = QpuShortestPaths(dist=sp.dist, next_hop=hops, adj=sp.adj)
    with pytest.raises(ValueError, match="does not connect"):
        prepare_routing_tables(bridged, 3, "single_path")
