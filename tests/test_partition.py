# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

# mypy: disable-error-code="arg-type,list-item,dict-item,var-annotated"
# These tests intentionally pass malformed runtime values to verify validation errors.
from collections import OrderedDict
from decimal import Decimal
from enum import IntEnum
from fractions import Fraction
from math import nextafter, ulp
from pathlib import Path
from sys import float_info, maxsize
from typing import Any

import numpy as np
import pytest

from quport.network import (
    UNREACHABLE_DISTANCE,
    QpuShortestPaths,
    all_pairs_shortest_paths,
)
from quport.partition import (
    balanced_greedy_partition,
    heavy_edge_clustering_partition,
    tpccap_partition,
    tpccap_sa_partition,
)


def _disconnected_two_qpu_paths() -> QpuShortestPaths:
    return QpuShortestPaths(
        dist=[[0, UNREACHABLE_DISTANCE], [UNREACHABLE_DISTANCE, 0]],
        next_hop=[[0, -1], [-1, 1]],
    )


def _run_tpccap_variant(
    variant: str,
    *,
    n: int,
    weights: dict[tuple[int, int], float],
    n_qpus: int,
    capacity: int,
    comm_ports_per_qpu: int,
    sp: QpuShortestPaths,
) -> tuple[list[int], float, float, float]:
    if variant == "tpccap":
        result, diag = tpccap_partition(
            n=n,
            weights=weights,
            n_qpus=n_qpus,
            capacity=capacity,
            comm_ports_per_qpu=comm_ports_per_qpu,
            sp=sp,
        )
        return (
            result.part,
            result.cut,
            diag.weighted_cut_distance,
            diag.congestion_l2,
        )

    if variant == "tpccap_sa":
        result, diag, _anneal = tpccap_sa_partition(
            n=n,
            weights=weights,
            n_qpus=n_qpus,
            capacity=capacity,
            comm_ports_per_qpu=comm_ports_per_qpu,
            sp=sp,
            steps=2,
            seed=123,
        )
        return (
            result.part,
            result.cut,
            diag.weighted_cut_distance,
            diag.congestion_l2,
        )

    raise AssertionError(f"unknown TPCCAP variant: {variant}")


def test_heavy_edge_partition_assigns_all_qubits_when_cluster_spills() -> None:
    """Regression: per-node fallback placement must reset placement state."""
    # n_qpus * capacity = 6, so total capacity is sufficient.
    # Heavy-edge clustering first creates a 4-node cluster that cannot be placed
    # whole into capacity-3 bins, forcing the per-node fallback path.
    n = 6
    n_qpus = 2
    capacity = 3
    weights = {
        (0, 1): 10,
        (1, 2): 9,
        (2, 3): 8,
    }

    part = heavy_edge_clustering_partition(
        n=n,
        weights=weights,
        n_qpus=n_qpus,
        capacity=capacity,
    )

    assert len(part) == n
    assert all(qpu in (0, 1) for qpu in part)
    assert all(qpu >= 0 for qpu in part)


def test_heavy_edge_partition_zero_qubits() -> None:
    assert (
        heavy_edge_clustering_partition(
            n=0,
            weights={},
            n_qpus=2,
            capacity=3,
        )
        == []
    )


def test_heavy_edge_partition_no_edges_matches_first_fit_singletons() -> None:
    part = heavy_edge_clustering_partition(
        n=7,
        weights={},
        n_qpus=3,
        capacity=3,
    )
    assert part == [0, 0, 0, 1, 1, 1, 2]


def test_heavy_edge_partition_zero_and_self_loop_edges_use_singleton_fast_path() -> (
    None
):
    # All of these edges are ignored by normalization, leaving no mergeable edges.
    part = heavy_edge_clustering_partition(
        n=5,
        weights={(0, 0): 5.0, (1, 2): 0.0, (2, 1): 0.0},
        n_qpus=3,
        capacity=2,
    )
    assert part == [0, 0, 1, 1, 2]


def test_heavy_edge_partition_capacity_one_skips_merging_even_with_edges() -> None:
    part = heavy_edge_clustering_partition(
        n=4,
        weights={(0, 1): 100.0, (1, 2): 50.0, (2, 3): 25.0},
        n_qpus=4,
        capacity=1,
    )
    assert part == [0, 1, 2, 3]


def test_heavy_edge_partition_capacity_covers_all_qubits_uses_single_qpu() -> None:
    part = heavy_edge_clustering_partition(
        n=5,
        weights={(0, 1): 100.0, (1, 2): 50.0, (2, 3): 25.0, (3, 4): 12.5},
        n_qpus=3,
        capacity=5,
    )
    assert part == [0, 0, 0, 0, 0]


def test_heavy_edge_partition_does_not_allocate_unused_qpus() -> None:
    part = heavy_edge_clustering_partition(
        n=3, weights={(0, 2): 7.0}, n_qpus=10**100, capacity=2
    )

    assert part == [0, 1, 0]


def test_heavy_edge_partition_equal_weights_is_order_independent() -> None:
    # Equal-weight edge ordering should not depend on mapping insertion order.
    weights_a = OrderedDict(
        [
            ((0, 1), 1.0),
            ((2, 3), 1.0),
            ((1, 2), 1.0),
        ]
    )
    weights_b = OrderedDict(
        [
            ((1, 2), 1.0),
            ((2, 3), 1.0),
            ((0, 1), 1.0),
        ]
    )

    part_a = heavy_edge_clustering_partition(
        n=4,
        weights=weights_a,
        n_qpus=2,
        capacity=2,
    )
    part_b = heavy_edge_clustering_partition(
        n=4,
        weights=weights_b,
        n_qpus=2,
        capacity=2,
    )
    assert part_a == part_b


@pytest.mark.parametrize(
    ("n", "n_qpus", "capacity"),
    [
        (4, 2, 1),
        (3, 1, 2),
        (1, 2, 0),
    ],
)
def test_heavy_edge_partition_raises_when_total_capacity_insufficient(
    n: int, n_qpus: int, capacity: int
) -> None:
    with pytest.raises(RuntimeError, match="Insufficient capacity"):
        heavy_edge_clustering_partition(
            n=n, weights={}, n_qpus=n_qpus, capacity=capacity
        )


@pytest.mark.parametrize(
    ("n", "n_qpus", "capacity"),
    [
        (-1, 2, 3),
        (1, 0, 3),
        (1, 2, -1),
    ],
)
def test_heavy_edge_partition_rejects_invalid_parameters(
    n: int, n_qpus: int, capacity: int
) -> None:
    with pytest.raises(ValueError):
        heavy_edge_clustering_partition(
            n=n,
            weights={},
            n_qpus=n_qpus,
            capacity=capacity,
        )


def test_heavy_edge_partition_rejects_out_of_range_edge() -> None:
    with pytest.raises(ValueError, match="out-of-range"):
        heavy_edge_clustering_partition(
            n=4,
            weights={(0, 4): 1},
            n_qpus=2,
            capacity=2,
        )


def test_heavy_edge_partition_rejects_non_numeric_weight() -> None:
    with pytest.raises(ValueError, match="weights must be numeric"):
        heavy_edge_clustering_partition(
            n=2,
            weights={(0, 1): object()},
            n_qpus=1,
            capacity=2,
        )


def test_heavy_edge_partition_rejects_overflowing_integer_weight() -> None:
    with pytest.raises(ValueError, match="weights must be numeric"):
        heavy_edge_clustering_partition(
            n=2,
            weights={(0, 1): 10**400},
            n_qpus=1,
            capacity=2,
        )


def test_heavy_edge_partition_rejects_bool_weight() -> None:
    with pytest.raises(ValueError, match="not booleans"):
        heavy_edge_clustering_partition(
            n=2,
            weights={(0, 1): True},
            n_qpus=1,
            capacity=2,
        )


def test_heavy_edge_partition_rejects_non_finite_weight() -> None:
    with pytest.raises(ValueError, match="finite"):
        heavy_edge_clustering_partition(
            n=2,
            weights={(0, 1): float("nan")},
            n_qpus=1,
            capacity=2,
        )


def test_heavy_edge_partition_zero_qubits_rejects_non_empty_weights() -> None:
    with pytest.raises(ValueError, match="must be empty"):
        heavy_edge_clustering_partition(
            n=0,
            weights={(0, 0): 1},
            n_qpus=1,
            capacity=0,
        )


def test_heavy_edge_partition_rejects_negative_weight() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        heavy_edge_clustering_partition(
            n=2,
            weights={(0, 1): -1},
            n_qpus=1,
            capacity=2,
        )


def test_heavy_edge_partition_rejects_non_tuple_edge_key() -> None:
    with pytest.raises(ValueError, match="2-tuples"):
        heavy_edge_clustering_partition(
            n=2,
            weights={0: 1},  # type: ignore[arg-type]
            n_qpus=1,
            capacity=2,
        )


@pytest.mark.parametrize(
    "partitioner",
    [
        heavy_edge_clustering_partition,
        balanced_greedy_partition,
    ],
)
def test_partitioners_reject_non_mapping_weights(partitioner: Any) -> None:
    with pytest.raises(ValueError, match="weights must be a mapping"):
        partitioner(  # type: ignore[misc]
            n=2,
            weights=[((0, 1), 1.0)],
            n_qpus=1,
            capacity=2,
        )


def test_heavy_edge_partition_rejects_infinite_weight() -> None:
    with pytest.raises(ValueError, match="finite"):
        heavy_edge_clustering_partition(
            n=2,
            weights={(0, 1): float("inf")},
            n_qpus=1,
            capacity=2,
        )


def test_balanced_greedy_partition_rejects_bool_weight() -> None:
    with pytest.raises(ValueError, match="not booleans"):
        balanced_greedy_partition(
            n=2,
            weights={(0, 1): True},
            n_qpus=1,
            capacity=2,
        )


def test_balanced_greedy_partition_zero_qubits() -> None:
    res = balanced_greedy_partition(
        n=0,
        weights={},
        n_qpus=3,
        capacity=1,
    )
    assert res.part == []
    assert res.cut == pytest.approx(0.0)
    assert res.loads == [0, 0, 0]


def test_partitioners_merge_mirrored_edge_weights() -> None:
    weights = {(0, 1): 1.5, (1, 0): 2.5}
    baseline = {(0, 1): 4.0}

    res_a = balanced_greedy_partition(n=2, weights=weights, n_qpus=2, capacity=1)
    res_b = balanced_greedy_partition(n=2, weights=baseline, n_qpus=2, capacity=1)
    assert res_a.cut == pytest.approx(res_b.cut)

    sp = all_pairs_shortest_paths([[1], [0]])
    tp_a, _ = tpccap_partition(
        n=2,
        weights=weights,
        n_qpus=2,
        capacity=1,
        comm_ports_per_qpu=1,
        sp=sp,
        seed=0,
    )
    tp_b, _ = tpccap_partition(
        n=2,
        weights=baseline,
        n_qpus=2,
        capacity=1,
        comm_ports_per_qpu=1,
        sp=sp,
        seed=0,
    )
    assert tp_a.cut == pytest.approx(tp_b.cut)


class LogicalNode(IntEnum):
    FIRST = 0
    SECOND = 1
    THIRD = 2


@pytest.mark.parametrize("index", [LogicalNode, np.int64])
def test_partitioners_accept_integral_logical_edge_indices(index: Any) -> None:
    weights = {(index(0), index(1)): 3.0, (index(1), index(2)): 1.0}
    paths = all_pairs_shortest_paths([[1], [0]])

    first = heavy_edge_clustering_partition(3, weights, 2, 2)
    assert first[0] == first[1] != first[2]

    balanced = balanced_greedy_partition(3, weights, 2, 2, seed=0)
    topology, diagnostics = tpccap_partition(3, weights, 2, 2, 1, paths, seed=0)
    annealed, anneal_diagnostics, _ = tpccap_sa_partition(
        3, weights, 2, 2, 1, paths, seed=0, steps=2
    )
    assert balanced == topology == annealed
    assert balanced.part[0] == balanced.part[1] != balanced.part[2]
    assert balanced.cut == diagnostics.weighted_cut_distance == 1.0
    assert diagnostics == anneal_diagnostics


@pytest.mark.parametrize("integer", [int, np.int64])
def test_partitioners_rank_the_full_integral_edge_weight(integer: Any) -> None:
    large = 2**53
    weights = {(0, 1): large, (0, 2): integer(large + 1), (1, 2): large}
    paths = all_pairs_shortest_paths([[1], [0]])
    heavy = heavy_edge_clustering_partition(3, weights, 2, 2)
    balanced = balanced_greedy_partition(3, weights, 2, 2, seed=0)
    topology, diagnostics = tpccap_partition(3, weights, 2, 2, 1, paths, seed=0)

    for part in (heavy, balanced.part, topology.part):
        assert part[0] == part[2] != part[1]
    assert (
        balanced.cut == topology.cut == diagnostics.weighted_cut_distance == 2 * large
    )


@pytest.mark.parametrize("large_first", [True, False])
def test_partition_diagnostics_preserve_mirrored_integer_weights(
    large_first: bool,
) -> None:
    large = 2**53
    edges = [((0, 1), large + 1), ((1, 0), 1.0)]
    if not large_first:
        edges.reverse()
    weights = dict(edges)
    paths = all_pairs_shortest_paths([[1], [0]])
    topology, diagnostics = tpccap_partition(2, weights, 2, 1, 1, paths, seed=0)

    load = large + 2
    assert topology.cut == diagnostics.weighted_cut_distance == load
    assert diagnostics.congestion_max == load
    assert diagnostics.congestion_l2 == float(load**2)


@pytest.mark.parametrize(
    "variant", ["cluster", "balanced", "single_path", "ecmp", "sa"]
)
def test_partitioners_keep_every_weight_for_normalized_logical_edges(
    variant: str,
) -> None:
    from itertools import product

    class ScopedIndex(int):
        def __eq__(self, other: object) -> bool:
            return self is other

        __hash__ = object.__hash__

    large = 2**53
    weights = {
        (ScopedIndex(0), 1): large + 1,
        (0, 1): 4.0,
        (1, 0): 0.75,
        (1, 2): float(large + 4),
    }
    paths = all_pairs_shortest_paths([[1], [0]])

    def exact_cut(part) -> Fraction:
        return sum(
            (
                Fraction(weight)
                for (i, j), weight in weights.items()
                if part[int(i)] != part[int(j)]
            ),
            Fraction(),
        )

    expected = min(
        exact_cut(part)
        for part in product(range(2), repeat=3)
        if max(part.count(0), part.count(1)) <= 2
    )
    assert expected == large + 4
    if variant == "cluster":
        part = heavy_edge_clustering_partition(3, weights, 2, 2)
    elif variant == "balanced":
        part = balanced_greedy_partition(3, weights, 2, 2, seed=0).part
    else:
        if variant == "sa":
            result, diagnostics, _ = tpccap_sa_partition(
                3, weights, 2, 2, 1, paths, seed=0, steps=0
            )
        else:
            result, diagnostics = tpccap_partition(
                3, weights, 2, 2, 1, paths, seed=0, congestion_routing=variant
            )
        part = result.part
        assert result.cut == diagnostics.weighted_cut_distance == float(exact_cut(part))
        assert diagnostics.congestion_max == float(exact_cut(part))
        assert diagnostics.congestion_l2 == float(exact_cut(part) ** 2)
    assert exact_cut(part) == expected


@pytest.mark.parametrize("reverse_order", [False, True])
def test_mirrored_weights_can_exceed_float_range_when_the_edge_stays_local(
    reverse_order: bool,
) -> None:
    from qiskit import QuantumCircuit

    from quport.exact import optimal_partition
    from quport.hypergraph import build_distributable_packets
    from quport.interaction import cut_weight
    from quport.partition import ebit_partition

    weights = {(0, 1): 1e308, (1, 0): 1e308, (0, 2): 1.6e308}
    if reverse_order:
        weights = dict(reversed(weights.items()))
    paths = all_pairs_shortest_paths([[1], [0]])
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cx(0, 2)
    packets = build_distributable_packets(circuit)

    exact = optimal_partition(3, 2, 2, weights=weights)
    clustered = heavy_edge_clustering_partition(3, weights, 2, 2)
    assert exact.proved_optimal and exact.objective == 1.6e308
    assert cut_weight(weights, clustered) == exact.objective

    for result in (
        balanced_greedy_partition(3, weights, 2, 2, seed=0),
        tpccap_partition(3, weights, 2, 2, 1, paths, seed=0)[0],
        tpccap_sa_partition(3, weights, 2, 2, 1, paths, seed=0, steps=20)[0],
        ebit_partition(3, weights, 2, 2, 1, paths, packets, seed=0)[0],
    ):
        assert result.part[0] == result.part[1]
        assert result.cut == exact.objective


@pytest.mark.parametrize("mirrored", [False, True])
def test_one_hop_weighted_distance_keeps_small_cut_contributions(
    mirrored: bool,
) -> None:
    large = 2.0**53
    third_edge = (1, 0) if mirrored else (1, 2)
    weights = {(0, 1): large, (0, 2): 1.0, third_edge: 1.0}
    paths = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])

    result, diagnostics = tpccap_partition(3, weights, 3, 1, 1, paths, max_passes=0)

    assert result.cut == diagnostics.weighted_cut_distance == large + 2.0


def test_balanced_greedy_keeps_small_terms_when_ordering_weighted_degrees() -> None:
    large = 2.0**53
    weights = {
        (0, 1): large,
        (0, 3): 2.0,
        (2, 3): 3.0,
        (2, 5): large,
        (3, 5): large,
    }

    # Qubits 2 and 3 have degrees large + 3 and large + 5, respectively.
    # Both round to large + 4, but qubit 3 should fill the only slot next
    # to qubit 5 first. A single-qubit move cannot repair the full placement.
    result = balanced_greedy_partition(6, weights, 3, 2, seed=0)

    exact_cut = sum(
        Fraction(weight)
        for (u, v), weight in weights.items()
        if result.part[u] != result.part[v]
    )
    assert exact_cut == int(large) + 5


def test_balanced_greedy_keeps_small_terms_when_choosing_a_qpu() -> None:
    large = 2.0**53
    weights = {
        (0, 3): large,
        (0, 5): large,
        (0, 7): 1.0,
        (2, 5): large,
        (3, 7): 2 * large,
        (4, 5): large,
        (7, 8): 1.0,
    }

    # When placing qubit 0, QPU 0 has score large + 1 - 1/6 and QPU 1
    # has score large - 1/12. Both round to large. Taking the lighter QPU
    # on a spurious tie spills a heavy edge once the partition fills up.
    result = balanced_greedy_partition(9, weights, 3, 3, seed=0)

    exact_cut = sum(
        Fraction(weight)
        for (u, v), weight in weights.items()
        if result.part[u] != result.part[v]
    )
    assert exact_cut == int(large) + 1


def test_balanced_greedy_keeps_a_one_ulp_affinity_difference_at_unit_scale() -> None:
    weights = {
        (0, 2): 2.0,
        (0, 3): 2.0,
        (0, 5): 3.0,
        (1, 2): 1.0,
        (1, 4): 3.0,
        (1, 5): 3.0,
        (2, 4): 2.0,
        (2, 5): 1.0 + ulp(1.0),
        (3, 4): 3.0,
    }

    # Before qubit 2 is placed, each QPU has two qubits. Their affinities
    # are 3 and 3 + ulp(1), which both round to 3 when summed as floats.
    result = balanced_greedy_partition(6, weights, 2, 3, seed=0)

    assert result.part == [1, 0, 1, 0, 0, 1]
    assert result.cut == 8.0


def test_weighted_distance_avoids_false_overflow_at_a_multihop_boundary() -> None:
    from quport.partition import _objective_tpccap

    n_qpus = 22
    paths = all_pairs_shortest_paths(
        [[(qpu - 1) % n_qpus, (qpu + 1) % n_qpus] for qpu in range(n_qpus)]
    )
    largest = float_info.max
    hop_weight, other_weight = largest / 11, ulp(largest) / 2
    exact_distance = 11 * Fraction(hop_weight) + Fraction(other_weight)
    coefficient = 0.6

    objective, diagnostics = _objective_tpccap(
        {(0, 11): hop_weight, (0, 1): other_weight},
        list(range(n_qpus)),
        n_qpus,
        1,
        paths,
        coefficient,
        0.0,
        0.0,
        "ecmp",
    )

    assert float(exact_distance) == largest
    assert diagnostics.weighted_cut_distance == largest
    assert objective == float(Fraction(coefficient) * exact_distance)


def test_partitioners_reject_non_mapping_weights_when_zero_qubits() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])

    with pytest.raises(ValueError, match="weights must be a mapping"):
        heavy_edge_clustering_partition(
            n=0,
            weights=[],  # type: ignore[arg-type]
            n_qpus=1,
            capacity=0,
        )

    with pytest.raises(ValueError, match="weights must be a mapping"):
        balanced_greedy_partition(
            n=0,
            weights=[],  # type: ignore[arg-type]
            n_qpus=1,
            capacity=0,
        )

    with pytest.raises(ValueError, match="weights must be a mapping"):
        tpccap_partition(
            n=0,
            weights=[],  # type: ignore[arg-type]
            n_qpus=2,
            capacity=0,
            comm_ports_per_qpu=1,
            sp=sp,
        )

    with pytest.raises(ValueError, match="weights must be a mapping"):
        tpccap_sa_partition(
            n=0,
            weights=[],  # type: ignore[arg-type]
            n_qpus=2,
            capacity=0,
            comm_ports_per_qpu=1,
            sp=sp,
            steps=1,
        )


def test_tpccap_partition_zero_qubits() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    res, diag = tpccap_partition(
        n=0,
        weights={},
        n_qpus=2,
        capacity=0,
        comm_ports_per_qpu=1,
        sp=sp,
    )
    assert res.part == []
    assert res.loads == [0, 0]
    assert res.cut == pytest.approx(0.0)
    assert diag.weighted_cut_distance == pytest.approx(0.0)
    assert diag.port_overflow_l2 == pytest.approx(0.0)
    assert diag.congestion_l2 == pytest.approx(0.0)
    assert diag.congestion_max == pytest.approx(0.0)


def test_tpccap_sa_partition_zero_qubits() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    res, diag, anneal = tpccap_sa_partition(
        n=0,
        weights={},
        n_qpus=2,
        capacity=0,
        comm_ports_per_qpu=1,
        sp=sp,
        steps=5,
    )
    assert res.part == []
    assert res.loads == [0, 0]
    assert res.cut == pytest.approx(0.0)
    assert diag.weighted_cut_distance == pytest.approx(0.0)
    assert diag.port_overflow_l2 == pytest.approx(0.0)
    assert diag.congestion_l2 == pytest.approx(0.0)
    assert diag.congestion_max == pytest.approx(0.0)
    assert anneal.steps == 5
    assert anneal.accepted == 0
    assert anneal.improved == 0
    assert anneal.best_objective == pytest.approx(0.0)


def test_topology_aware_strategies_find_zero_cost_when_one_qpu_fits() -> None:
    from qiskit import QuantumCircuit

    from quport.hypergraph import build_distributable_packets
    from quport.partition import ebit_partition

    # Neither cluster can cross the weak bridge through improving individual
    # moves, even though the two clusters fit together on one QPU.
    weights = {(0, 1): 8.0, (1, 2): 3.0, (3, 4): 8.0, (4, 5): 3.0, (2, 5): 1.0}
    paths = all_pairs_shortest_paths([[1], [0]])
    circuit = QuantumCircuit(6)
    for pair, weight in weights.items():
        for _ in range(int(weight)):
            circuit.swap(*pair)
    packets = build_distributable_packets(circuit)

    seed, _ = tpccap_partition(6, weights, 2, 6, 1, paths, seed=0, max_passes=0)
    assert seed.cut == 1.0

    for result, diagnostics, *_ in (
        tpccap_partition(6, weights, 2, 6, 1, paths, seed=0),
        tpccap_sa_partition(6, weights, 2, 6, 1, paths, seed=0, steps=0),
        ebit_partition(6, weights, 2, 6, 1, paths, packets, seed=0),
    ):
        assert sorted(result.loads) == [0, 6]
        assert result.cut == diagnostics.weighted_cut_distance == 0.0
        assert diagnostics.congestion_l2 == diagnostics.ebits == 0


@pytest.mark.parametrize(
    ("p_swap", "expected_loads", "expected_cut"),
    [(0.25, [0, 6], 0.0), (1.0, [3, 3], 1.0)],
)
def test_annealing_can_activate_congestion_after_an_unweighted_seed(
    p_swap: float, expected_loads: list[int], expected_cut: float
) -> None:
    weights = {(0, 1): 8.0, (1, 2): 3.0, (3, 4): 8.0, (4, 5): 3.0, (2, 5): 1.0}
    paths = all_pairs_shortest_paths([[1], [0]])
    parameters = dict(
        seed=0, w_dist=0.0, w_port=0.0, w_cong=0.0, anneal_w_cong=0.2, p_swap=p_swap
    )

    seed, _, _ = tpccap_sa_partition(6, weights, 2, 6, 1, paths, steps=0, **parameters)
    result, diagnostics, anneal = tpccap_sa_partition(
        6, weights, 2, 6, 1, paths, steps=1, **parameters
    )

    assert seed.cut == 1.0
    assert sorted(result.loads) == expected_loads
    assert result.cut == expected_cut
    assert diagnostics.congestion_l2 == expected_cut**2
    assert anneal.best_objective == 0.2 * diagnostics.congestion_l2


def test_tpccap_sa_partition_preserves_capacity_invariants() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    res, _diag, _anneal = tpccap_sa_partition(
        n=4,
        weights={(0, 1): 2.0, (1, 2): 1.5, (2, 3): 1.0},
        n_qpus=2,
        capacity=3,
        comm_ports_per_qpu=2,
        sp=sp,
        seed=7,
        steps=50,
        p_swap=0.6,
    )

    assert sum(res.loads) == 4
    assert all(load <= 3 for load in res.loads)
    assert all(q in (0, 1) for q in res.part)


def test_tpccap_sa_partition_move_only_handles_no_free_targets() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    res, _diag, anneal = tpccap_sa_partition(
        n=2,
        weights={(0, 1): 1.0},
        n_qpus=2,
        capacity=1,
        comm_ports_per_qpu=1,
        sp=sp,
        seed=5,
        steps=25,
        p_swap=0.0,
    )

    assert sorted(res.loads) == [1, 1]
    assert anneal.accepted == 0


def test_tpccap_sa_partition_swap_only_with_sparse_nonempty_qpus() -> None:
    sp = all_pairs_shortest_paths([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    res, _diag, anneal = tpccap_sa_partition(
        n=2,
        weights={(0, 1): 1.0},
        n_qpus=4,
        capacity=2,
        comm_ports_per_qpu=1,
        sp=sp,
        seed=13,
        steps=20,
        p_swap=1.0,
    )

    assert sum(res.loads) == 2
    assert all(load <= 2 for load in res.loads)
    assert anneal.steps == 20


def test_tpccap_sa_swap_only_single_qubit_has_no_move_fallback() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    res, _diag, anneal = tpccap_sa_partition(
        n=1,
        weights={},
        n_qpus=2,
        capacity=1,
        comm_ports_per_qpu=1,
        sp=sp,
        seed=7,
        steps=30,
        p_swap=1.0,
    )

    assert sorted(res.loads) == [0, 1]
    assert anneal.accepted == 0


def test_tpccap_sa_swap_only_single_nonempty_qpu_has_no_move_fallback() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    res, _diag, anneal = tpccap_sa_partition(
        n=2,
        weights={(0, 1): 5.0},
        n_qpus=2,
        capacity=2,
        comm_ports_per_qpu=1,
        sp=sp,
        seed=19,
        steps=40,
        p_swap=1.0,
    )

    assert sorted(res.loads) == [0, 2]
    assert anneal.accepted == 0


def test_tpccap_sa_partition_seed_is_reproducible() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    kwargs = dict(
        n=4,
        weights={(0, 1): 2.0, (1, 2): 1.5, (2, 3): 1.0},
        n_qpus=2,
        capacity=3,
        comm_ports_per_qpu=2,
        sp=sp,
        seed=11,
        steps=60,
        p_swap=0.35,
    )

    res_a, diag_a, anneal_a = tpccap_sa_partition(**kwargs)
    res_b, diag_b, anneal_b = tpccap_sa_partition(**kwargs)

    assert res_a.part == res_b.part
    assert res_a.loads == res_b.loads
    assert res_a.cut == pytest.approx(res_b.cut)
    assert diag_a == diag_b
    assert anneal_a == anneal_b


def test_tpccap_sa_partition_rejects_negative_steps() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="steps must be non-negative"):
        tpccap_sa_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            steps=-1,
        )


def test_tpccap_sa_partition_rejects_non_positive_temperatures() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="temp0 must be positive"):
        tpccap_sa_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            temp0=0.0,
        )
    with pytest.raises(ValueError, match="temp_end must be positive"):
        tpccap_sa_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            temp_end=-0.1,
        )


@pytest.mark.parametrize(
    "probability",
    [1.1, Decimal("1.00000000000000001"), Decimal("-1e-1000")],
)
def test_tpccap_sa_partition_rejects_invalid_swap_probability(
    probability: float | Decimal,
) -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        tpccap_sa_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            p_swap=probability,
        )


@pytest.mark.parametrize(
    ("anneal_kwargs", "match"),
    [
        ({"steps": True}, "steps must be an integer"),
        ({"temp0": True}, "temp0 must be numeric, not boolean"),
        ({"temp_end": "invalid"}, "temp_end must be numeric"),
        ({"p_swap": float("inf")}, "p_swap must be finite"),
    ],
)
def test_tpccap_sa_partition_rejects_invalid_annealing_parameter_types(
    anneal_kwargs: dict[str, object], match: str
) -> None:
    sp = all_pairs_shortest_paths([[1], [0]])

    with pytest.raises(ValueError, match=match):
        tpccap_sa_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            **anneal_kwargs,
        )


@pytest.mark.parametrize("probability", ["0.0", Decimal("-0"), Decimal("1")])
def test_tpccap_sa_partition_normalizes_numeric_annealing_parameters(
    probability: str | Decimal,
) -> None:
    sp = all_pairs_shortest_paths([[1], [0]])

    res, _diag, anneal = tpccap_sa_partition(
        n=2,
        weights={(0, 1): 1.0},
        n_qpus=2,
        capacity=1,
        comm_ports_per_qpu=1,
        sp=sp,
        seed=3,
        steps=3,
        temp0="1.0",
        temp_end="0.1",
        p_swap=probability,
    )

    assert sorted(res.loads) == [1, 1]
    assert anneal.steps == 3


def test_tpccap_partition_rejects_invalid_control_parameters() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="comm_ports_per_qpu must be non-negative"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=-1,
            sp=sp,
        )
    with pytest.raises(ValueError, match="max_passes must be non-negative"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            max_passes=-1,
        )
    with pytest.raises(ValueError, match="max_candidate_qpus must be positive"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            max_candidate_qpus=0,
        )


def test_tpccap_sa_partition_rejects_negative_comm_ports() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="comm_ports_per_qpu must be non-negative"):
        tpccap_sa_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=-1,
            sp=sp,
        )


def test_tpccap_partition_handles_candidate_window_extremes() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    weights = {(0, 1): 1.0}

    # smallest valid window
    res_small, _ = tpccap_partition(
        n=2,
        weights=weights,
        n_qpus=2,
        capacity=1,
        comm_ports_per_qpu=1,
        sp=sp,
        max_candidate_qpus=1,
        seed=0,
    )
    assert sorted(res_small.loads) == [1, 1]

    # larger-than-n_qpus window should still work and be clipped internally
    res_large, _ = tpccap_partition(
        n=2,
        weights=weights,
        n_qpus=2,
        capacity=1,
        comm_ports_per_qpu=1,
        sp=sp,
        max_candidate_qpus=10,
        seed=0,
    )
    assert sorted(res_large.loads) == [1, 1]


def test_tpccap_partition_rejects_invalid_objective_parameters() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="w_dist must be non-negative"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            w_dist=-0.1,
        )
    with pytest.raises(ValueError, match="w_port must be finite"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            w_port=float("nan"),
        )
    with pytest.raises(ValueError, match="congestion_routing"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            congestion_routing="bad",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("objective_kwargs", "match"),
    [
        ({"w_dist": True}, "w_dist must be numeric, not boolean"),
        ({"w_port": "invalid"}, "w_port must be numeric"),
        ({"w_cong": float("inf")}, "w_cong must be finite"),
    ],
)
def test_tpccap_partition_rejects_invalid_objective_parameter_types(
    objective_kwargs: dict[str, object], match: str
) -> None:
    sp = all_pairs_shortest_paths([[1], [0]])

    with pytest.raises(ValueError, match=match):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            **objective_kwargs,
        )


def test_tpccap_partition_normalizes_numeric_objective_parameters() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])

    res, diag = tpccap_partition(
        n=2,
        weights={(0, 1): 1.0},
        n_qpus=2,
        capacity=1,
        comm_ports_per_qpu=1,
        sp=sp,
        w_dist="1.0",
        w_port="5.0",
        w_cong="0.05",
    )

    assert sorted(res.loads) == [1, 1]
    assert diag.weighted_cut_distance == pytest.approx(1.0)


@pytest.mark.parametrize("variant", ["tpccap", "tpccap_sa"])
@pytest.mark.parametrize("integer", [int, np.int64])
def test_topology_search_uses_exact_integer_objective_coefficients(
    variant: str, integer: Any
) -> None:
    weights = {(0, 1): 1.0, (0, 3): 3.0, (1, 2): 3.0, (2, 3): 1.0}
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])
    large = 2**53
    controls = dict(seed=0, w_dist=large, w_port=integer(large + 1), w_cong=0.0)
    _, seed = tpccap_partition(4, weights, 3, 2, 0, paths, max_passes=0, **controls)

    # The first beneficial move adds two weighted hops and drops two units
    # of port pressure. Its exact gain is two, which opens a second move
    # into a much cheaper placement.
    if variant == "tpccap":
        result, diagnostics = tpccap_partition(
            4, weights, 3, 2, 0, paths, max_passes=2, **controls
        )
    else:
        result, diagnostics, _ = tpccap_sa_partition(
            4, weights, 3, 2, 0, paths, steps=0, anneal_w_cong=None, **controls
        )

    assert (seed.weighted_cut_distance, seed.port_overflow_l2) == (6.0, 8.0)
    assert result.cut == diagnostics.weighted_cut_distance == 2.0
    assert diagnostics.port_overflow_l2 == 8.0
    assert sorted(result.loads) == [0, 2, 2]


def test_partitioners_reject_bool_capacity_parameters() -> None:
    with pytest.raises(ValueError, match="capacity must be an integer"):
        heavy_edge_clustering_partition(
            n=1,
            weights={},
            n_qpus=1,
            capacity=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="n_qpus must be an integer"):
        balanced_greedy_partition(
            n=1,
            weights={},
            n_qpus=True,  # type: ignore[arg-type]
            capacity=1,
        )


def test_partitioners_reject_non_integer_n() -> None:
    with pytest.raises(ValueError, match="n must be an integer"):
        tpccap_partition(
            n=1.5,  # type: ignore[arg-type]
            weights={},
            n_qpus=1,
            capacity=2,
            comm_ports_per_qpu=0,
            sp=all_pairs_shortest_paths([[]]),
        )


class PartitionCount(IntEnum):
    PORTS = 1
    CAPACITY = 2
    QPUS = 3
    QUBITS = 5


@pytest.mark.parametrize("integer", [PartitionCount, np.int8])
def test_partitioners_normalize_integral_sizes_and_controls(integer: Any) -> None:
    weights = {(0, 1): 3.0, (1, 2): 2.0, (2, 3): 1.0, (3, 4): 2.0}
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])
    n, qpus, capacity, ports = map(integer, (5, 3, 2, 1))
    baseline = heavy_edge_clustering_partition(5, weights, 3, 2)
    assert heavy_edge_clustering_partition(n, weights, qpus, capacity) == baseline
    assert balanced_greedy_partition(n, weights, qpus, capacity, seed=0) == (
        balanced_greedy_partition(5, weights, 3, 2, seed=0)
    )
    assert tpccap_partition(
        n,
        weights,
        qpus,
        capacity,
        ports,
        paths,
        seed=0,
        max_passes=integer(3),
        max_candidate_qpus=integer(2),
    ) == (
        tpccap_partition(
            5, weights, 3, 2, 1, paths, seed=0, max_passes=3, max_candidate_qpus=2
        )
    )
    assert tpccap_sa_partition(
        n, weights, qpus, capacity, ports, paths, seed=0, steps=integer(3)
    ) == tpccap_sa_partition(5, weights, 3, 2, 1, paths, seed=0, steps=3)


def test_partition_capacity_product_is_computed_after_integer_normalization() -> None:
    # 150 physical slots exceed the range of the inputs' narrow dtype.
    result = balanced_greedy_partition(
        np.int16(130), {}, np.int8(3), np.int8(50), seed=0
    )

    assert result.loads == [44, 43, 43]
    assert len(result.part) == 130
    assert result.cut == 0.0


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_partitioners_reject_numpy_durations_as_integer_controls(unit: str) -> None:
    count = np.timedelta64(1, unit)
    with pytest.raises(ValueError, match="capacity must be an integer"):
        balanced_greedy_partition(1, {}, 1, count)
    with pytest.raises(ValueError, match="seed must be an integer"):
        balanced_greedy_partition(1, {}, 1, 1, seed=count)
    paths = QpuShortestPaths(dist=[[0, count], [count, 0]], next_hop=[[0, 1], [0, 1]])
    with pytest.raises(ValueError, match="distances must contain integers"):
        tpccap_partition(2, {(0, 1): 1.0}, 2, 1, 1, paths)


@pytest.mark.parametrize(
    ("balance", "message"),
    [
        (-0.1, "alpha_balance must be non-negative"),
        (Decimal("-1e-1000"), "alpha_balance must be non-negative"),
        (float("nan"), "alpha_balance must be finite"),
    ],
)
def test_balanced_greedy_partition_rejects_invalid_alpha_balance(
    balance: float | Decimal, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        balanced_greedy_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=1,
            capacity=2,
            alpha_balance=balance,
        )


def test_tpccap_sa_partition_zero_qubits_still_validates_comm_ports() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="comm_ports_per_qpu must be non-negative"):
        tpccap_sa_partition(
            n=0,
            weights={},
            n_qpus=2,
            capacity=0,
            comm_ports_per_qpu=-1,
            sp=sp,
            steps=1,
        )


def test_tpccap_partition_rejects_shortest_path_dimension_mismatch() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="shortest-path dimensions"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=3,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
        )


def test_tpccap_sa_partition_rejects_shortest_path_dimension_mismatch() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match="shortest-path dimensions"):
        tpccap_sa_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=3,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            steps=1,
        )


@pytest.mark.parametrize("variant", ["tpccap", "tpccap_sa"])
@pytest.mark.parametrize("field", ["distance", "next_hop"])
@pytest.mark.parametrize(
    ("payload", "as_row", "message"),
    [
        (None, False, "must be a sequence of rows"),
        (0, True, "rows must be sequences"),
        ({0: 20, 1: 30}, True, "rows must be sequences"),
    ],
)
def test_tpccap_rejects_malformed_shortest_path_tables(
    variant: str, field: str, payload: object, as_row: bool, message: str
) -> None:
    distances = [[0, 1], [1, 0]]
    next_hops = [[0, 1], [0, 1]]
    valid = distances if field == "distance" else next_hops
    malformed = [payload, valid[1]] if as_row else payload
    paths = QpuShortestPaths(
        dist=malformed if field == "distance" else distances,
        next_hop=malformed if field == "next_hop" else next_hops,
    )

    with pytest.raises(ValueError, match=f"shortest-path {field} {message}"):
        _run_tpccap_variant(
            variant,
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=paths,
        )


@pytest.mark.parametrize("mode", ["ecmp", "single_path"])
@pytest.mark.parametrize("array_rows", [False, True])
def test_tpccap_preserves_numpy_shortest_path_matrices(
    mode: str, array_rows: bool
) -> None:
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])
    distances, hops = np.array(paths.dist), np.array(paths.next_hop)
    array_paths = QpuShortestPaths(
        dist=list(distances) if array_rows else distances,
        next_hop=list(hops) if array_rows else hops,
        adj=paths.adj,
    )
    options = dict(
        n=3,
        weights={(0, 1): 2.0, (1, 2): 1.0},
        n_qpus=3,
        capacity=1,
        comm_ports_per_qpu=1,
        seed=0,
        congestion_routing=mode,
    )

    assert tpccap_partition(sp=array_paths, **options) == tpccap_partition(
        sp=paths, **options
    )


def test_tpccap_partition_rejects_invalid_next_hop_values() -> None:
    sp = QpuShortestPaths(
        dist=[[0, 1], [1, 0]],
        next_hop=[[0, 2], [0, 1]],
    )
    with pytest.raises(ValueError, match="next_hop"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
        )


@pytest.mark.parametrize(
    ("distance", "message"),
    [
        (UNREACHABLE_DISTANCE, "next_hop must agree with distances"),
        (2, "next_hop must agree with distances"),
        ("1", "distances must contain integers"),
    ],
)
def test_single_path_partitioner_checks_routes_against_distances(
    distance: int | str,
    message: str,
) -> None:
    paths = QpuShortestPaths(
        dist=[[0, distance], [distance, 0]],  # type: ignore[list-item]
        next_hop=[[0, 1], [0, 1]],
    )

    with pytest.raises(ValueError, match=message):
        tpccap_partition(
            2, {(0, 1): 1.0}, 2, 1, 1, paths, congestion_routing="single_path"
        )


def test_single_path_partitioner_rejects_false_disconnections() -> None:
    missing = UNREACHABLE_DISTANCE
    paths = QpuShortestPaths(
        dist=[[0, 1, missing], [1, 0, 1], [missing, 1, 0]],
        next_hop=[[0, 1, -1], [0, 1, 2], [-1, 1, 2]],
    )

    with pytest.raises(ValueError, match="does not match the graph's distance"):
        tpccap_partition(
            3, {(0, 2): 1.0}, 3, 1, 1, paths, congestion_routing="single_path"
        )


@pytest.mark.parametrize("partitioner", [tpccap_partition, tpccap_sa_partition])
def test_ecmp_partitioners_reject_false_disconnections_on_empty_input(
    partitioner: Any,
) -> None:
    missing = UNREACHABLE_DISTANCE
    paths = QpuShortestPaths(
        dist=[[0, 1, missing], [1, 0, 1], [missing, 1, 0]],
        next_hop=[[0, 1, -1], [0, 1, 2], [-1, 1, 2]],
    )

    with pytest.raises(ValueError, match="does not match the graph's distance"):
        partitioner(0, {}, 3, 1, 1, paths)


def test_tpccap_sa_partition_rejects_negative_distances() -> None:
    sp = QpuShortestPaths(
        dist=[[0, -1], [-1, 0]],
        next_hop=[[0, 1], [0, 1]],
    )
    with pytest.raises(ValueError, match="distances must be non-negative"):
        tpccap_sa_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            steps=1,
        )


def test_tpccap_partition_rejects_asymmetric_distances() -> None:
    sp = QpuShortestPaths(
        dist=[[0, 1], [2, 0]],
        next_hop=[[0, 1], [0, 1]],
    )
    with pytest.raises(ValueError, match="distances must be symmetric"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
        )


def test_tpccap_partition_rejects_nonzero_distance_diagonal() -> None:
    sp = QpuShortestPaths(
        dist=[[1, 1], [1, 0]],
        next_hop=[[0, 1], [0, 1]],
    )
    with pytest.raises(ValueError, match="distance diagonal"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
        )


def test_tpccap_partition_rejects_invalid_next_hop_diagonal() -> None:
    sp = QpuShortestPaths(
        dist=[[0, 1], [1, 0]],
        next_hop=[[1, 1], [0, 1]],
    )
    with pytest.raises(ValueError, match="next_hop diagonal"):
        tpccap_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
        )


def test_tpccap_sa_partition_rejects_invalid_next_hop_diagonal() -> None:
    sp = QpuShortestPaths(
        dist=[[0, 1], [1, 0]],
        next_hop=[[1, 1], [0, 1]],
    )
    with pytest.raises(ValueError, match="next_hop diagonal"):
        tpccap_sa_partition(
            n=2,
            weights={(0, 1): 1.0},
            n_qpus=2,
            capacity=1,
            comm_ports_per_qpu=1,
            sp=sp,
            steps=1,
        )


@pytest.mark.parametrize("variant", ["tpccap", "tpccap_sa"])
def test_tpccap_variants_penalize_unroutable_cuts_without_crashing(
    variant: str,
) -> None:
    part, cut, weighted_cut_distance, congestion_l2 = _run_tpccap_variant(
        variant,
        n=2,
        weights={(0, 1): 1.0},
        n_qpus=2,
        capacity=1,
        comm_ports_per_qpu=1,
        sp=_disconnected_two_qpu_paths(),
    )

    assert part == [0, 1]
    assert cut == 1.0
    assert weighted_cut_distance == float(UNREACHABLE_DISTANCE)
    assert congestion_l2 == float(UNREACHABLE_DISTANCE**2)


@pytest.mark.parametrize("strategy", ["single_path", "ecmp", "annealing"])
@pytest.mark.parametrize("congestion_source", ["gates", "ebits"])
def test_partition_diagnostics_use_the_router_unreachable_distance(
    strategy: str, congestion_source: str
) -> None:
    from qiskit import QuantumCircuit

    from quport.hypergraph import build_distributable_packets

    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    canonical = _disconnected_two_qpu_paths()
    distances = [[0, maxsize], [UNREACHABLE_DISTANCE, 0]]
    custom = QpuShortestPaths(distances, canonical.next_hop, [[], []])
    options = {
        "seed": 0,
        "packets": build_distributable_packets(circuit),
        "w_ebit": 1.0,
        "congestion_source": congestion_source,
    }

    def partition(paths: QpuShortestPaths):
        args = (2, {(0, 1): 2.0}, 2, 1, 1, paths)
        if strategy == "annealing":
            return tpccap_sa_partition(*args, steps=0, **options)
        return tpccap_partition(*args, congestion_routing=strategy, **options)

    result = partition(custom)
    assert result == partition(canonical)
    diagnostics = result[1]
    disconnected = float(UNREACHABLE_DISTANCE)
    assert diagnostics.weighted_cut_distance == 2 * disconnected
    assert diagnostics.weighted_ebit_distance == disconnected
    demand = disconnected if congestion_source == "ebits" else 2 * disconnected
    assert diagnostics.congestion_max == demand
    assert diagnostics.congestion_l2 == demand**2
    assert custom.dist == [[0, maxsize], [UNREACHABLE_DISTANCE, 0]]


@pytest.mark.parametrize("variant", ["tpccap", "tpccap_sa"])
def test_tpccap_variants_avoid_unroutable_cuts_when_capacity_permits(
    variant: str,
) -> None:
    part, cut, weighted_cut_distance, congestion_l2 = _run_tpccap_variant(
        variant,
        n=2,
        weights={(0, 1): 1.0},
        n_qpus=2,
        capacity=2,
        comm_ports_per_qpu=1,
        sp=_disconnected_two_qpu_paths(),
    )

    assert part == [0, 0]
    assert cut == 0.0
    assert weighted_cut_distance == 0.0
    assert congestion_l2 == 0.0


def test_tpccap_partition_combines_routable_and_unroutable_congestion() -> None:
    sp = QpuShortestPaths(
        dist=[
            [0, 1, UNREACHABLE_DISTANCE],
            [1, 0, UNREACHABLE_DISTANCE],
            [UNREACHABLE_DISTANCE, UNREACHABLE_DISTANCE, 0],
        ],
        next_hop=[[0, 1, -1], [0, 1, -1], [-1, -1, 2]],
    )

    result, diag = tpccap_partition(
        n=3,
        weights={(0, 1): 2.0, (0, 2): 3.0},
        n_qpus=3,
        capacity=1,
        comm_ports_per_qpu=2,
        sp=sp,
        congestion_routing="single_path",
    )

    assert sorted(result.part) == [0, 1, 2]
    assert result.cut == 5.0

    edge_loads = [
        (result.part[0], result.part[1], 2.0),
        (result.part[0], result.part[2], 3.0),
    ]
    routable_loads = [
        load
        for src, dst, load in edge_loads
        if sp.dist[src][dst] < UNREACHABLE_DISTANCE
    ]
    unroutable_loads = [
        load
        for src, dst, load in edge_loads
        if sp.dist[src][dst] >= UNREACHABLE_DISTANCE
    ]

    assert len(routable_loads) == 1
    assert len(unroutable_loads) == 1
    assert diag.weighted_cut_distance == sum(routable_loads) + sum(
        load * float(UNREACHABLE_DISTANCE) for load in unroutable_loads
    )
    assert diag.congestion_max == max(unroutable_loads) * float(UNREACHABLE_DISTANCE)
    assert diag.congestion_l2 == sum(load**2 for load in routable_loads) + sum(
        (load * float(UNREACHABLE_DISTANCE)) ** 2 for load in unroutable_loads
    )


def test_tpccap_partition_sums_unroutable_l2_per_qpu_pair() -> None:
    sp = QpuShortestPaths(
        dist=[
            [0, UNREACHABLE_DISTANCE, UNREACHABLE_DISTANCE],
            [UNREACHABLE_DISTANCE, 0, UNREACHABLE_DISTANCE],
            [UNREACHABLE_DISTANCE, UNREACHABLE_DISTANCE, 0],
        ],
        next_hop=[[0, -1, -1], [-1, 1, -1], [-1, -1, 2]],
    )

    result, diag = tpccap_partition(
        n=3,
        weights={(0, 1): 2.0, (0, 2): 3.0},
        n_qpus=3,
        capacity=1,
        comm_ports_per_qpu=2,
        sp=sp,
    )

    assert sorted(result.part) == [0, 1, 2]
    assert result.cut == 5.0
    assert diag.congestion_max == 3.0 * float(UNREACHABLE_DISTANCE)
    assert (
        diag.congestion_l2
        == (2.0 * float(UNREACHABLE_DISTANCE)) ** 2
        + (3.0 * float(UNREACHABLE_DISTANCE)) ** 2
    )


@pytest.mark.parametrize("w_cong", [0.0, 1.0])
def test_tpccap_keeps_combined_subnormal_virtual_link_squares(w_cong: float) -> None:
    weight = 2.0**-538 / UNREACHABLE_DISTANCE
    _, diagnostics = tpccap_partition(
        4,
        {(0, 1): weight, (0, 2): weight, (0, 3): weight},
        4,
        1,
        1,
        all_pairs_shortest_paths([[], [], [], []]),
        w_dist=0.0,
        w_port=0.0,
        w_cong=w_cong,
        max_passes=0,
    )

    assert diagnostics.congestion_l2 == ulp(0.0)


def test_tpccap_distance_search_compares_small_edges_alongside_large_ones() -> None:
    large_weight = 2**54
    weights = {(0, 1): 1.0, (0, 2): float(large_weight), (0, 3): float(large_weight)}
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])
    result, _ = tpccap_partition(
        4, weights, 3, 2, 1, paths, seed=0, w_dist=1.0, w_port=0.0, w_cong=0.0
    )

    # The feasible move shortens the unit-weight edge by one hop without
    # changing the total distance of the two large edges. For either
    # placement the weighted distance rounds to large_weight as a float.
    score = sum(
        int(weight) * paths.dist[result.part[first]][result.part[second]]
        for (first, second), weight in weights.items()
    )
    assert score == large_weight + 1


@pytest.mark.parametrize("variant", ["tpccap", "tpccap_sa"])
@pytest.mark.parametrize(
    ("w_dist", "w_cong", "traffic_scale"),
    [(ulp(0.0), 0.0, 1.0), (0.0, ulp(0.0), 1.0), (0.0, 1.0, 2.0**-540)],
)
def test_tpccap_search_preserves_underflowing_objective_terms(
    variant: str, w_dist: float, w_cong: float, traffic_scale: float
) -> None:
    paths = all_pairs_shortest_paths([[1], [0]])
    weights = {
        (0, 1): 0.125 * traffic_scale,
        (2, 3): 0.125 * traffic_scale,
        (1, 2): 0.0625 * traffic_scale,
    }
    options = dict(seed=0, w_dist=w_dist, w_port=0.0, w_cong=w_cong)
    seed, _ = tpccap_partition(4, weights, 2, 4, 1, paths, max_passes=0, **options)
    assert seed.cut > 0.0

    if variant == "tpccap":
        result, diagnostics = tpccap_partition(4, weights, 2, 4, 1, paths, **options)
    else:
        # Activate congestion only after the initial placement.
        options["w_cong"] = 0.0
        result, diagnostics, annealing = tpccap_sa_partition(
            4, weights, 2, 4, 1, paths, anneal_w_cong=w_cong, steps=4, **options
        )
        assert annealing.best_objective == 0.0

    # The sole active term rounds to zero for the seed's positive cut.
    # A fully colocated placement has a genuinely zero objective.
    assert len(set(result.part)) == 1
    assert result.cut == diagnostics.weighted_cut_distance == 0.0


def test_heavy_edge_clustering_splits_a_cluster_that_cannot_be_placed_whole() -> None:
    """First-fit leaves fragments; the last cluster must then be placed per vertex.

    Three tight pairs on two QPUs of capacity three fill each QPU to two, so the
    final pair fits nowhere as a unit and has to be split across both QPUs.
    """
    weights = {(0, 1): 5.0, (2, 3): 4.0, (4, 5): 3.0}

    part = heavy_edge_clustering_partition(6, weights, n_qpus=2, capacity=3)

    loads = [part.count(qpu) for qpu in range(2)]
    assert loads == [3, 3]
    # The two heaviest pairs stay together, and the lightest is the one split.
    assert part[0] == part[1]
    assert part[2] == part[3]
    assert part[4] != part[5]


def test_tpccap_sa_records_an_improvement_over_its_starting_partition() -> None:
    """Annealing must be able to improve on the TPCCAP seed and report it."""
    import random

    n = 12
    rng = random.Random(1)
    weights = {
        (i, j): float(rng.randint(1, 6))
        for i in range(n)
        for j in range(i + 1, n)
        if rng.random() < 0.45
    }
    # Four-QPU ring: each QPU neighbours the next one modulo four.
    sp = all_pairs_shortest_paths([[1, 3], [0, 2], [1, 3], [0, 2]])

    result, _diagnostics, anneal = tpccap_sa_partition(
        n, weights, n_qpus=4, capacity=4, comm_ports_per_qpu=1, sp=sp, seed=1, steps=400
    )

    assert anneal.steps == 400
    assert anneal.improved > 0
    assert anneal.accepted >= anneal.improved
    assert max(result.loads) <= 4
    assert result.loads == [result.part.count(qpu) for qpu in range(4)]

    # The same seed must reproduce the run exactly.
    repeat, _repeat_diagnostics, repeat_anneal = tpccap_sa_partition(
        n, weights, n_qpus=4, capacity=4, comm_ports_per_qpu=1, sp=sp, seed=1, steps=400
    )
    assert repeat.part == result.part
    assert repeat_anneal == anneal


def test_refinement_rejects_moves_that_do_not_reduce_the_cut() -> None:
    """Only strict improvements may be applied.

    An isolated vertex can always be relocated at zero cost; accepting such a
    move would churn the partition without improving it.
    """
    from quport.partition import refine_local_moves

    # An odd pass count is required: accepting neutral moves makes the partition
    # oscillate with period two, so an even count would land back on the start.
    for max_passes in (1, 3):
        part, loads = refine_local_moves(
            part=[0, 0],
            loads=[2, 0],
            nbrs=[[], []],
            capacity=2,
            max_passes=max_passes,
            seed=0,
        )

        assert part == [0, 0]
        assert loads == [2, 0]


@pytest.mark.parametrize(
    ("budget", "message"),
    [
        (True, "max_passes must be an integer"),
        (np.bool_(True), "max_passes must be an integer"),
        (1.0, "max_passes must be an integer"),
        (-1, "max_passes must be non-negative"),
    ],
)
def test_refinement_rejects_invalid_pass_budgets_before_moving(
    budget: Any, message: str
) -> None:
    from quport.partition import refine_local_moves

    part, loads = [0, 1], [1, 1]
    neighbors = [[(1, 1.0)], []]
    with pytest.raises(ValueError, match=message):
        refine_local_moves(part, loads, neighbors, 2, max_passes=budget, seed=0)

    assert part == [0, 1]
    assert loads == [1, 1]


@pytest.mark.parametrize(
    ("budget", "expected"), [(np.int64(0), [0, 1]), (np.int64(1), [1, 1])]
)
def test_refinement_accepts_numpy_integer_pass_budgets(
    budget: Any, expected: list[int]
) -> None:
    from quport.partition import refine_local_moves

    part, loads = [0, 1], [1, 1]
    neighbors = [[(1, 1.0)], []]
    result, counts = refine_local_moves(
        part, loads, neighbors, 2, max_passes=budget, seed=0
    )

    assert result is part and counts is loads
    assert result == expected
    assert counts == [expected.count(qpu) for qpu in range(2)]


@pytest.mark.parametrize(
    ("counter_type", "capacity"), [(np.int8, 128), (np.uint8, 256)]
)
def test_refinement_preserves_capacity_with_narrow_load_counters(
    counter_type: Any, capacity: int
) -> None:
    from quport.partition import refine_local_moves

    part = [0] * (capacity - 1) + [1, 1]
    neighbors: list[list[tuple[int, float]]] = [[] for _ in part]
    # Both remote qubits want the single free slot. The strong local edge
    # keeps their common neighbor in place throughout refinement.
    neighbors[0] = [(1, 100.0), (capacity - 1, 1.0), (capacity, 1.0)]
    expected_part, _ = refine_local_moves(
        part.copy(), [capacity - 1, 2], neighbors, capacity, seed=0
    )
    loads = [counter_type(capacity - 1), counter_type(2)]

    refined, updated_loads = refine_local_moves(
        part, loads, neighbors, capacity, seed=0
    )

    assert refined is part
    assert updated_loads is loads
    assert refined == expected_part
    assert loads == [refined.count(0), refined.count(1)] == [capacity, 1]


def test_refinement_uses_the_validated_integer_load_for_capacity() -> None:
    from quport.partition import refine_local_moves

    class InclusiveCount(int):
        def __lt__(self, other: int) -> bool:
            return int(self) <= int(other)

    part = [0, 0, 1]
    loads: list[int] = [InclusiveCount(2), 1]
    neighbors = [[(1, 100.0), (2, 1.0)], [], []]

    refined, counts = refine_local_moves(part, loads, neighbors, 2, seed=0)

    assert refined is part
    assert counts is loads
    assert refined == [0, 0, 1]
    assert list(map(int, counts)) == [2, 1]


def test_refinement_compares_the_validated_integer_qpu_labels() -> None:
    from quport.interaction import cut_weight
    from quport.partition import refine_local_moves

    class ScopedQPU(int):
        def __ne__(self, other: object) -> bool:
            return isinstance(other, ScopedQPU) and int(self) != int(other)

    part: list[int] = [ScopedQPU(0), 1, 1]
    neighbors = [[(1, 1.0)], [(2, 100.0)], []]
    weights = {(0, 1): 1.0, (1, 2): 100.0}
    assert cut_weight(weights, part) == 1.0

    refined, counts = refine_local_moves(part, [1, 2], neighbors, 3, seed=0)

    assert refined == [1, 1, 1]
    assert counts == [0, 3]
    assert cut_weight(weights, refined) == 0.0


def test_refinement_detaches_loads_when_they_share_the_placement_list() -> None:
    from quport.interaction import cut_weight
    from quport.partition import refine_local_moves

    shared = [1, 2, 1, 0]
    assert [shared.count(qpu) for qpu in range(4)] == shared
    neighbors = [[], [(3, 1.0)], [], []]

    part, loads = refine_local_moves(
        shared, shared, neighbors, capacity=2, max_passes=1, seed=0
    )

    assert part is shared
    assert part == [1, 0, 1, 0]
    assert loads == [part.count(qpu) for qpu in range(4)] == [2, 2, 0, 0]
    assert loads is not shared
    assert cut_weight({(1, 3): 1.0}, part) == 0.0


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("overlap", [True, False])
def test_refinement_preserves_capacity_for_numpy_views(
    overlap: bool, mapped: bool, tmp_path: Path
) -> None:
    from quport.partition import refine_local_moves

    shape = (4, 2)
    storage = (
        np.memmap(tmp_path / "storage.bin", mode="w+", shape=shape, dtype=np.int64)
        if mapped
        else np.empty(shape, dtype=np.int64)
    )
    part = storage[:, 0]
    loads = storage[:, 0 if overlap else 1]
    part[:] = loads[:] = [1, 2, 1, 0]
    neighbors = [[], [(3, 1.0)], [], []]

    refined, counts = refine_local_moves(
        part, loads, neighbors, capacity=2, max_passes=1, seed=0
    )

    assert refined is part
    assert part.tolist() == [1, 0, 1, 0]
    assert list(counts) == [2, 2, 0, 0]
    assert max(np.bincount(part)) <= 2
    if overlap:
        assert counts is not loads
        assert loads.tolist() == part.tolist()
    else:
        assert counts is loads
        assert loads.tolist() == [2, 2, 0, 0]


@pytest.mark.parametrize("view", ["direct", "buffer", "strided"])
def test_refinement_detaches_loads_from_independently_mapped_arrays(
    view: str, tmp_path: Path
) -> None:
    from quport.partition import refine_local_moves

    file = tmp_path / "shared.bin"
    part: np.ndarray = np.memmap(file, mode="w+", shape=4, dtype=np.int64)
    loads: np.ndarray = np.memmap(file, mode="r+", shape=4, dtype=np.int64)
    part[:] = [1, 2, 1, 0]
    if view == "buffer":
        part = np.frombuffer(memoryview(part), dtype=np.int64)
        loads = np.frombuffer(memoryview(loads), dtype=np.int64)
    elif view == "strided":
        part = np.lib.stride_tricks.as_strided(part, strides=part.strides)
        loads = np.lib.stride_tricks.as_strided(loads, strides=loads.strides)
    # These operands alias through their file, outside NumPy's overlap test.
    assert not np.shares_memory(part, loads)
    assert loads.tolist() == [1, 2, 1, 0]

    refined, counts = refine_local_moves(
        part, loads, [[], [(3, 1.0)], [], []], capacity=2, max_passes=1, seed=0
    )

    assert refined is part
    assert part.tolist() == loads.tolist() == [1, 0, 1, 0]
    assert counts is not loads
    assert counts == np.bincount(part, minlength=4).tolist() == [2, 2, 0, 0]


def test_refinement_accepts_disjoint_arrays_with_cyclic_owners() -> None:
    from quport.partition import refine_local_moves

    class Owner:
        def __init__(self, storage: np.ndarray) -> None:
            self.__array_interface__ = storage.__array_interface__
            self.base = self

    part_storage = np.array([1, 2, 1, 0], dtype=np.int64)
    load_storage = part_storage.copy()
    part = np.asarray(Owner(part_storage))
    loads = np.asarray(Owner(load_storage))

    refined, counts = refine_local_moves(
        part, loads, [[], [(3, 1.0)], [], []], capacity=2, max_passes=1, seed=0
    )

    assert refined is part and counts is loads
    assert part_storage.tolist() == [1, 0, 1, 0]
    assert load_storage.tolist() == [2, 2, 0, 0]


@pytest.mark.parametrize("readonly", ["part", "loads", "both"])
def test_refinement_returns_detached_results_for_readonly_numpy_arrays(
    readonly: str,
) -> None:
    from quport.partition import refine_local_moves

    part = np.array([0, 0, 1])
    loads = np.array([2, 1])
    if readonly in {"part", "both"}:
        part.setflags(write=False)
    if readonly in {"loads", "both"}:
        loads.setflags(write=False)
    neighbors = [[(2, 1.0)], [], [(0, 1.0)]]

    refined, counts = refine_local_moves(part, loads, neighbors, capacity=2, seed=0)

    assert refined is not part and list(refined) == [1, 0, 1]
    assert counts is not loads and list(counts) == [1, 2]
    assert part.tolist() == [0, 0, 1]
    assert loads.tolist() == [2, 1]


def test_refinement_detaches_a_numpy_view_with_overlapping_elements() -> None:
    from quport.partition import refine_local_moves

    backing = np.array([0], dtype=np.int64)
    part = np.ndarray((2,), dtype=backing.dtype, buffer=backing, strides=(0,))
    loads = [2, 0]

    refined, counts = refine_local_moves(
        part, loads, [[(1, -1.0)], []], capacity=2, max_passes=1, seed=0
    )

    assert refined is not part and list(refined) == [1, 0]
    assert counts is not loads and list(counts) == [1, 1]
    assert part.tolist() == [0, 0] and loads == [2, 0]


@pytest.mark.parametrize("view", ["readonly", "overlapping_elements"])
def test_refinement_protects_loads_aliased_by_a_writable_placement(view: str) -> None:
    from quport.partition import refine_local_moves

    if view == "readonly":
        part = np.array([1, 2, 1, 0])
        loads = part.view()
        loads.setflags(write=False)
        neighbors = [[], [(3, 1.0)], [], []]
        expected = [1, 0, 1, 0]
    else:
        part = np.array([1, 0])
        loads = np.ndarray((2,), dtype=part.dtype, buffer=part, strides=(0,))
        neighbors = [[(1, 1.0)], []]
        expected = [0, 0]
    original_part, original_loads = part.tolist(), loads.tolist()

    refined, counts = refine_local_moves(part, loads, neighbors, 2, seed=0)

    assert refined is not part and list(refined) == expected
    assert counts is not loads
    assert counts == [expected.count(qpu) for qpu in range(len(loads))]
    assert part.tolist() == original_part and loads.tolist() == original_loads


@pytest.mark.parametrize("overflow", [False, True])
def test_refinement_preserves_inputs_if_loads_exceed_array_dtype(
    overflow: bool,
) -> None:
    from quport.partition import refine_local_moves

    part = [0] * 127 + [1, 1]
    initial_part = part.copy()
    loads = np.array([127, 2], dtype=np.int8)
    neighbors: list[list[tuple[int, float]]] = [[] for _ in part]
    if overflow:
        neighbors[0] = [(1, 100.0), (127, 1.0), (128, 1.0)]
    else:
        neighbors[0] = [(127, 1.0)]
        neighbors[127] = [(128, 100.0)]

    refined, counts = refine_local_moves(part, loads, neighbors, 128, seed=0)

    assert [refined.count(qpu) for qpu in range(2)] == list(counts)
    if overflow:
        assert counts == [128, 1]
        assert refined is not part and counts is not loads
        assert part == initial_part and loads.tolist() == [127, 2]
    else:
        assert counts.tolist() == [126, 3]
        assert refined is part and counts is loads


@pytest.mark.parametrize("overflow", [False, True])
def test_refinement_preserves_inputs_if_qpu_ids_exceed_array_dtype(
    overflow: bool,
) -> None:
    from quport.partition import refine_local_moves

    part = np.repeat(np.arange(128, dtype=np.int8), 2)
    if not overflow:
        part = part[part != 127]
    initial_part = part.tolist()
    loads = [initial_part.count(qpu) for qpu in range(129)]
    initial_loads = loads.copy()
    neighbors: list[list[tuple[int, float]]] = [[] for _ in part]
    neighbors[0] = [(1, -1.0)]

    refined, counts = refine_local_moves(part, loads, neighbors, 2, seed=0)

    destination = 128 if overflow else 127
    assert set(refined[:2]) == {0, destination}
    assert counts[0] == counts[destination] == 1
    assert list(counts) == [list(refined).count(qpu) for qpu in range(len(loads))]
    if overflow:
        assert refined is not part and counts is not loads
        assert part.tolist() == initial_part and loads == initial_loads
    else:
        assert refined is part and counts is loads


@pytest.mark.parametrize(
    ("part", "loads", "neighbors", "message"),
    [
        ([0, 0, 1], [1, 2], [[], [], [(0, 1.0)]], "loads do not match"),
        ([0, 1, 1], [1, 2], [[(-1, 1.0)], [], []], "neighbor must be non-negative"),
        ([0, 0, 0], [3, 0], [[], [], []], "part exceeds capacity"),
    ],
)
def test_refinement_rejects_inconsistent_geometry_before_moving(
    part: list[int],
    loads: list[int],
    neighbors: list[list[tuple[int, float]]],
    message: str,
) -> None:
    from quport.partition import refine_local_moves

    original_part, original_loads = part.copy(), loads.copy()
    with pytest.raises(ValueError, match=message):
        refine_local_moves(part, loads, neighbors, capacity=2, max_passes=1, seed=0)

    assert part == original_part
    assert loads == original_loads


@pytest.mark.parametrize("neighbor", [0, 1])
@pytest.mark.parametrize(
    ("weight", "message"),
    [
        (True, "must be numeric, not boolean"),
        (np.bool_(True), "must be numeric, not boolean"),
        (float("inf"), "must be finite"),
        (float("nan"), "must be finite"),
        (10**400, "must be numeric"),
        (1 + 2j, "must be numeric"),
    ],
)
def test_refinement_rejects_invalid_arc_weights_before_moving(
    neighbor: int, weight: Any, message: str
) -> None:
    from quport.partition import refine_local_moves

    part, loads = [0, 1], [1, 1]
    with pytest.raises(ValueError, match=f"neighbor weight {message}"):
        refine_local_moves(part, loads, [[(neighbor, weight)], []], capacity=2, seed=0)

    assert part == [0, 1]
    assert loads == [1, 1]


def test_refinement_keeps_the_sign_of_a_small_cut_change() -> None:
    from quport.interaction import cut_weight
    from quport.partition import refine_local_moves

    weights = {
        (0, 1): 1e16,
        (0, 2): 1.0,
        (0, 3): 1.0,
        (0, 4): 1.0,
        (0, 5): 1e16,
        (0, 6): 1.0,
    }
    neighbors: list[list[tuple[int, float]]] = [[] for _ in range(7)]
    for (left, right), weight in weights.items():
        neighbors[left].append((right, weight))
        neighbors[right].append((left, weight))
    part = [0, 0, 0, 0, 0, 1, 1]
    original_cut = cut_weight(weights, part)

    refined, loads = refine_local_moves(
        part, [5, 2], neighbors, capacity=5, max_passes=1, seed=14
    )

    assert cut_weight(weights, refined) == original_cut
    assert loads == [5, 2]


def test_refinement_ignores_self_loops_when_scoring_a_move() -> None:
    from quport.interaction import cut_weight
    from quport.partition import refine_local_moves

    weights = {(0, 0): 2.0, (1, 1): 2.0, (0, 1): 1.0}
    part, loads = refine_local_moves(
        [0, 1], [1, 1], [[(0, 2.0), (1, 1.0)], [(1, 2.0), (0, 1.0)]], 2, seed=0
    )

    assert cut_weight(weights, part) == 0.0
    assert sorted(loads) == [0, 2]


@pytest.mark.parametrize("integer", [int, np.int64])
def test_refinement_uses_integer_affinities_before_rounding(integer: Any) -> None:
    from quport.partition import refine_local_moves

    large = 2**53
    part, loads = refine_local_moves(
        [0, 0, 1],
        [2, 1],
        [[(1, float(large)), (2, integer(large + 1))], [], []],
        capacity=2,
        seed=0,
    )
    assert part == [1, 0, 1]
    assert loads == [1, 2]


@pytest.mark.parametrize("incoming_weight", [1.0, 10.0])
def test_refinement_counts_incoming_arcs_when_scoring_a_move(
    incoming_weight: float,
) -> None:
    from quport.interaction import cut_weight
    from quport.partition import refine_local_moves

    weights = {(0, 1): 3.0, (2, 0): incoming_weight}
    part, loads = refine_local_moves(
        [0, 1, 0], [2, 1], [[(1, 3.0)], [], [(0, incoming_weight)]], 2, seed=0
    )

    assert cut_weight(weights, part) == min(3.0, incoming_weight)
    assert loads == [part.count(qpu) for qpu in range(2)]
    assert max(loads) <= 2


def test_refinement_compares_close_gains_before_filling_a_destination() -> None:
    from quport.interaction import cut_weight
    from quport.partition import refine_local_moves

    large = 2.0**53
    weights = {
        (0, 2): large,
        (0, 4): large,
        (0, 5): 1.0,
        (1, 3): 16.0,
        (1, 5): 1.0,
        (2, 3): 2 * large,
        (4, 5): 2 * large,
    }
    neighbors: list[list[tuple[int, float]]] = [[] for _ in range(6)]
    for (left, right), weight in weights.items():
        neighbors[left].append((right, weight))
        neighbors[right].append((left, weight))

    # Qubit 0 moves first. Its extra unit of affinity toward QPU 2 keeps the
    # last slot in QPU 1 open for qubit 1's much stronger connection there.
    part, loads = refine_local_moves(
        [0, 0, 1, 1, 2, 2], [2, 2, 2], neighbors, capacity=3, seed=1
    )

    assert part == [2, 1, 1, 1, 2, 2]
    assert loads == [0, 3, 3]
    assert cut_weight(weights, part) == large


def test_tpccap_candidate_budget_counts_only_feasible_destinations() -> None:
    weights = {
        (0, 3): 5.0,
        (0, 4): 2.0,
        (1, 2): 5.0,
        (1, 4): 6.0,
        (2, 4): 6.0,
        (3, 4): 1.0,
    }
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])
    params = dict(seed=0, max_candidate_qpus=1, w_port=0.0, w_cong=0.0)
    _, seed = tpccap_partition(5, weights, 3, 2, 1, paths, max_passes=0, **params)
    result, refined = tpccap_partition(
        5, weights, 3, 2, 1, paths, max_passes=1, **params
    )

    assert seed.weighted_cut_distance == 17.0
    assert refined.weighted_cut_distance == 14.0
    assert result.loads == [1, 2, 2]


def test_tpccap_shortlist_preserves_small_affinity_contributions() -> None:
    weights = {
        (0, 1): 2.0,
        (0, 4): 1e16,
        (0, 7): 1.0,
        (1, 2): 3.0,
        (3, 7): 1.0,
        (4, 5): 1e16,
        (4, 6): 2.0,
        (5, 6): 1.0,
        (5, 7): 1e16,
    }
    paths = all_pairs_shortest_paths([[1, 3], [0, 2], [1, 3], [0, 2]])

    result, diagnostics = tpccap_partition(
        8,
        weights,
        4,
        3,
        1,
        paths,
        seed=0,
        max_candidate_qpus=1,
        max_passes=2,
        w_dist=0.0,
        w_port=1.0,
        w_cong=0.0,
    )

    assert result.part[4] == result.part[5] == result.part[6]
    assert diagnostics.port_overflow_l2 == 1.0


def test_tpccap_shortlist_compares_close_sums_of_same_scale_weights() -> None:
    large = 2.0**52
    weights = {
        (0, 3): large + 2,
        (0, 6): large + 1,
        (1, 3): large + 2,
        (1, 5): large,
        (1, 6): large,
        (2, 6): large,
        (3, 4): large,
        (3, 5): large + 2,
        (3, 6): large + 1,
        (3, 7): large + 1,
        (3, 8): large,
        (4, 7): large,
        (4, 8): large,
    }
    paths = all_pairs_shortest_paths([[1], [0, 2], [1, 3], [2]])
    result, diagnostics = tpccap_partition(
        9,
        weights,
        4,
        3,
        1,
        paths,
        seed=4,
        max_candidate_qpus=1,
        max_passes=1,
        w_dist=0.0,
        w_port=1.0,
        w_cong=0.0,
    )

    # Qubit 3 has affinity 2*large+3 to QPU 2 and 2*large+4 to QPU 3.
    # Both sums round to the same float, but only QPU 3 improves port pressure.
    assert result.part[3] == 3
    assert diagnostics.port_overflow_l2 == 3.0


def test_heavy_edge_clustering_keeps_the_heaviest_edge_local() -> None:
    """Clusters must be merged in descending weight order.

    With capacity 2 only one of the three edges can stay internal; merging from
    the lightest end would cut the weight-10 edge instead of the weight-5 ones.
    """
    weights = {(0, 1): 5.0, (1, 2): 10.0, (2, 3): 5.0}

    part = heavy_edge_clustering_partition(4, weights, n_qpus=2, capacity=2)

    assert part[1] == part[2], "the heaviest edge must not be cut"
    assert part[0] != part[1]
    assert part[2] != part[3]
    assert sorted(part.count(qpu) for qpu in range(2)) == [2, 2]


def test_tpccap_honors_the_candidate_qpu_budget() -> None:
    """`max_candidate_qpus` must actually bound the per-vertex search.

    Narrowing the budget to a single candidate changes which moves TPCCAP can
    consider, so the resulting assignment differs from the wider search.
    """
    weights = {(0, 3): 1.0, (1, 3): 3.0, (1, 4): 2.0, (3, 4): 5.0}
    sp = all_pairs_shortest_paths([[1, 3], [0, 2], [1, 3], [0, 2]])

    narrow, narrow_diag = tpccap_partition(
        5, weights, 4, 2, 1, sp, seed=3, max_candidate_qpus=1
    )
    wide, wide_diag = tpccap_partition(
        5, weights, 4, 2, 1, sp, seed=3, max_candidate_qpus=4
    )

    assert narrow_diag.weighted_cut_distance == 7.0
    assert wide_diag.weighted_cut_distance == 6.0
    for result in (narrow, wide):
        assert max(result.loads) <= 2
        assert result.loads == [result.part.count(qpu) for qpu in range(4)]


def test_annealing_temperature_schedule_cools_rather_than_heats() -> None:
    """The schedule must run from `temp0` down to `temp_end`.

    Only the aggregate acceptance count is exposed, so the direction is checked
    through its signature: starting hot lets early steps accept worsening moves,
    so a run that cools accepts materially more than the same run reversed. The
    comparison is summed over a fixed seed set -- every value here is
    deterministic, and the margin is roughly 13%, far outside per-seed noise.
    """
    import random

    sp = all_pairs_shortest_paths([[1, 3], [0, 2], [1, 3], [0, 2]])
    hot, cold = 1e6, 1e-9

    def accepted(seed: int, temp0: float, temp_end: float) -> int:
        rng = random.Random(seed)
        n = 14
        weights = {
            (i, j): float(rng.randint(1, 9))
            for i in range(n)
            for j in range(i + 1, n)
            if rng.random() < 0.5
        }
        _result, _diag, anneal = tpccap_sa_partition(
            n,
            weights,
            4,
            4,
            1,
            sp,
            seed=seed,
            steps=400,
            temp0=temp0,
            temp_end=temp_end,
            p_swap=0.3,
        )
        return anneal.accepted

    seeds = range(10)
    cooling = sum(accepted(s, hot, cold) for s in seeds)
    heating = sum(accepted(s, cold, hot) for s in seeds)

    assert cooling > heating * 1.05


def test_balanced_greedy_accepts_capacity_beyond_float_range() -> None:
    result = balanced_greedy_partition(2, {(0, 1): 1.0}, 2, 10**400, seed=0)

    assert result.loads == [2, 0]
    assert result.cut == 0.0


@pytest.mark.parametrize("large", [float(2**53), 1e16])
def test_reported_cut_preserves_small_mirrored_edge_weights(large: float) -> None:
    from quport.interaction import cut_weight

    weights = {(0, 1): large, (1, 0): 1.0, (0, 2): 1.0}
    paths = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    results = (
        balanced_greedy_partition(3, weights, 3, 1, seed=0),
        tpccap_partition(3, weights, 3, 1, 1, paths, seed=0)[0],
        tpccap_sa_partition(3, weights, 3, 1, 1, paths, seed=0, steps=1)[0],
    )

    for result in results:
        assert result.cut == cut_weight(weights, result.part) == large + 2.0


def test_greedy_tie_break_prefers_the_emptier_qpu() -> None:
    """With no interaction weight every QPU ties, so load must break the tie.

    Preferring the fuller QPU would fill QPU 0 before touching QPU 1, giving
    [0, 0, 1, 1] instead of the balanced alternation.
    """
    result = balanced_greedy_partition(
        4, {}, n_qpus=2, capacity=2, seed=0, alpha_balance=0.0
    )

    assert result.part == [0, 1, 0, 1]
    assert result.loads == [2, 2]


def test_tpccap_congestion_weight_changes_the_partition() -> None:
    """`w_cong` must actually scale the congestion term of the objective."""
    import random

    rng = random.Random(5)
    n = 12
    weights = {
        (i, j): float(rng.randint(1, 6))
        for i in range(n)
        for j in range(i + 1, n)
        if rng.random() < 0.5
    }
    sp = all_pairs_shortest_paths([[1, 3], [0, 2], [1, 3], [0, 2]])

    ignored, _ = tpccap_partition(n, weights, 4, 4, 1, sp, seed=5, w_cong=0.0)
    dominant, _ = tpccap_partition(n, weights, 4, 4, 1, sp, seed=5, w_cong=500.0)

    assert ignored.part != dominant.part


def test_tpccap_sa_single_step_anneals_at_the_end_temperature() -> None:
    """With one step there is no schedule to interpolate, so `temp0` must not matter.

    `tpccap_sa_partition` interpolates temperature over `steps - 1` intervals, which
    is undefined for `steps <= 1`; the code collapses that case to `temp_end`. Reading
    `temp0` there instead would let a starting temperature nobody reaches decide
    whether a worsening move is accepted.
    """
    sp = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    weights = {
        (0, 1): 4.0,
        (0, 2): 1.0,
        (1, 2): 4.0,
        (2, 3): 1.0,
        (3, 4): 4.0,
        (4, 5): 4.0,
        (3, 5): 1.0,
        (0, 5): 2.0,
    }

    def run_one_step(temp0: float) -> tuple[list[int], int, float]:
        result, _diagnostics, anneal = tpccap_sa_partition(
            n=6,
            weights=weights,
            n_qpus=3,
            capacity=4,
            comm_ports_per_qpu=1,
            sp=sp,
            seed=0,
            steps=1,
            temp0=temp0,
            temp_end=0.02,
        )
        return result.part, anneal.accepted, result.cut

    hot_start = run_one_step(1000.0)
    cold_start = run_one_step(0.02)

    assert hot_start == cold_start
    # The end temperature is cold enough to reject the single worsening proposal.
    assert hot_start[1] == 0


def test_annealing_interpolates_extreme_finite_temperatures() -> None:
    paths = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    weights = {
        (0, 2): 5.0,
        (0, 3): 3.0,
        (1, 3): 7.0,
        (1, 4): 2.0,
        (1, 5): 1.0,
        (3, 4): 8.0,
    }
    _, _, anneal = tpccap_sa_partition(
        6,
        weights,
        3,
        3,
        1,
        paths,
        seed=0,
        steps=3,
        p_swap=1.0,
        temp0=1e-300,
        temp_end=1e300,
    )

    # The middle temperature is 1, so its worsening proposal is rejected.
    # Forming the endpoint ratio overflows and would accept it unconditionally.
    assert anneal.accepted == 1


def test_annealing_preserves_acceptance_across_distant_binary_exponents() -> None:
    from math import exp, ldexp

    paths = all_pairs_shortest_paths([[1, 4], [0, 2], [1, 3], [2, 4], [0, 3]])
    weights = {
        (0, 1): 8.0,
        (0, 2): 17.0,
        (0, 3): 33.0,
        (0, 4): 37.0,
        (1, 2): 45.0,
        (1, 3): 32.0,
        (1, 4): 4.0,
        (2, 3): 42.0,
        (2, 4): 31.0,
        (3, 4): 45.0,
    }
    start = ldexp(27 / 64, 400)
    end = ldexp(125 / 512, -800)
    temperature = 45 / 128
    coefficient = float.fromhex("0x1.a8dfb16f6bdb0p-7")
    # Seed nine's second proposal increases weighted distance by sixteen.
    # Its draw lies just above the threshold at the exact one-third step.
    draw = float.fromhex("0x1.1bc956bbedbefp-1")
    assert Fraction(temperature) ** 3 == Fraction(start) ** 2 * Fraction(end)
    assert exp(-16 * coefficient / temperature) < draw

    result, diagnostics, anneal = tpccap_sa_partition(
        5,
        weights,
        5,
        1,
        0,
        paths,
        seed=9,
        steps=4,
        temp0=start,
        temp_end=end,
        p_swap=1.0,
        w_dist=coefficient,
        w_port=0.0,
        w_cong=0.0,
        anneal_w_cong=None,
    )

    assert result.part == [2, 0, 1, 4, 3]
    assert diagnostics.weighted_cut_distance == 412
    assert anneal.best_objective == float(412 * Fraction(coefficient))
    assert (anneal.accepted, anneal.improved) == (2, 1)


def test_annealing_resolves_an_interpolated_temperature_near_acceptance() -> None:
    from decimal import Context, Decimal

    paths = all_pairs_shortest_paths([[1, 4], [0, 2], [1, 3], [2, 4], [0, 3]])
    weights = {
        (0, 1): 8.0,
        (0, 2): 17.0,
        (0, 3): 33.0,
        (0, 4): 37.0,
        (1, 2): 45.0,
        (1, 3): 32.0,
        (1, 4): 4.0,
        (2, 3): 42.0,
        (2, 4): 31.0,
        (3, 4): 45.0,
    }
    start = float.fromhex("0x1.affffffffffe8p+398")
    end = float.fromhex("0x1.f3ffffffffff3p-803")
    temperature = float.fromhex("0x1.67ffffffffff0p-2")
    lower = nextafter(temperature, 0.0)
    upper = nextafter(temperature, float("inf"))
    product = Fraction(start) ** 2 * Fraction(end)
    assert ((Fraction(lower) + Fraction(temperature)) / 2) ** 3 < product
    assert product < ((Fraction(upper) + Fraction(temperature)) / 2) ** 3

    # Seed nine proposes a distance increase of sixteen at the one-third
    # step. The temperature one ULP below the nearest float rejects it.
    coefficient = float.fromhex("0x1.a8dfb16f6bd34p-7")
    draw = float.fromhex("0x1.1bc956bbedbefp-1")
    cutoff = Fraction(Context(prec=80).ln(Decimal.from_float(draw)))
    assert -16 * Fraction(coefficient) / Fraction(lower) < cutoff
    assert -16 * Fraction(coefficient) / Fraction(temperature) > cutoff

    result, diagnostics, anneal = tpccap_sa_partition(
        5,
        weights,
        5,
        1,
        0,
        paths,
        seed=9,
        steps=4,
        temp0=start,
        temp_end=end,
        p_swap=1.0,
        w_dist=coefficient,
        w_port=0.0,
        w_cong=0.0,
        anneal_w_cong=None,
    )

    assert result.part == [3, 4, 1, 0, 2]
    assert diagnostics.weighted_cut_distance == 438
    assert (anneal.accepted, anneal.improved) == (3, 0)


@pytest.mark.parametrize(
    ("temperature", "weight", "accepted"),
    [(1e300, 2.7132671777744694e299, 2), (1e308, 2.71326717777452e307, 1)],
)
@pytest.mark.parametrize("constant", [True, False])
def test_annealing_keeps_temperatures_within_the_supplied_endpoints(
    temperature: float, weight: float, accepted: int, constant: bool
) -> None:
    paths = all_pairs_shortest_paths([[1], [0]])
    temp_end = temperature if constant else nextafter(temperature, float("inf"))

    # Either swap from the seed cuts both edges. For this seed, the middle
    # acceptance draw lies between the probability at the supplied temperature
    # and the one obtained by exponentiating its rounded logarithm.
    result, _, anneal = tpccap_sa_partition(
        4,
        {(0, 1): weight, (2, 3): weight},
        2,
        2,
        1,
        paths,
        seed=2,
        steps=3,
        temp0=temperature,
        temp_end=temp_end,
        p_swap=1.0,
        w_port=0.0,
        w_cong=0.0,
        anneal_w_cong=None,
    )

    assert result.cut == anneal.best_objective == 0.0
    assert anneal.accepted == accepted


def test_annealing_keeps_a_geometric_temperature_between_close_endpoints() -> None:
    from decimal import Context

    paths = all_pairs_shortest_paths([[1], [0]])
    start = 1e300
    end = nextafter(start, float("inf"), steps=30)
    weight = float.fromhex("0x1.5485ead0d25b3p+997")
    draw = float.fromhex("0x1.d071ef2583660p-6")
    context = Context(prec=100)
    midpoint = context.sqrt(
        context.multiply(Decimal.from_float(start), Decimal.from_float(end))
    )
    cutoff = Fraction(context.ln(Decimal.from_float(draw)))
    assert -2 * Fraction(weight) / Fraction(start) < cutoff
    assert -2 * Fraction(weight) / Fraction(float(midpoint)) > cutoff

    _, _, anneal = tpccap_sa_partition(
        4,
        {(0, 1): weight, (2, 3): weight},
        2,
        2,
        1,
        paths,
        seed=1,
        steps=3,
        temp0=start,
        temp_end=end,
        p_swap=1.0,
        w_port=0.0,
        w_cong=0.0,
        anneal_w_cong=None,
    )

    assert anneal.accepted == 2


def test_nearby_geometric_temperature_rounds_an_exact_arithmetic_tie_down() -> None:
    from quport.partition import _nearby_geometric_temperature

    low = nextafter(1.0, float("inf"))
    high = nextafter(low, float("inf"))
    start, end = Fraction(low), Fraction(high)
    assert float((start + end) / 2) == high

    intervals = 10**12
    middle = intervals // 2
    for step, expected in ((middle - 1, low), (middle, low), (middle + 1, high)):
        assert _nearby_geometric_temperature(start, end, step, intervals) == expected
        assert (
            _nearby_geometric_temperature(end, start, intervals - step, intervals)
            == expected
        )


@pytest.mark.parametrize(
    ("start", "end", "middle", "seed", "edge_weight", "accepted"),
    [
        (0.75, 0.75 / 64, 0.09375, 1, "0x1.139c16c9b9336p-5", 3),
        (1.0, 1.0 / 64, 0.125, 1, "0x1.6f7ac90cf6ef4p-5", 1),
        (2.0**-1000, 2.0**1002, 2.0, 0, "0x1.5e1d475f8f1f5p-1", 2),
    ],
)
def test_annealing_keeps_exact_temperatures_between_binary_scaled_endpoints(
    start: float, end: float, middle: float, seed: int, edge_weight: str, accepted: int
) -> None:
    # The seeded middle proposal is sensitive to the exact geometric mean.
    assert Fraction(middle) ** 2 == Fraction(start) * Fraction(end)
    weight = float.fromhex(edge_weight)
    paths = all_pairs_shortest_paths([[1], [0]])

    _, _, anneal = tpccap_sa_partition(
        4,
        {(0, 1): weight, (2, 3): weight},
        2,
        2,
        1,
        paths,
        seed=seed,
        steps=3,
        temp0=start,
        temp_end=end,
        p_swap=1.0,
        w_port=0.0,
        w_cong=0.0,
        anneal_w_cong=None,
    )

    assert anneal.accepted == accepted


def test_annealing_rounds_the_geometric_midpoint_before_acceptance() -> None:
    from decimal import Context

    weights = {
        (0, 1): 3,
        (0, 2): 2,
        (0, 3): 7,
        (0, 4): 3,
        (0, 5): 10,
        (1, 2): 6,
        (1, 3): 10,
        (1, 5): 9,
        (2, 4): 1,
        (3, 4): 10,
        (4, 5): 8,
    }
    paths = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    context = Context(prec=100)
    midpoint = float(context.sqrt(Decimal.from_float(0.01)))
    coefficient = float.fromhex("0x1.5564ed06aad6bp-4")
    draw = float.fromhex("0x1.24114cc2c5f40p-5")
    cutoff = Fraction(context.ln(Decimal.from_float(draw)))
    delta = 4 * Fraction(coefficient)
    assert midpoint == 0.1
    assert -delta / Fraction(midpoint) < cutoff
    assert cutoff < -delta / Fraction(nextafter(midpoint, float("inf")))

    result, _, anneal = tpccap_sa_partition(
        6,
        weights,
        3,
        2,
        1,
        paths,
        seed=11,
        steps=7,
        temp0=1.0,
        temp_end=0.01,
        p_swap=1.0,
        w_dist=coefficient,
        w_port=0.0,
        w_cong=0.0,
        anneal_w_cong=None,
    )

    assert result.cut == 43.0
    assert result.loads == [2, 2, 2]
    assert anneal.best_objective == 43 * coefficient


@pytest.mark.parametrize("strict_decimal_defaults", [False, True])
@pytest.mark.parametrize("accept_first", [False, True])
def test_annealing_keeps_an_uphill_probability_above_the_seeded_draw(
    accept_first: bool, strict_decimal_defaults: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from decimal import Context, Decimal, DefaultContext, Inexact
    from fractions import Fraction

    paths = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    weights = {
        (0, 1): 2,
        (0, 4): 10,
        (0, 5): 6,
        (1, 2): 9,
        (1, 4): 3,
        (2, 3): 3,
        (2, 4): 9,
        (2, 5): 1,
        (3, 4): 8,
        (3, 5): 4,
        (4, 5): 8,
    }
    temperature = float.fromhex("0x1.1b2d19f6a6d80p+2")
    if not accept_first:
        temperature = nextafter(temperature, 0.0)

    # Seed zero's first proposed swap increases the cut by four. Its draw
    # lies between the real acceptance probabilities of these temperatures.
    draw = float.fromhex("0x1.9ea70df588b3cp-2")
    threshold = Fraction(Context(prec=80).ln(Decimal.from_float(draw)))
    assert (-4 / Fraction(temperature) > threshold) == accept_first
    if strict_decimal_defaults:
        monkeypatch.setitem(DefaultContext.traps, Inexact, True)

    result, _, anneal = tpccap_sa_partition(
        6,
        weights,
        3,
        2,
        1,
        paths,
        seed=0,
        steps=5,
        temp0=temperature,
        temp_end=temperature,
        p_swap=1.0,
        w_port=0.0,
        w_cong=0.0,
        anneal_w_cong=None,
    )

    assert result.cut == anneal.best_objective == (40.0 if accept_first else 48.0)
    assert result.loads == [2, 2, 2]


def test_disabled_congestion_term_does_not_poison_annealing_objective() -> None:
    paths = all_pairs_shortest_paths([[1], [0]])
    _, diagnostics, anneal = tpccap_sa_partition(
        2,
        {(0, 1): 1e180},
        2,
        1,
        1,
        paths,
        seed=0,
        steps=1,
        w_cong=0.0,
        anneal_w_cong=None,
    )

    assert diagnostics.congestion_l2 == float("inf")
    assert anneal.best_objective == 1e180


def test_weighted_distance_can_remain_finite_when_diagnostic_overflows() -> None:
    weight = 1e308
    coefficient = 1e-308
    _, diagnostics, anneal = tpccap_sa_partition(
        2,
        {(0, 1): weight},
        2,
        1,
        1,
        _disconnected_two_qpu_paths(),
        seed=0,
        steps=0,
        w_dist=coefficient,
        w_cong=0.0,
        anneal_w_cong=None,
    )

    assert diagnostics.weighted_cut_distance == float("inf")
    assert anneal.best_objective == float(
        Fraction(weight) * Fraction(coefficient) * UNREACHABLE_DISTANCE
    )


@pytest.mark.parametrize("routing", ["single_path", "ecmp"])
def test_tpccap_can_score_a_trial_whose_aggregated_traffic_overflows(
    routing: str,
) -> None:
    weight = 1e308
    weights = {(0, 1): weight, (0, 2): weight}
    paths = all_pairs_shortest_paths([[1], [0]])

    result, diagnostics = tpccap_partition(
        3,
        weights,
        2,
        2,
        1,
        paths,
        seed=0,
        congestion_routing=routing,
        w_dist=1e-308,
        w_cong=5e-324,
    )

    assert result.cut == diagnostics.congestion_max == weight
    assert diagnostics.congestion_l2 == float("inf")
    assert sorted(result.loads) == [1, 2]


def test_annealing_can_weight_traffic_when_trial_link_load_overflows() -> None:
    weight = 1e308
    coefficient = 5e-324
    weights = {(0, 1): weight, (0, 2): weight}
    paths = all_pairs_shortest_paths([[1], [0]])

    result, diagnostics, anneal = tpccap_sa_partition(
        3,
        weights,
        2,
        2,
        1,
        paths,
        seed=0,
        steps=12,
        w_dist=0.0,
        w_cong=coefficient,
        anneal_w_cong=None,
    )

    assert result.cut == diagnostics.congestion_max == weight
    assert anneal.best_objective == float(Fraction(coefficient) * Fraction(weight) ** 2)


@pytest.mark.parametrize(
    ("weight_exponent", "coefficient_exponent"),
    [(0, 0), (540, -1020), (-1020, 1023), (0, 1023)],
)
def test_annealing_compares_rescaled_congestion_without_rounding_ecmp_loads(
    weight_exponent: int, coefficient_exponent: int
) -> None:
    paths = all_pairs_shortest_paths([[2, 3, 4], [2, 3, 4], [0, 1], [0, 1], [0, 1]])
    base = 2.0**weight_exponent
    heavy = base + 4 * ulp(base)
    light = base + 3 * ulp(base)
    coefficient = 2.0**coefficient_exponent
    weights = {(1, 4): heavy, (3, 4): light}
    options = dict(seed=65, w_dist=0.0, w_port=0.0, w_cong=0.0)

    result, diagnostics, anneal = tpccap_sa_partition(
        5,
        weights,
        5,
        1,
        1,
        paths,
        steps=1,
        p_swap=1.0,
        anneal_w_cong=coefficient,
        **options,
    )

    # The seed routes the heavier edge across three paths and the lighter
    # edge directly. Swapping those routes increases true congestion by
    # (heavy**2 - light**2) / 3 despite the rounded loads suggesting a gain.
    a, b = Fraction(heavy), Fraction(light)
    expected_congestion = 2 * a * a / 3 + 2 * a * b / 3 + b * b
    assert result.part == [3, 1, 4, 2, 0]
    assert anneal.improved == 0
    for actual, expected in (
        (diagnostics.congestion_l2, expected_congestion),
        (anneal.best_objective, Fraction(coefficient) * expected_congestion),
    ):
        assert actual == (
            float("inf") if expected > float_info.max else float(expected)
        )


def test_congestion_weights_finite_pair_traffic_on_an_overflowing_shared_link() -> None:
    from quport.partition import _objective_tpccap

    weight = 1e308
    coefficient = 5e-324
    weights = {(0, 1): weight, (0, 2): weight}
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])

    objective, diagnostics = _objective_tpccap(
        weights, [0, 1, 2], 3, 1, paths, 0.0, 0.0, coefficient, "ecmp"
    )

    assert diagnostics.congestion_max == diagnostics.congestion_l2 == float("inf")
    assert objective == float(5 * Fraction(coefficient) * Fraction(weight) ** 2)


def test_topology_search_orders_candidates_when_their_objectives_overflow() -> None:
    weights = {(0, 1): 5.0, (0, 2): 7.0, (0, 3): 2.0, (2, 3): 4.0}
    factor = 2.0**600
    scaled_weights = {edge: value * factor for edge, value in weights.items()}
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])
    params = dict(seed=0, w_dist=0.0, w_port=0.0, w_cong=1.0)

    normal, _ = tpccap_partition(4, weights, 3, 2, 1, paths, **params)
    scaled, scaled_diag = tpccap_partition(4, scaled_weights, 3, 2, 1, paths, **params)
    assert scaled.part == normal.part
    assert scaled_diag.congestion_l2 == float("inf")

    params.update(steps=30, p_swap=0.5, temp0=5e-324, temp_end=5e-324)
    normal, _, normal_anneal = tpccap_sa_partition(
        4, weights, 3, 2, 1, paths, anneal_w_cong=None, **params
    )
    scaled, _, scaled_anneal = tpccap_sa_partition(
        4, scaled_weights, 3, 2, 1, paths, anneal_w_cong=None, **params
    )
    assert scaled.part == normal.part
    assert scaled_anneal.improved == normal_anneal.improved == 1
    assert scaled_anneal.best_objective == float("inf")


@pytest.mark.parametrize(
    ("weight_scale", "distance_weight"), [(1.0, 1e307), (2.0**900, 1.0)]
)
def test_tpccap_retains_small_port_improvements_next_to_large_distance_terms(
    weight_scale: float,
    distance_weight: float,
) -> None:
    counts = {(0, 1): 4, (0, 3): 2, (1, 3): 5, (2, 3): 5}
    weights = {edge: count * weight_scale for edge, count in counts.items()}
    paths = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    params = dict(seed=0, w_dist=distance_weight, w_port=1.0, w_cong=0.0)

    _, seed = tpccap_partition(4, weights, 3, 2, 1, paths, max_passes=0, **params)
    _, refined = tpccap_partition(4, weights, 3, 2, 1, paths, max_passes=1, **params)

    assert (
        seed.weighted_cut_distance
        == refined.weighted_cut_distance
        == 11.0 * weight_scale
    )
    assert seed.port_overflow_l2 == 1.0
    assert refined.port_overflow_l2 == 0.0


def test_tpccap_improves_ports_with_an_unchanged_unreachable_link_penalty() -> None:
    weights = {(0, 4): 3.0, (1, 3): 1.0, (1, 4): 3.0, (2, 3): 2.0}
    paths = all_pairs_shortest_paths([[1], [0], []])
    params = dict(seed=0, w_dist=0.0, w_port=1.0, w_cong=1.0)

    _, seed = tpccap_partition(5, weights, 3, 2, 1, paths, max_passes=0, **params)
    _, refined = tpccap_partition(5, weights, 3, 2, 1, paths, max_passes=1, **params)

    assert seed.congestion_l2 == refined.congestion_l2 == 1e18
    assert seed.port_overflow_l2 == 1.0
    assert refined.port_overflow_l2 == 0.0


def test_tpccap_preserves_a_cut_that_can_be_reported() -> None:
    weights = {
        (0, 1): 1e308,
        (0, 2): 1e307,
        (1, 2): 8e307,
        (1, 3): 6e307,
        (2, 3): 8e307,
    }
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])

    result, _ = tpccap_partition(
        4, weights, 3, 2, 1, paths, seed=0, w_dist=1e-308, w_port=0.0, w_cong=0.0
    )

    assert result.cut == 1.5e308


@pytest.mark.parametrize("variant", ["balanced", "tpccap", "tpccap_sa"])
def test_partition_can_recover_a_reportable_cut_by_swapping(
    variant: str,
) -> None:
    maximum = float_info.max
    weights = {
        (0, 3): maximum / 4,
        (1, 2): maximum / 2,
        (1, 3): maximum / 2,
        (2, 3): maximum / 2,
    }
    paths = all_pairs_shortest_paths([[1], [0]])

    # The balanced seed fills both QPUs with the expensive edge (1, 2) cut.
    # Moving either endpoint directly would exceed the destination's capacity.
    with pytest.raises(ValueError, match="cut weight must be finite"):
        tpccap_partition(4, weights, 2, 2, 1, paths, seed=0, max_passes=0)
    if variant == "balanced":
        result = balanced_greedy_partition(4, weights, 2, 2, seed=0)
    elif variant == "tpccap":
        result, diagnostics = tpccap_partition(
            4, weights, 2, 2, 1, paths, seed=0, max_passes=1
        )
        assert diagnostics.weighted_cut_distance == maximum
    else:
        result, diagnostics, _ = tpccap_sa_partition(
            4, weights, 2, 2, 1, paths, seed=0, steps=0
        )
        assert diagnostics.weighted_cut_distance == maximum

    assert result.loads == [2, 2]
    assert result.part[1] == result.part[2]
    assert result.part[0] == result.part[3]
    assert result.cut == maximum


@pytest.mark.parametrize(
    ("variant", "distance_weight"),
    [
        ("balanced", 0.0),
        ("tpccap", 0.0),
        ("tpccap", 1.0),
        ("tpccap_sa", 0.0),
        ("tpccap_sa", 1.0),
    ],
)
def test_partition_can_recover_through_two_swaps(
    variant: str, distance_weight: float
) -> None:
    weights = {
        (0, 4): 2e307,
        (0, 5): 2e307,
        (0, 7): 3e307,
        (1, 2): 3e307,
        (1, 3): 2e307,
        (1, 4): 2e307,
        (1, 5): 1e307,
        (1, 7): 5e307,
        (2, 4): 3e307,
        (2, 7): 2e307,
        (3, 4): 3e307,
        (3, 5): 3e307,
        (3, 6): 1e307,
        (3, 7): 3e307,
        (4, 5): 3e307,
        (5, 6): 1e307,
        (5, 7): 2e307,
    }
    paths = all_pairs_shortest_paths([[1], [0]])
    controls = dict(seed=0, w_dist=distance_weight, w_port=0.0, w_cong=0.0)

    # Both QPUs start full. The cheapest first swap cuts 1.9e308, which
    # still cannot be reported. One more swap brings the cut to 1.7e308.
    if variant == "balanced":
        result = balanced_greedy_partition(8, weights, 2, 4, seed=0)
    elif variant == "tpccap":
        with pytest.raises(ValueError, match="cut weight must be finite"):
            tpccap_partition(8, weights, 2, 4, 0, paths, max_passes=1, **controls)
        result, diagnostics = tpccap_partition(
            8, weights, 2, 4, 0, paths, max_passes=2, **controls
        )
        assert result.cut == diagnostics.weighted_cut_distance
    else:
        result, diagnostics, _ = tpccap_sa_partition(
            8, weights, 2, 4, 0, paths, steps=0, anneal_w_cong=None, **controls
        )
        assert result.cut == diagnostics.weighted_cut_distance

    assert result.loads == [4, 4]
    assert result.cut == 1.7e308


@pytest.mark.parametrize("variant", ["balanced", "tpccap", "tpccap_sa"])
def test_partition_can_recover_a_finite_cut_through_swaps_and_moves(
    variant: str,
) -> None:
    from itertools import product

    counts = {
        (0, 2): 13,
        (0, 3): 2,
        (0, 4): 1,
        (1, 2): 9,
        (1, 3): 3,
        (1, 5): 9,
        (2, 4): 10,
        (3, 5): 6,
        (4, 5): 3,
    }
    scale = 2.0**1020
    weights = {edge: count * scale for edge, count in counts.items()}
    paths = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    optimum = min(
        sum(count for (a, b), count in counts.items() if part[a] != part[b])
        for part in product(range(3), repeat=6)
        if all(part.count(qpu) <= 4 for qpu in range(3))
    )

    # The seed's cut is 25 units. A swap brings it to 23, then a move to 17.
    # Both remain above range. Another move can reach a reportable cut of 14.
    if variant == "balanced":
        result = balanced_greedy_partition(6, weights, 3, 4, seed=0)
    elif variant == "tpccap":
        result, diagnostics = tpccap_partition(6, weights, 3, 4, 1, paths, seed=0)
        assert result.cut == diagnostics.weighted_cut_distance
    else:
        result, diagnostics, _ = tpccap_sa_partition(
            6, weights, 3, 4, 1, paths, seed=0, steps=0
        )
        assert result.cut == diagnostics.weighted_cut_distance

    assert optimum == 14
    assert result.loads == [result.part.count(qpu) for qpu in range(3)]
    assert max(result.loads) <= 4
    assert result.cut == optimum * scale


def test_tpccap_keeps_objective_moves_that_open_a_finite_cut() -> None:
    from itertools import product

    counts = {
        (0, 1): 9,
        (0, 2): 15,
        (0, 5): 19,
        (0, 6): 18,
        (1, 3): 2,
        (1, 4): 8,
        (1, 6): 17,
        (2, 3): 16,
        (2, 6): 2,
        (3, 4): 19,
        (3, 5): 2,
        (3, 6): 10,
        (4, 6): 20,
    }
    scale = 35 * 2.0**1013
    weights = {edge: count * scale for edge, count in counts.items()}
    paths = all_pairs_shortest_paths([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    optimum = min(
        sum(count for (a, b), count in counts.items() if part[a] != part[b])
        for part in product(range(4), repeat=7)
        if all(part.count(qpu) <= 4 for qpu in range(4))
    )

    # The topology objective can reach the finite cut via moves that spread
    # demand across links while the overall cut still exceeds float range.
    result, diagnostics = tpccap_partition(7, weights, 4, 4, 1, paths, seed=4)

    assert optimum == 47
    assert result.part == [1, 3, 1, 3, 3, 1, 3]
    assert result.loads == [0, 3, 0, 4]
    assert result.cut == diagnostics.weighted_cut_distance == optimum * scale


def test_balanced_partition_recovers_an_overflowing_cut_when_one_qpu_fits() -> None:
    maximum = float_info.max
    weights = {
        (0, 1): maximum,
        (0, 2): maximum,
        (3, 4): maximum,
        (3, 5): maximum,
        (1, 4): 0.75 * maximum,
        (2, 5): 0.75 * maximum,
    }

    result = balanced_greedy_partition(6, weights, 2, 6, seed=0)

    assert len(set(result.part)) == 1
    assert sorted(result.loads) == [0, 6]
    assert result.cut == 0.0


def test_balanced_swap_reports_the_cut_from_the_original_mirrored_weights() -> None:
    from math import nextafter

    from quport.interaction import cut_weight

    maximum = float_info.max
    lower = nextafter(maximum, 0.0)
    quarter_step = ulp(maximum) / 4
    weights = {
        (0, 3): maximum / 4,
        (1, 2): maximum / 2,
        (1, 3): lower / 2,
        (2, 3): lower / 2,
        (3, 1): quarter_step,
        (3, 2): quarter_step,
        (0, 1): ulp(0.0),
    }

    result = balanced_greedy_partition(4, weights, 2, 2, seed=0)

    # Each mirrored edge rounds down if it is added separately to its larger
    # neighbor. Together the two terms and the final subnormal round up.
    exact = Fraction(lower) + 2 * Fraction(quarter_step) + Fraction(ulp(0.0))
    assert result.loads == [2, 2]
    assert result.part[0] == result.part[3]
    assert result.part[1] == result.part[2]
    assert result.cut == cut_weight(weights, result.part) == float(exact) == maximum


def test_annealing_preserves_a_cut_that_can_be_reported() -> None:
    weights = {
        (0, 1): 6e307,
        (0, 2): 2e307,
        (0, 4): 4e307,
        (1, 3): 8e307,
        (2, 3): 8e307,
    }
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])

    result, _, anneal = tpccap_sa_partition(
        5,
        weights,
        3,
        2,
        1,
        paths,
        seed=0,
        steps=30,
        w_dist=1e-308,
        w_port=0.0,
        w_cong=0.0,
        anneal_w_cong=None,
    )

    assert result.cut == 1.4e308
    assert anneal.best_objective == pytest.approx(1.8)


def test_tpccap_keeps_improvements_when_the_objective_is_scaled_down() -> None:
    weights = {
        (0, 1): 4.0,
        (0, 2): 3.0,
        (1, 3): 4.0,
        (1, 5): 7.0,
        (2, 5): 8.0,
        (3, 4): 4.0,
        (3, 5): 6.0,
    }
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])
    common = dict(seed=0, w_port=0.0, w_cong=0.0)
    original, original_diag = tpccap_partition(6, weights, 3, 3, 1, paths, **common)
    scaled, scaled_diag = tpccap_partition(
        6, weights, 3, 3, 1, paths, w_dist=2.0**-70, **common
    )

    assert scaled.part == original.part
    assert scaled_diag.weighted_cut_distance == original_diag.weighted_cut_distance


def test_annealing_records_small_objective_improvements() -> None:
    weights = {
        (0, 3): 4.0,
        (0, 5): 6.0,
        (1, 2): 6.0,
        (1, 3): 8.0,
        (1, 5): 2.0,
        (2, 3): 10.0,
        (3, 4): 2.0,
        (4, 5): 4.0,
    }
    paths = all_pairs_shortest_paths([[1], [0, 2], [1]])
    scale = 2.0**-70
    common = dict(
        seed=0,
        w_port=0.0,
        w_cong=0.0,
        anneal_w_cong=None,
        steps=20,
        p_swap=1.0,
    )
    original, _, original_anneal = tpccap_sa_partition(
        6, weights, 3, 2, 1, paths, **common
    )
    scaled, _, scaled_anneal = tpccap_sa_partition(
        6,
        weights,
        3,
        2,
        1,
        paths,
        w_dist=scale,
        temp0=scale,
        temp_end=0.02 * scale,
        **common,
    )

    assert original_anneal.improved > 0
    assert scaled.part == original.part
    assert scaled_anneal.best_objective == original_anneal.best_objective * scale


@pytest.mark.parametrize(
    ("weight", "coefficient", "disconnected", "unweighted"),
    [
        (1e200, 1e-200, False, float("inf")),
        (1e-200, 1e300, False, 0.0),
        (1e300, 5e-324, True, float("inf")),
    ],
)
def test_congestion_term_applies_weight_before_rounding_extreme_loads(
    weight: float, coefficient: float, disconnected: bool, unweighted: float
) -> None:
    paths = (
        _disconnected_two_qpu_paths()
        if disconnected
        else all_pairs_shortest_paths([[1], [0]])
    )
    _, diagnostics, anneal = tpccap_sa_partition(
        2,
        {(0, 1): weight},
        2,
        1,
        1,
        paths,
        seed=0,
        steps=0,
        w_dist=0.0,
        w_cong=coefficient,
        anneal_w_cong=None,
    )

    distance_penalty = UNREACHABLE_DISTANCE if disconnected else 1
    expected = Fraction(coefficient) * (Fraction(weight) * distance_penalty) ** 2
    assert diagnostics.congestion_l2 == unweighted
    assert anneal.best_objective == float(expected)


@pytest.mark.parametrize("routing", ["single_path", "ecmp"])
def test_large_congestion_loads_retain_small_demands(routing: str) -> None:
    from collections import defaultdict

    from quport.network import path_edges

    sp = all_pairs_shortest_paths([[1], [0, 2], [1]])
    big = 2**53
    weights = {(0, 1): float(big), (0, 2): float(big), (0, 3): 1.0}
    options = dict(
        seed=0,
        w_dist=0.0,
        w_port=0.0,
        w_cong=1.0,
        congestion_routing=routing,
    )

    def squared_load(part: list[int]) -> Fraction:
        loads = defaultdict(Fraction)
        for (a, b), weight in weights.items():
            for link in path_edges(sp, part[a], part[b]):
                loads[link] += Fraction(weight)
        return sum((load**2 for load in loads.values()), Fraction())

    seed, seed_diagnostics = tpccap_partition(
        4, weights, 3, 2, 1, sp, max_passes=0, **options
    )
    result, diagnostics = tpccap_partition(4, weights, 3, 2, 1, sp, **options)

    assert squared_load(seed.part) == (big + 1) ** 2 + 1
    assert seed_diagnostics.congestion_l2 == float(squared_load(seed.part))
    assert squared_load(result.part) < squared_load(seed.part)
    assert diagnostics.congestion_l2 == float(squared_load(result.part))


def test_dsu_union_merges_by_size_and_reports_new_joins() -> None:
    """`DSU.union` is the public entry point; only `union_roots` had coverage.

    Union-by-size only affects tree depth, so a broken merge shows up as wrong
    membership rather than a crash.
    """
    from quport.partition import DSU

    dsu = DSU(8)

    assert dsu.union(0, 1) is True
    assert dsu.union(0, 1) is False
    assert dsu.union(1, 0) is False

    dsu.union(2, 3)
    dsu.union(0, 2)
    assert len({dsu.find(i) for i in range(4)}) == 1

    # a singleton joining a larger tree keeps the larger tree's root
    larger_root = dsu.find(0)
    assert dsu.union(7, 0) is True
    assert dsu.find(7) == larger_root
    assert dsu.find(6) != larger_root

    components = dsu.components()
    assert sorted(sorted(members) for members in components.values()) == [
        [0, 1, 2, 3, 7],
        [4],
        [5],
        [6],
    ]


def test_clustering_skips_edges_inside_an_existing_cluster() -> None:
    """A triangle unions two nodes transitively before its third edge is seen.

    That edge must be skipped, not merged again -- re-merging would double-count
    the cluster's size and push it past capacity.
    """
    weights = {(0, 1): 3.0, (1, 2): 3.0, (0, 2): 3.0}

    part = heavy_edge_clustering_partition(3, weights, n_qpus=2, capacity=3)

    assert len(part) == 3
    assert len(set(part)) == 1
    assert all(0 <= qpu < 2 for qpu in part)


def _tpccap_objective(part, weights, n_qpus, comm_ports, sp, w_cong):
    from quport.partition import _objective_tpccap

    objective, _diagnostics = _objective_tpccap(
        weights=weights,
        part=list(part),
        n_qpus=n_qpus,
        comm_ports_per_qpu=comm_ports,
        sp=sp,
        w_dist=1.0,
        w_port=5.0,
        w_cong=w_cong,
        congestion_routing="ecmp",
    )
    return objective


def test_annealing_optimizes_a_heavier_congestion_weight_than_its_seed() -> None:
    """TPCCAP-SA seeds at `w_cong=0.05` and then anneals at `w_cong=0.2`.

    Both are bare literals inside `tpccap_sa_partition`, four times apart, and the
    function exposes no `w_cong` knob. The consequence is not a bug in the
    annealing -- it returns the best state under its own objective and never loses
    ground there -- but it does mean the refinement can hand back a partition that
    scores worse than its own seed under TPCCAP's weighting.

    This pins both halves. If either literal moves, one of these fails, so the
    asymmetry can only change deliberately.
    """
    # a 3-QPU ring: adjacency [[1, 2], [0, 2], [0, 1]] with 4 compute + 2 comm each
    sp = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    capacity = 6
    ports = 2

    weights = {
        (0, 3): 3.0,
        (0, 5): 3.0,
        (0, 7): 2.0,
        (0, 8): 3.0,
        (0, 9): 1.0,
        (1, 3): 5.0,
        (1, 7): 1.0,
        (2, 3): 1.0,
        (2, 4): 3.0,
        (2, 8): 5.0,
        (2, 9): 5.0,
        (3, 5): 4.0,
        (4, 6): 3.0,
        (4, 8): 5.0,
        (4, 9): 2.0,
        (5, 7): 1.0,
        (6, 8): 3.0,
        (6, 9): 1.0,
        (7, 8): 5.0,
        (7, 9): 5.0,
        (8, 9): 3.0,
    }

    seed_part = tpccap_partition(
        n=10,
        weights=weights,
        n_qpus=3,
        capacity=capacity,
        comm_ports_per_qpu=ports,
        sp=sp,
        seed=0,
    )[0].part
    annealed = tpccap_sa_partition(
        10, weights, 3, capacity, ports, sp, seed=0, steps=600
    )[0].part

    def score(part, w_cong):
        return _tpccap_objective(part, weights, 3, ports, sp, w_cong)

    # under the weighting the annealing actually optimizes, it improves
    assert score(annealed, 0.2) < score(seed_part, 0.2)
    # under the weighting its seed optimized, this instance comes out worse
    assert score(annealed, 0.05) > score(seed_part, 0.05)


def test_annealing_congestion_weight_is_a_parameter_with_a_default_preserving_value() -> (
    None
):
    """The two-objective asymmetry is a knob now, not a pair of hidden literals.

    Defaults must reproduce the historical behaviour exactly, so no published number
    moves; `anneal_w_cong=None` must give the objective the docstring originally
    claimed, where the annealing optimizes exactly what its seed was built for.
    """
    sp = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    weights = {
        (0, 3): 3.0,
        (0, 5): 3.0,
        (0, 7): 2.0,
        (0, 8): 3.0,
        (0, 9): 1.0,
        (1, 3): 5.0,
        (1, 7): 1.0,
        (2, 3): 1.0,
        (2, 4): 3.0,
        (2, 8): 5.0,
        (2, 9): 5.0,
        (3, 5): 4.0,
        (4, 6): 3.0,
        (4, 8): 5.0,
        (4, 9): 2.0,
        (5, 7): 1.0,
        (6, 8): 3.0,
        (6, 9): 1.0,
        (7, 8): 5.0,
        (7, 9): 5.0,
        (8, 9): 3.0,
    }

    def run(**kwargs: object) -> list[int]:
        result, _diagnostics, _anneal = tpccap_sa_partition(
            10, weights, 3, 6, 2, sp, seed=0, steps=600, **kwargs  # type: ignore[arg-type]
        )
        return result.part

    default = run()
    explicit = run(w_cong=0.05, anneal_w_cong=0.2)
    assert default == explicit, "defaults must reproduce the historical weighting"

    # None means "anneal on the seed's own objective"
    matched = run(anneal_w_cong=None)
    same_by_value = run(anneal_w_cong=0.05)
    assert matched == same_by_value

    seed_part = tpccap_partition(
        n=10,
        weights=weights,
        n_qpus=3,
        capacity=6,
        comm_ports_per_qpu=2,
        sp=sp,
        seed=0,
    )[0].part

    def score(part: list[int], w_cong: float) -> float:
        return _tpccap_objective(part, weights, 3, 2, sp, w_cong)

    # annealing on the seed's objective cannot come out behind the seed
    assert score(matched, 0.05) <= score(seed_part, 0.05)
    # while the shipped default can, and does here
    assert score(default, 0.05) > score(seed_part, 0.05)


@pytest.mark.parametrize("field", ["w_dist", "w_port", "w_cong", "anneal_w_cong"])
@pytest.mark.parametrize("value", [-1.0, Decimal("-1e-1000")])
def test_tpccap_sa_rejects_negative_objective_weights(
    field: str, value: float | Decimal
) -> None:
    """New parameters are validated like every other public input."""
    sp = all_pairs_shortest_paths([[1], [0]])

    with pytest.raises(ValueError, match=f"{field} must be non-negative"):
        tpccap_sa_partition(
            2, {(0, 1): 1.0}, 2, 2, 1, sp, seed=0, steps=1, **{field: value}
        )


# ---------------------------------------------------------------------------
# Congestion demand model
# ---------------------------------------------------------------------------


def _star_packets(n: int) -> Any:
    """A control fanning out to every other qubit: many gates, few e-bits."""
    from qiskit import QuantumCircuit

    from quport.hypergraph import build_distributable_packets

    qc = QuantumCircuit(n)
    for target in range(1, n):
        for _ in range(4):
            qc.cz(0, target)
    return build_distributable_packets(qc)


def test_ebit_congestion_routes_less_traffic_than_gate_congestion() -> None:
    """Aggregation removes transactions, so gate demand overstates congestion.

    Four repeated ``cz`` gates from one root into one QPU are four cut gates but
    one EPR pair, so the two demand models disagree by a factor of four on the
    same partition -- which is exactly the discrepancy that let a congestion
    term tuned for gate traffic dominate an e-bit objective.
    """
    from quport.hypergraph import ebit_traffic_matrix
    from quport.network import compute_traffic_matrix

    packets = _star_packets(5)
    weights = {(0, target): 4.0 for target in range(1, 5)}
    part = [0, 1, 1, 1, 1]

    gate_traffic = compute_traffic_matrix(weights, part, 2)
    epr_traffic = ebit_traffic_matrix(packets, part, 2)

    assert gate_traffic[0][1] == 16.0
    assert epr_traffic[0][1] == 1.0


def test_congestion_source_ebits_requires_packets() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])

    with pytest.raises(ValueError, match="congestion_source 'ebits' requires packets"):
        tpccap_partition(
            2, {(0, 1): 1.0}, 2, 2, 1, sp, seed=0, congestion_source="ebits"
        )
    with pytest.raises(ValueError, match="congestion_source 'ebits' requires packets"):
        tpccap_sa_partition(
            2,
            {(0, 1): 1.0},
            2,
            2,
            1,
            sp,
            seed=0,
            steps=1,
            congestion_source="ebits",
        )


def test_congestion_source_is_validated() -> None:
    sp = all_pairs_shortest_paths([[1], [0]])

    with pytest.raises(ValueError, match="congestion_source must be"):
        tpccap_partition(
            2, {(0, 1): 1.0}, 2, 2, 1, sp, seed=0, congestion_source="links"
        )


def test_congestion_source_defaults_to_the_historical_behaviour() -> None:
    """Existing callers must not move, whether or not packets are supplied."""
    sp = all_pairs_shortest_paths([[1, 2], [0, 2], [0, 1]])
    weights = {(0, 1): 3.0, (1, 2): 2.0, (0, 2): 1.0, (2, 3): 4.0}
    packets = _star_packets(4)

    baseline = tpccap_partition(4, weights, 3, 2, 2, sp, seed=0)[0].part
    explicit = tpccap_partition(
        4, weights, 3, 2, 2, sp, seed=0, congestion_source="gates"
    )[0].part
    with_packets = tpccap_partition(4, weights, 3, 2, 2, sp, seed=0, packets=packets)[
        0
    ].part

    assert baseline == explicit == with_packets


def test_ebit_congestion_diagnostics_come_from_epr_demand() -> None:
    """The reported congestion must describe the traffic that was routed."""
    from quport.hypergraph import ebit_traffic_matrix
    from quport.network import congestion_metrics, route_link_loads

    sp = all_pairs_shortest_paths([[1], [0]])
    packets = _star_packets(4)
    weights = {(0, target): 4.0 for target in range(1, 4)}

    _res, diag = tpccap_partition(
        4,
        weights,
        2,
        2,
        2,
        sp,
        seed=0,
        w_dist=0.0,
        w_port=0.0,
        w_cong=1.0,
        packets=packets,
        w_ebit=1.0,
        congestion_source="ebits",
    )

    expected = congestion_metrics(
        route_link_loads(ebit_traffic_matrix(packets, _res.part, 2), sp, mode="ecmp")
    )
    assert diag.congestion_l2 == pytest.approx(expected.l2_load)


@pytest.mark.parametrize(
    ("coefficient", "precision"),
    [(1.0, "auto"), (ulp(0.0), "exact"), (2.0**1023, "auto")],
)
def test_exact_ebit_congestion_keeps_ecmp_placements_tied(
    coefficient: float, precision: str
) -> None:
    from qiskit import QuantumCircuit

    from quport.hypergraph import build_distributable_packets
    from quport.partition import _objective_tpccap

    paths = all_pairs_shortest_paths([[2, 3, 4], [2, 3, 4], [0, 1], [0, 1], [0, 1]])
    circuit = QuantumCircuit(5)
    circuit.cx(0, 1)
    circuit.cx(0, 2)
    circuit.cx(1, 3)
    packets = build_distributable_packets(circuit)
    # Both placements have exact congestion 4. The second routes one pair
    # over three shortest paths, so squaring rounded link loads breaks the tie.
    for part in ([0, 2, 3, 4, 1], [0, 1, 4, 3, 2]):
        score, diagnostics = _objective_tpccap(
            {},
            part,
            n_qpus=5,
            comm_ports_per_qpu=1,
            sp=paths,
            w_dist=0.0,
            w_port=0.0,
            w_cong=coefficient,
            congestion_routing="ecmp",
            congestion_source="ebits",
            packets=packets,
            precision=precision,
        )
        assert score == 4 * Fraction(coefficient)
        assert diagnostics.congestion_l2 == 4.0


def test_annealing_compares_dyadic_congestion_before_rounding() -> None:
    paths = all_pairs_shortest_paths([[1, 3], [0, 2], [1, 3], [0, 2]])
    unit = ulp(1.0)
    a, b, c = 1 + 5 * unit, 1 + 7 * unit, 1 + unit
    weights = {(1, 2): a, (1, 3): b, (2, 3): c}
    parameters = dict(seed=346, w_dist=0.0, w_port=0.0, w_cong=0.0, p_swap=1.0)
    before, _, _ = tpccap_sa_partition(
        4, weights, 4, 1, 0, paths, steps=0, anneal_w_cong=1.0, **parameters
    )
    result, diagnostics, annealing = tpccap_sa_partition(
        4, weights, 4, 1, 0, paths, steps=1, anneal_w_cong=1.0, **parameters
    )

    # The first proposal swaps QPUs 0 and 3, so b uses the two routes instead
    # of a. Squaring the exact link loads gives a higher score after the swap.
    assert before.part == [3, 0, 2, 1]
    a_exact, b_exact, c_exact = map(Fraction, (a, b, c))
    before_share, swapped_share = a_exact / 2, b_exact / 2
    before_score = (
        (b_exact + before_share) ** 2
        + (c_exact + before_share) ** 2
        + 2 * before_share**2
    )
    swapped_score = (
        (a_exact + swapped_share) ** 2
        + (c_exact + swapped_share) ** 2
        + 2 * swapped_share**2
    )
    assert swapped_score > before_score
    assert result.part == before.part
    assert diagnostics.congestion_l2 == float(before_score)
    assert annealing.improved == 0

    _, disabled_penalty, _ = tpccap_sa_partition(
        4, weights, 4, 1, 0, paths, steps=0, anneal_w_cong=0.0, **parameters
    )
    assert disabled_penalty.congestion_l2 == diagnostics.congestion_l2


def test_tpccap_accepts_numpy_shortest_path_tables_before_weighting_ebits() -> None:
    import numpy as np
    from qiskit import QuantumCircuit

    from quport.hypergraph import build_distributable_packets, ebit_objective

    circuit = QuantumCircuit(2)
    for _ in range(70):
        circuit.swap(0, 1)
    packets = build_distributable_packets(circuit)
    sp = QpuShortestPaths(
        dist=[[np.int8(0), np.int8(1)], [np.int8(1), np.int8(0)]],
        next_hop=[[np.int8(0), np.int8(1)], [np.int8(0), np.int8(1)]],
    )
    options = dict(
        n=2,
        weights={(0, 1): 70.0},
        n_qpus=2,
        capacity=1,
        comm_ports_per_qpu=1,
        sp=sp,
        seed=0,
        w_dist=0.0,
        w_port=0.0,
        w_cong=0.0,
        w_ebit=1.0,
        packets=packets,
    )

    result, diagnostics = tpccap_partition(**options)
    annealed_result, annealed_diagnostics, anneal = tpccap_sa_partition(
        **options, steps=0, anneal_w_cong=None
    )

    assert ebit_objective(packets, result.part, 2, sp.dist) == (140, 140.0)
    assert annealed_result == result
    assert annealed_diagnostics == diagnostics
    assert diagnostics.weighted_ebit_distance == 140.0
    assert anneal.best_objective == 140.0


def test_tpccap_keeps_small_improvements_in_an_accumulated_distance_score() -> None:
    from itertools import combinations

    weights = {edge: 1e16 for edge in combinations(range(8), 2)}
    weights.update(
        {
            (4, 0): 15.0,
            (6, 1): 9.0,
            (3, 2): 11.0,
            (5, 3): 15.0,
            (5, 4): 15.0,
            (6, 5): 9.0,
            (7, 5): 15.0,
        }
    )
    sp = all_pairs_shortest_paths([[1], [0, 2], [1]])
    result, _ = tpccap_partition(
        8, weights, 3, 3, 0, sp, seed=0, w_dist=1.0, w_port=0.0, w_cong=0.0
    )

    # At the local move the full weighted distance has 32 units between
    # representable floats. Both placements round to the same reported value.
    expected = 270_000_000_000_000_048
    assert float(expected) == float(expected + 22)
    weighted_distance = sum(
        Fraction(weight) * sp.dist[result.part[u]][result.part[v]]
        for (u, v), weight in weights.items()
    )
    assert weighted_distance == expected


@pytest.mark.parametrize("control", ["max_passes", "max_candidate_qpus"])
def test_tpccap_refuses_none_search_controls_before_searching(control: str) -> None:
    """None means "not supplied" to the shared validator, so it slipped past it."""
    from quport.network import all_pairs_shortest_paths
    from quport.partition import tpccap_partition

    sp = all_pairs_shortest_paths([[1], [0]])
    with pytest.raises(ValueError, match=f"{control} must be an integer"):
        tpccap_partition(2, {(0, 1): 1}, 2, 1, 1, sp, **{control: None})


@pytest.mark.parametrize("strategy", ["balanced", "tpccap", "tpccap_sa", "ebit"])
def test_partitioners_take_a_numpy_seed_and_refuse_a_boolean(strategy: str) -> None:
    """random.Random refused a NumPy integer with TypeError and took True as 1."""
    import numpy as np
    from qiskit import QuantumCircuit

    from quport.hypergraph import build_distributable_packets
    from quport.network import all_pairs_shortest_paths
    from quport.partition import (
        balanced_greedy_partition,
        ebit_partition,
        tpccap_partition,
        tpccap_sa_partition,
    )

    weights = {(0, 1): 1.0, (1, 2): 2.0, (2, 3): 1.0}
    paths = all_pairs_shortest_paths([[1], [0]])
    circuit = QuantumCircuit(4)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.cx(2, 3)
    packets = build_distributable_packets(circuit)
    run = {
        "balanced": lambda s: balanced_greedy_partition(4, weights, 2, 2, seed=s).part,
        "tpccap": lambda s: tpccap_partition(4, weights, 2, 2, 1, paths, seed=s)[
            0
        ].part,
        "tpccap_sa": lambda s: tpccap_sa_partition(
            4, weights, 2, 2, 1, paths, seed=s, steps=10
        )[0].part,
        "ebit": lambda s: ebit_partition(4, weights, 2, 2, 1, paths, packets, seed=s)[
            0
        ].part,
    }[strategy]

    assert run(np.int64(3)) == run(3)
    for bad in (True, 1.5, "3"):
        with pytest.raises(ValueError, match="seed must be an integer"):
            run(bad)


@pytest.mark.parametrize("strategy", ["balanced", "tpccap", "tpccap_sa", "ebit"])
def test_partitioners_refuse_a_bad_seed_with_no_qubits_too(strategy: str) -> None:
    """balanced and tpccap returned early on an empty instance, before the seed
    was ever looked at, so they accepted what the other two refused."""
    from qiskit import QuantumCircuit

    from quport.hypergraph import build_distributable_packets
    from quport.network import all_pairs_shortest_paths
    from quport.partition import (
        balanced_greedy_partition,
        ebit_partition,
        tpccap_partition,
        tpccap_sa_partition,
    )

    paths = all_pairs_shortest_paths([[1], [0]])
    packets = build_distributable_packets(QuantumCircuit(0))
    run = {
        "balanced": lambda s: balanced_greedy_partition(0, {}, 2, 2, seed=s),
        "tpccap": lambda s: tpccap_partition(0, {}, 2, 2, 1, paths, seed=s),
        "tpccap_sa": lambda s: tpccap_sa_partition(0, {}, 2, 2, 1, paths, seed=s),
        "ebit": lambda s: ebit_partition(0, {}, 2, 2, 1, paths, packets, seed=s),
    }[strategy]

    run(0)
    for bad in (True, 1.5, "seven"):
        with pytest.raises(ValueError, match="seed must be an integer"):
            run(bad)
