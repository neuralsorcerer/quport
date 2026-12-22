# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for exact capacity-constrained partitioning.

The load-bearing tests here are the two that enumerate every feasible
assignment and compare. Branch and bound is only worth having if it provably
returns what exhaustive search returns, and the pruning, the canonical form and
the incremental cost updates are each an opportunity to lose an optimum
silently.
"""

from __future__ import annotations

import itertools
import math
import random
import sys
from collections.abc import Callable
from dataclasses import asdict
from fractions import Fraction
from typing import Any, Literal, SupportsIndex, cast

import numpy as np
import pytest
from qiskit import QuantumCircuit

from quport.exact import (
    ExactPartition,
    PartitionGap,
    optimal_partition,
    partition_gap,
)
from quport.hypergraph import (
    build_distributable_packets,
    ebit_cost,
    ebit_traffic_matrix,
)
from quport.interaction import cut_weight


def brute_force(n, n_qpus, capacity, score):
    """Minimum over every capacity-feasible assignment, by enumeration."""
    best = float("inf")
    for candidate in itertools.product(range(n_qpus), repeat=n):
        loads = [0] * n_qpus
        if any(
            (loads.__setitem__(q, loads[q] + 1) or loads[q]) > capacity
            for q in candidate
        ):
            continue
        best = min(best, score(list(candidate)))
    return best


def random_weights(rng, n, density):
    return {
        (i, j): rng.randint(1, 4)
        for i in range(n)
        for j in range(i + 1, n)
        if rng.random() < density
    }


def random_circuit(rng, n, depth):
    qc = QuantumCircuit(n)
    for _ in range(depth):
        for q in range(n):
            if rng.random() < 0.4:
                getattr(qc, rng.choice(["h", "x", "z", "s", "t", "sx"]))(q)
        for _ in range(max(1, n // 2)):
            a, b = rng.sample(range(n), 2)
            name = rng.choice(["cx", "cz", "cp", "swap", "rzz"])
            if name in ("cp", "rzz"):
                getattr(qc, name)(rng.uniform(0.0, 3.0), a, b)
            else:
                getattr(qc, name)(a, b)
    if n >= 3:
        qc.ccx(*rng.sample(range(n), 3))
    return qc


# --------------------------------------------------------------------------
# Agreement with exhaustive enumeration
# --------------------------------------------------------------------------


def test_cut_objective_matches_exhaustive_search():
    rng = random.Random(4242)
    checked = 0

    for _ in range(120):
        n = rng.randint(1, 7)
        n_qpus = rng.randint(1, 4)
        capacity = rng.randint(1, n)
        if n > n_qpus * capacity:
            continue

        weights = random_weights(rng, n, rng.choice([0.3, 0.7, 1.0]))
        result = optimal_partition(
            n, n_qpus, capacity, objective="cut", weights=weights
        )

        assert result.proved_optimal
        assert result.objective == brute_force(
            n, n_qpus, capacity, lambda p: cut_weight(weights, p)
        )
        # The reported cost must be the cost of the reported partition.
        assert cut_weight(weights, list(result.part)) == result.objective
        loads = [0] * n_qpus
        for qpu in result.part:
            loads[qpu] += 1
        assert max(loads) <= capacity
        checked += 1

    assert checked >= 60


def test_ebit_objective_matches_exhaustive_search():
    rng = random.Random(99)
    checked = 0

    for _ in range(60):
        n = rng.randint(2, 6)
        n_qpus = rng.randint(1, 3)
        capacity = rng.randint(1, n)
        if n > n_qpus * capacity:
            continue

        packets = build_distributable_packets(random_circuit(rng, n, rng.randint(1, 3)))
        result = optimal_partition(
            n, n_qpus, capacity, objective="ebits", packets=packets
        )

        assert result.proved_optimal
        assert result.objective == brute_force(
            n, n_qpus, capacity, lambda p: float(ebit_cost(packets, p, n_qpus))
        )
        assert float(ebit_cost(packets, list(result.part), n_qpus)) == result.objective
        checked += 1

    assert checked >= 30


def test_a_wide_gate_is_cheapest_with_its_host_kept_company() -> None:
    """Two operands off the host cost two round trips, so the search avoids it.

    A Toffoli on three qubits over two QPUs of capacity two must leave one
    operand behind. Stranding a guest costs one round trip; stranding the host,
    which sends both guests travelling, costs two.
    """
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    packets = build_distributable_packets(qc)

    best = optimal_partition(3, 2, 2, objective="ebits", packets=packets)

    assert best.proved_optimal
    assert best.objective == 2.0
    assert best.part[0] in (best.part[1], best.part[2])

    stranded_host = partition_gap([0, 1, 1], 2, 2, objective="ebits", packets=packets)
    assert stranded_host.heuristic == 4.0
    assert stranded_host.absolute == 2.0


def test_incremental_cost_is_rolled_back_exactly():
    """A stale incremental cost would show up as a wrong second answer."""
    rng = random.Random(7)
    qc = random_circuit(rng, 6, 3)
    packets = build_distributable_packets(qc)
    weights = random_weights(rng, 6, 0.8)

    for _ in range(3):
        assert (
            optimal_partition(6, 3, 2, objective="ebits", packets=packets).objective
            == optimal_partition(6, 3, 2, objective="ebits", packets=packets).objective
        )
        assert (
            optimal_partition(6, 3, 2, objective="cut", weights=weights).objective
            == optimal_partition(6, 3, 2, objective="cut", weights=weights).objective
        )


# --------------------------------------------------------------------------
# Structural properties
# --------------------------------------------------------------------------


def test_single_qpu_costs_nothing():
    weights = {(0, 1): 3.0, (1, 2): 2.0}
    result = optimal_partition(3, 1, 3, objective="cut", weights=weights)
    assert result.part == (0, 0, 0)
    assert result.objective == 0.0
    assert result.proved_optimal


def test_disconnected_components_are_separated():
    # Two triangles with no edge between them, and room for exactly one each.
    weights = {
        (0, 1): 5.0,
        (1, 2): 5.0,
        (0, 2): 5.0,
        (3, 4): 5.0,
        (4, 5): 5.0,
        (3, 5): 5.0,
    }
    result = optimal_partition(6, 2, 3, objective="cut", weights=weights)
    assert result.objective == 0.0
    assert result.part[0] == result.part[1] == result.part[2]
    assert result.part[3] == result.part[4] == result.part[5]
    assert result.part[0] != result.part[3]


def test_capacity_forces_a_cut():
    # A 4-clique that does not fit on one QPU must pay the 2x2 split: 4 edges.
    weights = {(i, j): 1.0 for i in range(4) for j in range(i + 1, 4)}
    result = optimal_partition(4, 2, 2, objective="cut", weights=weights)
    assert result.objective == 4.0


@pytest.mark.parametrize(("objective", "expected"), [("cut", 7.0), ("ebits", 8.0)])
def test_unit_capacity_proves_the_only_partition_without_search(
    objective: Literal["cut", "ebits"], expected: float
) -> None:
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cx(0, 2)
    circuit.cx(0, 1)
    circuit.swap(1, 2)
    circuit.ccx(0, 1, 2)
    packets = build_distributable_packets(circuit)
    weights = {(0, 1): 2.0, (0, 2): 1.0, (1, 2): 4.0}

    for part in itertools.permutations(range(4), 3):
        cost = (
            cut_weight(weights, list(part))
            if objective == "cut"
            else ebit_cost(packets, part, 4)
        )
        assert cost == expected

    result = optimal_partition(
        3, 4, 1, objective=objective, weights=weights, packets=packets, max_nodes=1
    )
    assert len(set(result.part)) == 3
    assert result.objective == expected
    assert result.proved_optimal and result.nodes == 0

    gap = partition_gap(
        [3, 1, 0],
        4,
        1,
        objective=objective,
        weights=weights,
        packets=packets,
        max_nodes=1,
    )
    assert gap == PartitionGap(
        heuristic=expected, optimal=expected, proved_optimal=True
    )
    assert gap.absolute == gap.relative == 0.0


def test_aggregation_beats_cut_weight_on_a_fan_out():
    """Many gates from one control into one QPU are a single e-bit.

    A 6-qubit star cannot fit on one QPU of capacity 3, so the optimum has to
    cut it. The two objectives then disagree about the price of the same
    partition, which is the whole reason the e-bit model exists.
    """
    qc = QuantumCircuit(6)
    for target in range(1, 6):
        qc.cz(0, target)
    packets = build_distributable_packets(qc)
    weights = {(0, target): 1.0 for target in range(1, 6)}

    best_cut = optimal_partition(6, 2, 3, objective="cut", weights=weights)
    best_ebits = optimal_partition(6, 2, 3, objective="ebits", packets=packets)

    # Root plus two leaves on one QPU, three leaves on the other.
    assert best_cut.objective == 3.0
    # Those same three cut gates share one cat copy.
    assert best_ebits.objective == 1.0
    assert cut_weight(weights, list(best_ebits.part)) == 3.0


def test_empty_instance():
    result = optimal_partition(0, 2, 4, objective="cut", weights={})
    assert result == ExactPartition(
        part=(), objective=0.0, proved_optimal=True, nodes=0
    )


def test_exhausted_budget_still_returns_a_feasible_partition():
    rng = random.Random(11)
    weights = random_weights(rng, 12, 0.6)
    result = optimal_partition(12, 4, 3, objective="cut", weights=weights, max_nodes=5)

    assert not result.proved_optimal
    loads = [0] * 4
    for qpu in result.part:
        loads[qpu] += 1
    assert max(loads) <= 3
    assert cut_weight(weights, list(result.part)) == result.objective


def test_exhausted_cut_search_reports_an_overflowing_incumbent_as_an_upper_bound():
    weights = {(0, 2): 1e308, (1, 3): 1e308, (0, 1): 1.0}

    limited = optimal_partition(4, 2, 2, weights=weights, max_nodes=1)
    full = optimal_partition(4, 2, 2, weights=weights)

    assert limited.part == (0, 0, 1, 1)
    assert limited.nodes == 1
    assert not limited.proved_optimal
    assert limited.objective == math.inf
    assert full.proved_optimal
    assert full.objective == 1.0


def test_cut_search_preserves_the_proof_when_every_feasible_cut_overflows() -> None:
    weight = sys.float_info.max
    weights = {(0, 1): weight, (0, 2): weight, (1, 2): weight}

    limited = optimal_partition(3, 2, 2, weights=weights, max_nodes=1)
    full = optimal_partition(3, 2, 2, weights=weights)

    assert limited.objective == full.objective == math.inf
    assert not limited.proved_optimal
    assert full.proved_optimal
    assert sorted(full.part.count(qpu) for qpu in range(2)) == [1, 2]


def test_larger_budget_never_returns_a_worse_answer():
    rng = random.Random(12)
    weights = random_weights(rng, 10, 0.5)
    small = optimal_partition(10, 3, 4, objective="cut", weights=weights, max_nodes=20)
    full = optimal_partition(10, 3, 4, objective="cut", weights=weights)

    assert full.proved_optimal
    assert full.objective <= small.objective


def test_ebit_traffic_matrix_sums_to_twice_the_cost():
    """The fused traffic sweep must describe the plan the cost prices."""
    rng = random.Random(5)
    qc = random_circuit(rng, 8, 4)
    packets = build_distributable_packets(qc)
    part = [rng.randrange(3) for _ in range(8)]

    traffic = ebit_traffic_matrix(packets, part, 3)
    total = sum(sum(row) for row in traffic)

    assert total == 2.0 * ebit_cost(packets, part, 3)
    for i in range(3):
        assert traffic[i][i] == 0.0
        for j in range(3):
            assert traffic[i][j] == traffic[j][i]


# --------------------------------------------------------------------------
# Gap reporting
# --------------------------------------------------------------------------


def test_gap_is_zero_for_an_optimal_partition():
    weights = {(0, 1): 4.0, (2, 3): 4.0, (1, 2): 1.0}
    best = optimal_partition(4, 2, 2, objective="cut", weights=weights)
    gap = partition_gap(best.part, 2, 2, objective="cut", weights=weights)

    assert gap == PartitionGap(
        heuristic=best.objective, optimal=best.objective, proved_optimal=True
    )
    assert gap.absolute == 0.0
    assert gap.relative == 0.0


def test_gap_measures_a_bad_partition():
    weights = {(0, 1): 4.0, (2, 3): 4.0, (1, 2): 1.0}
    gap = partition_gap([0, 1, 0, 1], 2, 2, objective="cut", weights=weights)

    assert gap.optimal == 1.0
    assert gap.heuristic == 9.0
    assert gap.absolute == 8.0
    assert gap.relative == 8.0


def test_gap_preserves_an_exact_excess_between_equal_rounded_cuts() -> None:
    large = 2.0**53
    weights = {(0, 1): large, (0, 2): large, (1, 2): large + 2}

    gap = partition_gap([0, 0, 1], 2, 2, weights=weights)

    assert asdict(gap) == {
        "heuristic": 2 * large,
        "optimal": 2 * large,
        "proved_optimal": True,
    }
    assert gap.absolute == 2.0
    assert gap.relative == 2.0**-53


@pytest.mark.parametrize("integer", [int, np.int64])
def test_exact_cut_and_gap_preserve_the_extra_unit_in_an_integer_weight(
    integer: Callable[[int], SupportsIndex],
) -> None:
    large = 2**53
    weights = {
        (0, 1): integer(large),
        (0, 2): integer(large + 1),
        (1, 2): integer(large),
    }

    result = optimal_partition(3, 2, 2, weights=weights)
    assert result.proved_optimal
    assert result.part[0] == result.part[2] != result.part[1]
    assert result.objective == float(2 * large)

    gap = partition_gap([0, 0, 1], 2, 2, weights=weights)
    assert gap.proved_optimal
    assert gap.heuristic == gap.optimal == float(2 * large)
    assert gap.absolute == 1.0
    assert gap.relative == 2.0**-54


def test_gap_accepts_an_infinite_ratio_against_a_positive_optimum() -> None:
    tiny = math.ulp(0.0)
    weights = {(0, 1): 1e308, (1, 2): tiny, (2, 3): 1e307}

    gap = partition_gap([0, 1, 1, 0], 2, 2, weights=weights)

    assert gap.proved_optimal
    assert gap.optimal == tiny
    assert math.isfinite(gap.absolute)
    assert gap.relative == math.inf


def test_gap_keeps_a_finite_excess_when_the_heuristic_cut_overflows() -> None:
    large = 1e308
    smaller = 7e307
    weights = {(0, 1): large, (0, 2): large, (1, 2): smaller}
    optimum = Fraction(large) + Fraction(smaller)
    excess = 2 * Fraction(large) - optimum

    gap = partition_gap([0, 1, 1], 2, 2, weights=weights)

    assert gap == PartitionGap(
        heuristic=math.inf, optimal=float(optimum), proved_optimal=True
    )
    assert gap.absolute == float(excess)
    assert gap.relative == float(excess / optimum)


def test_gap_preserves_the_difference_when_even_the_optimum_overflows() -> None:
    largest, middle, smallest = 1.1e308, 1e308, 9e307
    weights = {(0, 1): largest, (0, 2): middle, (1, 2): smallest}
    optimum = Fraction(middle) + Fraction(smallest)
    excess = Fraction(largest) - Fraction(smallest)

    gap = partition_gap([0, 1, 1], 2, 2, weights=weights)

    assert gap == PartitionGap(
        heuristic=math.inf, optimal=math.inf, proved_optimal=True
    )
    assert gap.absolute == float(excess)
    assert gap.relative == float(excess / optimum)


def test_gap_can_report_an_unrepresentable_absolute_excess() -> None:
    weights = {(0, 2): 1e308, (1, 3): 1e308, (0, 1): 1.5}
    gap = partition_gap([0, 0, 1, 1], 2, 2, weights=weights)

    assert gap == PartitionGap(heuristic=math.inf, optimal=1.5, proved_optimal=True)
    assert gap.absolute == math.inf
    assert gap.relative == float((2 * Fraction(1e308) - Fraction(1.5)) / Fraction(1.5))


def test_gap_uses_a_cheaper_feasible_partition_when_search_is_exhausted() -> None:
    weights = {(0, 1): 1.0, (1, 2): 20.0, (2, 3): 1.0, (0, 3): 20.0}
    limited = optimal_partition(4, 2, 2, weights=weights, max_nodes=1)
    gap = partition_gap([0, 1, 1, 0], 2, 2, weights=weights, max_nodes=1)

    assert limited.objective == 40.0
    assert gap == PartitionGap(heuristic=2.0, optimal=2.0, proved_optimal=False)
    assert gap.absolute == gap.relative == 0.0


def test_a_zero_cost_heuristic_proves_optimality_even_on_a_small_budget() -> None:
    weights = {(0, 2): 2.0, (1, 3): 2.0}
    limited = optimal_partition(4, 2, 2, weights=weights, max_nodes=1)
    gap = partition_gap([0, 1, 0, 1], 2, 2, weights=weights, max_nodes=1)

    assert limited.objective == 4.0
    assert not limited.proved_optimal
    assert gap == PartitionGap(heuristic=0.0, optimal=0.0, proved_optimal=True)


@pytest.mark.parametrize("crossing_weight", [0.0, 1.0])
def test_gap_seeds_search_when_first_fit_cut_exceeds_float_range(
    crossing_weight: float,
) -> None:
    weights = {(0, 2): 1e308, (1, 3): 1e308, (0, 1): crossing_weight}
    part = [0, 1, 0, 1]

    gap = partition_gap(part, 2, 2, weights=weights, max_nodes=1)

    assert gap == PartitionGap(
        heuristic=crossing_weight,
        optimal=crossing_weight,
        proved_optimal=(crossing_weight == 0.0),
    )


@pytest.mark.parametrize(("objective", "expected"), [("cut", 3.0), ("ebits", 1.0)])
def test_exact_costs_allow_sparse_qpu_labels(objective, expected):
    n_qpus = 10**400
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    options = dict(
        objective=objective,
        weights={(0, 1): 3.0},
        packets=build_distributable_packets(circuit),
    )

    exact = optimal_partition(2, n_qpus, 1, **options)
    gap = partition_gap([n_qpus - 1, n_qpus - 2], n_qpus, 1, **options)

    assert exact.proved_optimal and exact.objective == expected
    assert gap == PartitionGap(
        heuristic=expected, optimal=expected, proved_optimal=True
    )


@pytest.mark.parametrize(("objective", "expected"), [("cut", 3.0), ("ebits", 1.0)])
def test_exact_costs_accept_numpy_integral_sizes_and_qpu_labels(
    objective: Literal["cut", "ebits"], expected: float
) -> None:
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    packets = build_distributable_packets(circuit)
    weights = {(0, 1): 3.0}
    n_qpus = np.uint64(2**64 - 1)
    labels = [np.uint64(0), np.uint64(2**64 - 2)]
    capacity = np.int8(1)

    exact = optimal_partition(
        np.int64(2),
        n_qpus,
        capacity,
        objective=objective,
        weights=weights,
        packets=packets,
        max_nodes=np.int64(3),
    )
    gap = partition_gap(
        labels,
        n_qpus,
        capacity,
        objective=objective,
        weights=weights,
        packets=packets,
        max_nodes=np.int64(3),
    )

    assert exact.proved_optimal and exact.objective == expected
    assert gap == PartitionGap(
        heuristic=expected, optimal=expected, proved_optimal=True
    )


def test_relative_gap_is_zero_when_the_optimum_is_zero():
    weights = {(0, 1): 2.0}
    gap = partition_gap([0, 0], 2, 2, objective="cut", weights=weights)
    assert gap.optimal == 0.0
    assert gap.relative == 0.0


def test_gap_rejects_a_partition_that_overfills_a_qpu():
    weights = {(0, 1): 1.0}
    with pytest.raises(ValueError, match="more than 1 qubits on QPU 0"):
        partition_gap([0, 0], 2, 1, objective="cut", weights=weights)


def test_gap_rejects_an_out_of_range_qpu():
    weights = {(0, 1): 1.0}
    with pytest.raises(ValueError, match="outside the valid QPU range"):
        partition_gap([0, 2], 2, 2, objective="cut", weights=weights)


@pytest.mark.parametrize(
    "part",
    [
        "",
        b"\x00\x01",
        bytearray((0, 1)),
        {0: 0, 1: 0, 2: 1},
        {0, 1, 2},
        None,
        np.array(0),
    ],
)
def test_gap_rejects_placements_without_ordered_labels(part: object) -> None:
    with pytest.raises(ValueError, match="part must be a sequence of integer QPU"):
        partition_gap(cast(Any, part), 3, 2, weights={(0, 1): 4.0})


def test_gap_uses_integer_array_labels_in_logical_order() -> None:
    weights = {(0, 1): 4.0}
    ordered = cast(Any, np.array([0, 0, 1], dtype=np.int8))

    assert partition_gap(ordered, 3, 2, weights=weights) == PartitionGap(0.0, 0.0, True)


def test_no_shipped_strategy_beats_the_proved_optimum():
    """A heuristic below the optimum means one of the two is wrong.

    This is a cross-check between two independent implementations of both
    objectives, so it catches an error in either.
    """
    from qiskit import transpile

    from quport import MultiQPUArchitecture, MultiQPUConfig
    from quport.interaction import extract_twoq_weights
    from quport.partition import (
        balanced_greedy_partition,
        ebit_partition,
        heavy_edge_clustering_partition,
        tpccap_partition,
        tpccap_sa_partition,
    )
    from quport.pipeline import random_benchmark_circuit

    cfg = MultiQPUConfig(
        n_qpus=3,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=2,
        inter_topology="ring",
        optimization_level=0,
    )
    arch = MultiQPUArchitecture(cfg)
    capacity = cfg.capacity_per_qpu()
    sp = arch.qpu_shortest_paths()

    for seed in range(3):
        qc = transpile(
            random_benchmark_circuit(n_logical=9, depth=8, seed=seed),
            basis_gates=list(cfg.basis_gates),
            optimization_level=0,
            seed_transpiler=seed,
        )
        weights = extract_twoq_weights(qc)
        packets = build_distributable_packets(qc)
        n = qc.num_qubits
        common = dict(
            n=n,
            weights=weights,
            n_qpus=cfg.n_qpus,
            capacity=capacity,
            comm_ports_per_qpu=cfg.comm_qubits_per_qpu,
            sp=sp,
            seed=seed,
        )

        parts = [
            balanced_greedy_partition(
                n=n, weights=weights, n_qpus=cfg.n_qpus, capacity=capacity, seed=seed
            ).part,
            heavy_edge_clustering_partition(
                n=n, weights=weights, n_qpus=cfg.n_qpus, capacity=capacity
            ),
            tpccap_partition(**common)[0].part,
            tpccap_sa_partition(**common)[0].part,
            # The shipped "ebit" strategy itself, so this tracks its weights.
            ebit_partition(**common, packets=packets)[0].part,
        ]

        for part in parts:
            # partition_gap raises if the heuristic scores below the optimum.
            assert (
                partition_gap(
                    part, cfg.n_qpus, capacity, objective="cut", weights=weights
                ).absolute
                >= 0.0
            )
            assert (
                partition_gap(
                    part, cfg.n_qpus, capacity, objective="ebits", packets=packets
                ).absolute
                >= 0.0
            )


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(objective="both"), "objective must be"),
        (dict(objective="cut"), "requires weights"),
        (dict(objective="ebits"), "requires packets"),
    ],
)
def test_missing_inputs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        optimal_partition(4, 2, 2, **kwargs)


def test_packet_qubit_count_must_match():
    packets = build_distributable_packets(QuantumCircuit(3))
    with pytest.raises(ValueError, match="same number of qubits"):
        optimal_partition(4, 2, 2, objective="ebits", packets=packets)


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_exact_partitioning_rejects_numpy_durations_as_indices(unit: str) -> None:
    count = np.timedelta64(2, unit)
    label = np.timedelta64(0, unit)
    weights = {(0, 1): 1.0}
    with pytest.raises(ValueError, match="n must be an integer"):
        optimal_partition(count, 2, 1, weights=weights)
    with pytest.raises(ValueError, match="integer logical indices"):
        optimal_partition(2, 2, 1, weights={(label, 1): 1.0})
    with pytest.raises(ValueError, match="integer QPU index"):
        partition_gap([label, 1], 2, 1, weights=weights)


@pytest.mark.parametrize(
    "args, message",
    [
        ((-1, 2, 2), "n must be non-negative"),
        ((4, 0, 2), "n_qpus must be positive"),
        ((4, 2, -1), "capacity must be non-negative"),
        ((True, 2, 2), "n must be an integer"),
    ],
)
def test_dimension_validation(args, message):
    with pytest.raises(ValueError, match=message):
        optimal_partition(*args, objective="cut", weights={})


def test_insufficient_capacity_is_rejected():
    with pytest.raises(RuntimeError, match="Insufficient capacity"):
        optimal_partition(5, 2, 2, objective="cut", weights={})


def test_max_nodes_must_be_positive():
    with pytest.raises(ValueError, match="max_nodes must be positive"):
        optimal_partition(4, 2, 2, objective="cut", weights={}, max_nodes=0)


def test_weight_validation_matches_cut_weight():
    with pytest.raises(ValueError, match="out-of-range"):
        optimal_partition(2, 2, 2, objective="cut", weights={(0, 5): 1.0})
    with pytest.raises(ValueError, match="non-negative"):
        optimal_partition(2, 2, 2, objective="cut", weights={(0, 1): -1.0})


def test_relative_gap_is_infinite_when_the_optimum_is_zero_and_the_heuristic_is_not():
    """A wasted e-bit against a free optimum is not a 0% miss."""
    weights = {(0, 1): 2.0}
    gap = partition_gap([0, 1], 2, 2, objective="cut", weights=weights)

    assert gap.optimal == 0.0
    assert gap.heuristic == 2.0
    assert gap.absolute == 2.0
    assert gap.relative == math.inf


def test_the_reported_cut_optimum_is_cut_weight_of_its_partition() -> None:
    """The search sums per qubit, cut_weight per edge; the report must not differ.

    Floating addition does not associate, so with large fractional weights the
    two orders gave different last bits, and partition_gap then raised "beats
    the proved optimum" on the optimum's own partition.
    """
    weights = {
        (0, 1): 70660612.1,
        (0, 2): 7235443.2,
        (0, 3): 91784877.9,
        (1, 2): 22948685.7,
        (1, 3): 80531160.4,
        (2, 3): 15106945.0,
    }
    best = optimal_partition(4, 4, 1, objective="cut", weights=weights)

    assert best.objective == cut_weight(weights, list(best.part))
    gap = partition_gap(list(best.part), 4, 1, objective="cut", weights=weights)
    assert gap.absolute == 0.0
    assert gap.relative == 0.0


def test_partition_gap_stays_zero_on_the_optimum_for_large_fractional_weights() -> None:
    rng = random.Random(3)
    for _ in range(300):
        n = rng.randint(2, 6)
        n_qpus = rng.randint(1, 3)
        capacity = -(-n // n_qpus) + rng.randint(0, 1)
        weights = {
            (i, j): rng.uniform(1.0, 1e8)
            for i in range(n)
            for j in range(i + 1, n)
            if rng.random() < 0.7
        }
        best = optimal_partition(n, n_qpus, capacity, objective="cut", weights=weights)
        gap = partition_gap(
            list(best.part), n_qpus, capacity, objective="cut", weights=weights
        )
        assert gap.absolute == 0.0


def test_an_exhausted_search_reports_the_nodes_it_explored() -> None:
    """``max_nodes`` is a ceiling on explored nodes, and ``nodes`` never passes it."""
    rng = random.Random(11)
    weights = {
        (i, j): rng.randint(1, 4)
        for i in range(12)
        for j in range(i + 1, 12)
        if rng.random() < 0.6
    }
    for budget in (1, 5, 100):
        result = optimal_partition(
            12, 4, 3, objective="cut", weights=weights, max_nodes=budget
        )
        assert result.nodes == budget
        assert not result.proved_optimal

    full = optimal_partition(12, 4, 3, objective="cut", weights=weights)
    exact_budget = optimal_partition(
        12, 4, 3, objective="cut", weights=weights, max_nodes=full.nodes
    )
    # A budget of exactly the nodes the proof needs still proves it.
    assert exact_budget.proved_optimal
    assert exact_budget.objective == full.objective


@pytest.mark.parametrize("objective", ["cut", "ebits"])
def test_zero_objective_closes_the_proof_at_the_node_limit(
    objective: Literal["cut", "ebits"],
) -> None:
    weights = {(0, 1): 1.0, (1, 2): 1.0, (3, 4): 1.0, (4, 5): 1.0}
    circuit = QuantumCircuit(6)
    for first, second in weights:
        circuit.cx(first, second)
    packets = build_distributable_packets(circuit)

    # The degree-ordered seed splits both paths. The budget of 19 finishes
    # the first assignment that keeps each whole path on a single QPU.
    limited = optimal_partition(
        6, 2, 3, objective=objective, weights=weights, packets=packets, max_nodes=18
    )
    assert not limited.proved_optimal
    assert limited.objective == 3.0

    for budget in (19, 20):
        exact = optimal_partition(
            6,
            2,
            3,
            objective=objective,
            weights=weights,
            packets=packets,
            max_nodes=budget,
        )
        assert exact.proved_optimal
        assert exact.objective == 0.0
        assert exact.part == (0, 0, 0, 1, 1, 1)
        assert exact.nodes == 19

    gap = partition_gap(
        limited.part,
        2,
        3,
        objective=objective,
        weights=weights,
        packets=packets,
        max_nodes=19,
    )
    assert gap == PartitionGap(heuristic=3.0, optimal=0.0, proved_optimal=True)
    assert gap.absolute == 3.0
    assert gap.relative == math.inf


@pytest.mark.parametrize("objective", ["cut", "ebits"])
def test_improved_incumbent_closes_an_already_bounded_branch(
    objective: Literal["cut", "ebits"],
) -> None:
    weights = {(0, 1): 3, (1, 2): 3, (1, 3): 5, (2, 3): 5}
    circuit = QuantumCircuit(4)
    for (first, second), count in weights.items():
        for _ in range(count):
            circuit.cx(first, second)
            circuit.h(first)
    packets = build_distributable_packets(circuit)
    inputs = dict(objective=objective, weights=weights, packets=packets)

    # The 11th node improves the incumbent from 11 to 8. The open branch's
    # prefix already costs 8, so its remaining child needs no visit.
    limited = optimal_partition(4, 3, 2, max_nodes=11, **inputs)
    assert limited.objective == 8.0
    assert not limited.proved_optimal

    exact = optimal_partition(4, 3, 2, max_nodes=12, **inputs)
    assert exact.objective == 8.0
    assert exact.proved_optimal
    assert exact.nodes == 12
    gap = partition_gap([1, 0, 1, 0], 3, 2, max_nodes=12, **inputs)
    assert gap == PartitionGap(heuristic=11.0, optimal=8.0, proved_optimal=True)


def test_budgeted_cut_search_keeps_exact_degree_ordering() -> None:
    large = 2.0**53
    weights = {(0, 2): large, (1, 3): large, (2, 4): 1.0}

    # The last edge gives qubit 2 the highest exact degree. First-fit then
    # groups 2 with 0 and 1 with 3, keeping both heavy edges within a QPU.
    for edges in (weights, dict(reversed(weights.items()))):
        result = optimal_partition(5, 3, 2, weights=edges, max_nodes=1)
        assert result.part == (0, 1, 0, 1, 2)
        assert result.objective == 1.0
        assert result.nodes == 1
        assert not result.proved_optimal


def test_cut_search_does_not_prune_on_a_rounded_partial_sum() -> None:
    weights = {
        (1, 3): 2.0,
        (1, 2): 2.0,
        (0, 2): 2e16,
        (0, 3): 3.0,
        (0, 1): 2e16,
    }
    result = optimal_partition(4, 2, 2, weights=weights)

    assert result.proved_optimal
    assert result.objective == math.fsum([2e16, 2.0, 3.0])
    assert result.objective == brute_force(4, 2, 2, lambda p: cut_weight(weights, p))
    assert result.objective == cut_weight(
        dict(reversed(weights.items())), list(result.part)
    )


def test_deep_cut_search_respects_its_node_budget() -> None:
    n = 2 * (sys.getrecursionlimit() // 2 + 10)
    weights = {(qubit, qubit + 1): 1.0 for qubit in range(n - 1)}
    result = optimal_partition(n, 2, n // 2, weights=weights, max_nodes=2 * n)

    assert result.nodes == 2 * n
    assert not result.proved_optimal
    assert result.part.count(0) == result.part.count(1) == n // 2
    assert result.objective == cut_weight(weights, list(result.part)) == 1.0
