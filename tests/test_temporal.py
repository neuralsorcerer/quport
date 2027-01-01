# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for time-varying qubit placement.

The load-bearing property is the reduction: with one window, or with the same
assignment in every window, the temporal cost must be *identically* the static
e-bit count. Without it a reported saving would be measured against a different
model, and any number this module produces would be meaningless.
"""

from __future__ import annotations

import itertools
import json
import random
from typing import Any, cast

import pytest
from qiskit import QuantumCircuit

from quport.hypergraph import build_distributable_packets, ebit_cost
from quport.temporal import (
    TemporalCost,
    TemporalPartition,
    TemporalResult,
    TemporalWindow,
    optimize_temporal_partition,
    split_windows,
    static_temporal_partition,
    temporal_ebit_cost,
)


def random_circuit(rng, n, depth):
    qc = QuantumCircuit(n)
    for _ in range(depth):
        for qubit in range(n):
            if rng.random() < 0.35:
                getattr(qc, rng.choice(["h", "x", "z", "s", "t", "sx"]))(qubit)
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


def _shifting_neighbourhood(repeats: int = 5) -> QuantumCircuit:
    """A qubit that talks to one group early and a different group late.

    An ``h`` before each gate closes the packet, so no single cat copy can span
    the phases and the control genuinely pays per gate on whichever side it is
    stranded. This is the shape time-varying placement exists for.
    """
    qc = QuantumCircuit(6)
    for _ in range(repeats):
        for target in (1, 2):
            qc.h(0)
            qc.cz(0, target)
    for _ in range(repeats):
        for target in (3, 4, 5):
            qc.h(0)
            qc.cz(0, target)
    return qc


# ---------------------------------------------------------------------------
# The reduction property
# ---------------------------------------------------------------------------


def test_holding_one_assignment_costs_exactly_the_static_ebit_count():
    """Randomised: the generalisation must add no cost of its own."""
    rng = random.Random(20260818)
    checked = 0

    for _ in range(150):
        n = rng.randint(2, 9)
        n_qpus = rng.randint(1, 4)
        decomposition = build_distributable_packets(
            random_circuit(rng, n, rng.randint(1, 5))
        )
        part = [rng.randrange(n_qpus) for _ in range(n)]
        static = ebit_cost(decomposition, part, n_qpus)

        for count in (1, 2, 3, 5):
            windows = split_windows(decomposition, count)
            cost = temporal_ebit_cost(
                decomposition, static_temporal_partition(part, windows), n_qpus
            )
            assert cost.total == static
            assert cost.moves == 0
            assert cost.migration_ebits == 0
            checked += 1

    assert checked >= 400


def test_a_single_window_is_the_static_model():
    decomposition = build_distributable_packets(_shifting_neighbourhood())
    windows = split_windows(decomposition, 1)
    part = [0, 0, 0, 1, 1, 1]

    assert len(windows) == 1
    cost = temporal_ebit_cost(
        decomposition, static_temporal_partition(part, windows), 2
    )
    assert cost.total == ebit_cost(decomposition, part, 2)


# ---------------------------------------------------------------------------
# Cost semantics
# ---------------------------------------------------------------------------


def test_a_moved_root_loses_its_cat_copies():
    """Teleporting a root starts a new epoch, so its copy is re-paid.

    Two `cz` from one control into one remote QPU share a copy and cost one
    e-bit. Move the control between them and the second gate needs a fresh copy,
    so the same two gates cost two -- plus the teleport itself.
    """
    qc = QuantumCircuit(3)
    qc.cz(0, 2)
    qc.cz(0, 2)
    decomposition = build_distributable_packets(qc)
    windows = (TemporalWindow(0, 1), TemporalWindow(1, 2))

    stationary = TemporalPartition(windows=windows, assignments=((0, 0, 1), (0, 0, 1)))
    assert temporal_ebit_cost(decomposition, stationary, 2).total == 1

    moved = TemporalPartition(windows=windows, assignments=((0, 0, 1), (1, 0, 1)))
    cost = temporal_ebit_cost(decomposition, moved, 2)
    assert cost.moves == 1
    assert cost.migration_ebits == 1
    # The first gate is remote, the second is local once the root has moved.
    assert cost.packet_ebits == 1
    assert cost.total == 2


def test_a_moved_partner_needs_a_second_copy():
    """A partner that migrates mid-packet is a second destination, not the same one."""
    qc = QuantumCircuit(4)
    qc.cz(0, 1)
    qc.cz(0, 1)
    decomposition = build_distributable_packets(qc)
    windows = (TemporalWindow(0, 1), TemporalWindow(1, 2))

    # Partner on QPU 1 throughout: one copy.
    settled = TemporalPartition(
        windows=windows, assignments=((0, 1, 0, 1), (0, 1, 0, 1))
    )
    assert temporal_ebit_cost(decomposition, settled, 3).packet_ebits == 1

    # Partner moves to QPU 2: the root now needs a copy there too.
    roaming = TemporalPartition(
        windows=windows, assignments=((0, 1, 0, 1), (0, 2, 0, 1))
    )
    cost = temporal_ebit_cost(decomposition, roaming, 3)
    assert cost.packet_ebits == 2
    assert cost.moves == 1


def test_migration_cost_is_configurable():
    decomposition = build_distributable_packets(_shifting_neighbourhood(2))
    windows = split_windows(decomposition, 2)
    partition = TemporalPartition(
        windows=windows,
        assignments=((0, 0, 0, 1, 1, 1), (1, 0, 0, 0, 1, 1)),
    )

    cheap = temporal_ebit_cost(decomposition, partition, 2, migration_cost=1)
    dear = temporal_ebit_cost(decomposition, partition, 2, migration_cost=4)

    assert cheap.moves == dear.moves == 2
    assert cheap.migration_ebits == 2
    assert dear.migration_ebits == 8
    assert dear.total - cheap.total == 6
    assert dear.packet_ebits == cheap.packet_ebits


def test_free_migration_never_costs_more_than_static():
    decomposition = build_distributable_packets(_shifting_neighbourhood())
    windows = split_windows(decomposition, 3)
    part = [0, 0, 0, 1, 1, 1]

    result = optimize_temporal_partition(
        decomposition, part, 2, 3, windows, migration_cost=0
    )
    assert result.cost.migration_ebits == 0
    assert result.cost.total <= result.static_cost


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------


def test_moving_a_qubit_pays_when_its_neighbourhood_shifts():
    decomposition = build_distributable_packets(_shifting_neighbourhood())
    windows = split_windows(decomposition, 2)
    part = [0, 0, 0, 1, 1, 1]

    result = optimize_temporal_partition(decomposition, part, 2, 3, windows, seed=0)

    assert result.static_cost == 15
    assert result.cost.total < result.static_cost
    assert result.cost.moves > 0
    assert result.reduction > 0.3
    # The control is the qubit whose neighbourhood shifts, so it is the one that
    # should move; capacity is full, so something must come back the other way.
    moved = {
        qubit for qubit, _boundary, _source, _target in result.partition.migrations()
    }
    assert 0 in moved
    assert len(moved) >= 2


def test_optimization_never_returns_worse_than_static():
    rng = random.Random(4)
    for _ in range(12):
        n = rng.randint(4, 8)
        n_qpus = rng.randint(2, 3)
        capacity = -(-n // n_qpus)
        decomposition = build_distributable_packets(random_circuit(rng, n, 4))
        part = []
        loads = [0] * n_qpus
        for qubit in range(n):
            choices = [q for q in range(n_qpus) if loads[q] < capacity]
            pick = rng.choice(choices)
            loads[pick] += 1
            part.append(pick)

        for count in (1, 2, 3):
            windows = split_windows(decomposition, count)
            result = optimize_temporal_partition(
                decomposition, part, n_qpus, capacity, windows, seed=rng.randrange(10)
            )
            assert result.cost.total <= result.static_cost
            assert result.saved >= 0
            # The reported cost must be the cost of the reported partition.
            assert (
                temporal_ebit_cost(decomposition, result.partition, n_qpus).total
                == result.cost.total
            )
            # Capacity holds in every window, not just the first.
            for assignment in result.partition.assignments:
                counts = [0] * n_qpus
                for qpu in assignment:
                    counts[qpu] += 1
                assert max(counts) <= capacity


def test_a_temporal_plan_never_loses_to_the_stationary_one():
    """The guarantee that makes a reported migration saving meaningful.

    The search's neighbourhood includes whole-circuit moves, so it improves the
    static placement too. Seeded naively, the larger temporal neighbourhood
    could settle in a worse basin and report a "time-varying saving" that in
    fact loses to plain re-placement. The temporal phase therefore starts from
    the best stationary placement, which orders the three costs by construction.
    """
    rng = random.Random(2024)
    for _ in range(10):
        n = rng.randint(5, 9)
        n_qpus = rng.randint(2, 3)
        capacity = -(-n // n_qpus)
        decomposition = build_distributable_packets(random_circuit(rng, n, 5))
        part = []
        loads = [0] * n_qpus
        for _qubit in range(n):
            pick = rng.choice([q for q in range(n_qpus) if loads[q] < capacity])
            loads[pick] += 1
            part.append(pick)

        for count in (1, 2, 4):
            result = optimize_temporal_partition(
                decomposition,
                part,
                n_qpus,
                capacity,
                split_windows(decomposition, count),
                seed=rng.randrange(100),
            )
            assert result.cost.total <= result.stationary_cost
            assert result.stationary_cost <= result.static_cost
            assert result.migration_saved >= 0
            assert result.migration_reduction >= 0.0


def test_one_window_makes_the_stationary_cost_the_whole_answer():
    decomposition = build_distributable_packets(_shifting_neighbourhood())
    windows = split_windows(decomposition, 1)

    result = optimize_temporal_partition(
        decomposition, [0, 0, 0, 1, 1, 1], 2, 3, windows, seed=0
    )
    assert result.cost.moves == 0
    assert result.cost.total == result.stationary_cost
    assert result.migration_saved == 0
    assert result.migration_reduction == 0.0


def test_an_expensive_teleport_leaves_only_the_stationary_gain():
    """Price migration out of reach and the plan collapses to re-placement."""
    decomposition = build_distributable_packets(_shifting_neighbourhood())
    windows = split_windows(decomposition, 3)

    result = optimize_temporal_partition(
        decomposition, [0, 0, 0, 1, 1, 1], 2, 3, windows, migration_cost=10_000, seed=0
    )
    assert result.cost.moves == 0
    assert result.cost.total == result.stationary_cost


def test_migration_lower_bound_skips_full_cost_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quport import temporal

    circuit = QuantumCircuit(3)
    circuit.swap(0, 1)
    circuit.swap(1, 2)
    circuit.swap(0, 2)
    packets = build_distributable_packets(circuit)
    windows = split_windows(packets, 3)
    cost = temporal._cost

    def check_cost(decomposition, assignments, starts, last_stop, migration):
        # Any migration already costs more than the incumbent's four e-bits.
        assert all(assignment == assignments[0] for assignment in assignments)
        return cost(decomposition, assignments, starts, last_stop, migration)

    monkeypatch.setattr(temporal, "_cost", check_cost)
    result = optimize_temporal_partition(
        packets, [0, 0, 1], 2, 2, windows, migration_cost=1000, max_passes=1, seed=0
    )

    assert result.cost.total == result.static_cost == result.stationary_cost == 4
    assert result.cost.moves == 0
    assert result.passes == 2


def test_optimization_matches_brute_force_on_small_instances():
    """The search is judged against every feasible placement, not against itself."""
    rng = random.Random(777)
    checked = 0

    for _ in range(25):
        n = rng.randint(2, 4)
        n_qpus = rng.randint(1, 2)
        capacity = rng.randint(1, n)
        if n > n_qpus * capacity:
            continue
        decomposition = build_distributable_packets(random_circuit(rng, n, 2))
        windows = split_windows(decomposition, 2)

        feasible = []
        for candidate in itertools.product(range(n_qpus), repeat=n):
            loads = [0] * n_qpus
            ok = True
            for qpu in candidate:
                loads[qpu] += 1
                if loads[qpu] > capacity:
                    ok = False
                    break
            if ok:
                feasible.append(candidate)

        optimum = min(
            temporal_ebit_cost(
                decomposition,
                TemporalPartition(windows=tuple(windows), assignments=combo),
                n_qpus,
            ).total
            for combo in itertools.product(feasible, repeat=len(windows))
        )
        found = min(
            optimize_temporal_partition(
                decomposition, list(seed), n_qpus, capacity, windows, seed=0
            ).cost.total
            for seed in feasible
        )
        assert found == optimum
        checked += 1

    assert checked >= 10


def test_interval_moves_reach_what_single_window_moves_cannot():
    """A qubit worth relocating for several windows must be relocatable at once.

    Moving it for one window pays two migrations against one window of traffic
    and rarely wins, so a single-window neighbourhood stalls at the static seed.
    Cutting the same circuit into more windows must not make the result worse.
    """
    decomposition = build_distributable_packets(_shifting_neighbourhood(6))
    part = [0, 0, 0, 1, 1, 1]

    coarse = optimize_temporal_partition(
        decomposition, part, 2, 3, split_windows(decomposition, 2), seed=0
    )
    fine = optimize_temporal_partition(
        decomposition, part, 2, 3, split_windows(decomposition, 6), seed=0
    )

    assert coarse.reduction > 0.3
    assert fine.reduction > 0.3
    # Six windows still moves the control just once each way, not once per window.
    assert fine.cost.moves <= 4


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


def test_split_windows_are_contiguous_and_start_at_zero():
    rng = random.Random(9)
    decomposition = build_distributable_packets(random_circuit(rng, 6, 5))

    for count in (1, 2, 3, 7, 40):
        windows = split_windows(decomposition, count)
        assert windows[0].start == 0
        assert len(windows) <= count
        for before, after in zip(windows, windows[1:]):
            assert before.stop == after.start
            assert before.stop > before.start


@pytest.mark.parametrize(("gate_count", "window_count"), [(25, 22), (34, 28)])
def test_split_windows_rounds_exact_half_gate_boundaries_to_even(
    gate_count: int, window_count: int
) -> None:
    from fractions import Fraction

    circuit = QuantumCircuit(2)
    for _ in range(gate_count):
        circuit.cx(0, 1)
        circuit.h(1)
    packets = build_distributable_packets(circuit)
    expected_stops = tuple(
        2 * round(Fraction(index * gate_count, window_count)) - 1
        for index in range(1, window_count + 1)
    )

    assert (
        tuple(window.stop for window in split_windows(packets, window_count))
        == expected_stops
    )


def test_split_windows_handles_a_circuit_with_no_communication():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.t(1)
    decomposition = build_distributable_packets(qc)

    windows = split_windows(decomposition, 4)
    assert len(windows) == 1
    cost = temporal_ebit_cost(
        decomposition, static_temporal_partition([0, 1, 1], windows), 2
    )
    assert cost.total == 0


def test_migrations_and_to_dict_describe_the_same_plan():
    windows = (TemporalWindow(0, 4), TemporalWindow(4, 9))
    partition = TemporalPartition(windows=windows, assignments=((0, 1, 0), (1, 1, 0)))

    assert partition.n_qubits == 3
    assert partition.migrations() == ((0, 0, 0, 1),)

    payload = partition.to_dict()
    assert payload["windows"] == [
        {"start": 0, "stop": 4},
        {"start": 4, "stop": 9},
    ]
    assert payload["assignments"] == [[0, 1, 0], [1, 1, 0]]
    assert payload["migrations"] == [
        {"qubit": 0, "boundary": 0, "from_qpu": 0, "to_qpu": 1}
    ]


def test_integral_window_and_qpu_labels_describe_the_same_migration() -> None:
    import numpy as np

    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    circuit.cx(0, 1)
    packets = build_distributable_packets(circuit)
    source = 2**63
    target = source - 1
    windows = (
        TemporalWindow(np.int8(0), np.int8(1)),  # type: ignore[arg-type]
        TemporalWindow(np.int8(1), np.int8(2)),  # type: ignore[arg-type]
    )
    partition = TemporalPartition(
        windows=windows,
        assignments=((np.uint64(source), 0), (np.int64(target), 1)),  # type: ignore[arg-type]
    )

    assert partition.migrations() == ((0, 0, source, target), (1, 0, 0, 1))
    payload = json.loads(json.dumps(partition.to_dict()))
    assert payload["windows"] == [{"start": 0, "stop": 1}, {"start": 1, "stop": 2}]
    assert payload["assignments"] == [[source, 0], [target, 1]]
    assert payload["migrations"] == [
        {"qubit": 0, "boundary": 0, "from_qpu": source, "to_qpu": target},
        {"qubit": 1, "boundary": 0, "from_qpu": 0, "to_qpu": 1},
    ]
    price = 2**64 - 1
    assert temporal_ebit_cost(
        packets,
        partition,
        np.uint64(source + 1),  # type: ignore[arg-type]
        migration_cost=np.uint64(price),  # type: ignore[arg-type]
    ) == TemporalCost(
        packet_ebits=2, unpackable_ebits=0, migration_ebits=2 * price, moves=2
    )


def test_temporal_cost_counts_integral_scalars_without_overflow() -> None:
    import numpy as np

    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    packets = build_distributable_packets(circuit)
    windows = (TemporalWindow(0, 1), TemporalWindow(1, 2))
    partition = TemporalPartition(windows, ((0, 1), (1, 1)))
    migration_cost = np.int64(2**63 - 1)
    expected = temporal_ebit_cost(
        packets, partition, 2, migration_cost=migration_cost  # type: ignore[arg-type]
    )
    cost = TemporalCost(1, 0, migration_cost, 1)  # type: ignore[arg-type]

    assert cost.total == expected.total == 2**63
    assert cost == expected
    assert type(cost.migration_ebits) is int


def test_temporal_result_preserves_small_savings_between_large_integral_scalars() -> (
    None
):
    import numpy as np

    windows = (TemporalWindow(0, 1), TemporalWindow(1, 2))
    partition = TemporalPartition(windows, ((0,), (1,)))
    cost = TemporalCost(0, 0, np.int64(2**63 - 1), 1)  # type: ignore[arg-type]
    static_cost = 2**63 + 4
    stationary_cost = 2**63 + 1
    result = TemporalResult(
        partition,
        cost,
        np.uint64(static_cost),  # type: ignore[arg-type]
        np.uint64(stationary_cost),  # type: ignore[arg-type]
        np.int32(2),  # type: ignore[arg-type]
    )

    assert result.saved == 5
    assert result.migration_saved == 2
    assert result.reduction == 5 / static_cost
    assert result.migration_reduction == 2 / stationary_cost
    assert type(result.passes) is int


def test_temporal_optimizer_normalizes_integral_geometry_and_controls() -> None:
    import numpy as np

    packets = build_distributable_packets(_shifting_neighbourhood())
    windows = split_windows(packets, np.int8(3))  # type: ignore[arg-type]
    held = [0, 0, 0, 1, 1, 1]
    expected = optimize_temporal_partition(
        packets, held, 2, 3, windows, migration_cost=1, max_passes=2, seed=0
    )
    actual = optimize_temporal_partition(
        packets,
        held,
        np.int8(2),  # type: ignore[arg-type]
        np.int8(3),  # type: ignore[arg-type]
        windows,
        migration_cost=np.uint8(1),  # type: ignore[arg-type]
        max_passes=np.int8(2),  # type: ignore[arg-type]
        seed=0,
    )
    assert actual == expected


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_temporal_placement_rejects_numpy_durations_as_indices(unit: str) -> None:
    import numpy as np

    zero = np.timedelta64(0, unit)
    one = np.timedelta64(1, unit)
    with pytest.raises(ValueError, match="window stop must be an integer"):
        TemporalWindow(0, one)  # type: ignore[arg-type]

    windows = (TemporalWindow(0, 1),)
    with pytest.raises(ValueError, match="integer QPU index"):
        static_temporal_partition([zero, 1], windows)  # type: ignore[list-item]
    plan = TemporalPartition(windows, ((zero, 1),))  # type: ignore[arg-type]
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    packets = build_distributable_packets(circuit)
    with pytest.raises(ValueError, match="assignment 0 entry 0 must be an integer"):
        temporal_ebit_cost(packets, plan, 2)
    with pytest.raises(ValueError, match="max_passes must be an integer"):
        optimize_temporal_partition(
            packets, [0, 1], 2, 1, windows, max_passes=one  # type: ignore[arg-type]
        )


def test_windows_must_be_contiguous():
    decomposition = build_distributable_packets(_shifting_neighbourhood(2))
    partition = TemporalPartition(
        windows=(TemporalWindow(0, 4), TemporalWindow(6, 9)),
        assignments=((0,) * 6, (0,) * 6),
    )
    with pytest.raises(ValueError, match="contiguous"):
        temporal_ebit_cost(decomposition, partition, 2)


def test_the_first_window_must_start_at_zero():
    decomposition = build_distributable_packets(_shifting_neighbourhood(2))
    partition = TemporalPartition(
        windows=(TemporalWindow(3, 9),), assignments=((0,) * 6,)
    )
    with pytest.raises(ValueError, match="start at instruction 0"):
        temporal_ebit_cost(decomposition, partition, 2)


@pytest.mark.parametrize(
    "bounds, message",
    [
        ((-1, 4), "start must be non-negative"),
        ((4, 4), "stop must be greater than start"),
        ((5, 2), "stop must be greater than start"),
    ],
)
def test_window_bounds_are_validated(bounds, message):
    with pytest.raises(ValueError, match=message):
        TemporalWindow(*bounds)


def test_assignment_shape_is_validated():
    decomposition = build_distributable_packets(_shifting_neighbourhood(2))
    windows = (TemporalWindow(0, 20),)

    with pytest.raises(ValueError, match="one assignment per window"):
        temporal_ebit_cost(
            decomposition,
            TemporalPartition(windows=windows, assignments=((0,) * 6, (0,) * 6)),
            2,
        )
    with pytest.raises(ValueError, match="the circuit has 6"):
        temporal_ebit_cost(
            decomposition,
            TemporalPartition(windows=windows, assignments=((0, 0, 0),)),
            2,
        )
    with pytest.raises(ValueError, match="outside the valid QPU range"):
        temporal_ebit_cost(
            decomposition,
            TemporalPartition(windows=windows, assignments=((0, 0, 0, 0, 0, 9),)),
            2,
        )


@pytest.mark.parametrize("part", [[0, 0, 0.7, 1, 1, 1], [0, 0, True, 1, 1, 1]])
def test_static_partition_rejects_non_integer_placements(part: object) -> None:
    """``0.7`` and ``True`` are not QPU indices, here or anywhere else.

    They used to be passed through ``int()``, so a fractional placement was
    silently costed as QPU 0 and a boolean as QPU 1.
    """
    decomposition = build_distributable_packets(_shifting_neighbourhood(2))
    windows = split_windows(decomposition, 2)

    with pytest.raises(ValueError, match=r"part\[2\] must be an integer QPU index"):
        static_temporal_partition(cast(Any, part), windows)


def test_static_partition_copies_placements_and_windows_in_one_pass() -> None:
    windows = (TemporalWindow(0, 1), TemporalWindow(1, 2))

    partition = static_temporal_partition(
        cast(Any, iter((0, 1))), cast(Any, iter(windows))
    )

    assert partition == TemporalPartition(windows, ((0, 1), (0, 1)))


def test_static_partition_rejects_negative_qpu_labels() -> None:
    with pytest.raises(ValueError, match=r"part\[1\] must be non-negative"):
        static_temporal_partition([0, -1], (TemporalWindow(0, 1),))


@pytest.mark.parametrize(
    ("windows", "message"),
    [
        ((TemporalWindow(1, 2),), "start at instruction 0"),
        ((TemporalWindow(0, 1), TemporalWindow(2, 3)), "contiguous"),
        ((TemporalWindow(0, 2), TemporalWindow(1, 3)), "contiguous"),
        ((TemporalWindow(0, 1), (1, 2)), "TemporalWindow instances"),
    ],
)
def test_static_partition_rejects_invalid_window_geometry(
    windows: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        static_temporal_partition((0, 1), cast(Any, windows))


@pytest.mark.parametrize(
    "part", ["", b"\x00\x01", bytearray((0, 1)), {0: 0, 1: 0, 2: 1}, {0, 1}, None]
)
def test_static_partition_rejects_unordered_placement_inputs(part: object) -> None:
    with pytest.raises(ValueError, match="part must be a sequence of integer QPU"):
        static_temporal_partition(cast(Any, part), (TemporalWindow(0, 1),))


def test_optimizer_does_not_price_dictionary_keys_as_qpu_assignments() -> None:
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    packets = build_distributable_packets(circuit)
    windows = split_windows(packets, 1)
    by_qubit = {0: 0, 1: 0, 2: 1}

    held = optimize_temporal_partition(
        packets, list(by_qubit.values()), 3, 2, windows, max_passes=0
    )
    assert held.cost.total == 0
    with pytest.raises(ValueError, match="part must be a sequence of integer QPU"):
        optimize_temporal_partition(packets, cast(Any, by_qubit), 3, 2, windows)


@pytest.mark.parametrize(
    "windows", [{TemporalWindow(0, 1): 0}, {TemporalWindow(0, 1)}, None]
)
def test_static_partition_requires_ordered_windows(windows: object) -> None:
    with pytest.raises(ValueError, match="windows must be a sequence"):
        static_temporal_partition([0, 1], cast(Any, windows))


def test_temporal_partition_copies_mutable_window_and_assignment_inputs() -> None:
    windows = [TemporalWindow(0, 1), TemporalWindow(1, 2)]
    assignments = [[0, 1], [0, 1]]
    expected = TemporalPartition(tuple(windows), ((0, 1), (0, 1)))
    partition = TemporalPartition(cast(Any, windows), cast(Any, assignments))

    windows.pop()
    assignments[1][1] = 0
    assignments.pop()

    assert partition == expected
    assert partition.migrations() == ()


def test_temporal_partition_rejects_a_byte_string_assignment_row() -> None:
    with pytest.raises(ValueError, match="assignment 0 must be a sequence"):
        TemporalPartition((TemporalWindow(0, 1),), (cast(Any, b"\x00\x01"),))


def test_optimizer_rejects_an_infeasible_seed():
    decomposition = build_distributable_packets(_shifting_neighbourhood(2))
    windows = split_windows(decomposition, 2)

    with pytest.raises(ValueError, match="more than 2 qubits on QPU 0"):
        optimize_temporal_partition(decomposition, [0, 0, 0, 1, 1, 1], 2, 2, windows)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_qpus": 0}, "n_qpus must be positive"),
        ({"migration_cost": -1}, "migration_cost must be non-negative"),
        ({"migration_cost": 1.5}, "migration_cost must be an integer"),
    ],
)
def test_cost_parameters_are_validated(kwargs, message):
    decomposition = build_distributable_packets(_shifting_neighbourhood(2))
    windows = split_windows(decomposition, 1)
    partition = static_temporal_partition([0, 0, 0, 1, 1, 1], windows)

    call = {"n_qpus": 2}
    call.update(kwargs)
    n_qpus = call.pop("n_qpus")
    with pytest.raises(ValueError, match=message):
        temporal_ebit_cost(decomposition, partition, n_qpus, **call)


def test_result_reduction_is_zero_when_nothing_is_cut():
    qc = QuantumCircuit(4)
    qc.cz(0, 1)
    qc.cz(2, 3)
    decomposition = build_distributable_packets(qc)
    windows = split_windows(decomposition, 2)

    result = optimize_temporal_partition(
        decomposition, [0, 0, 1, 1], 2, 2, windows, seed=0
    )
    assert result.static_cost == 0
    assert result.cost.total == 0
    assert result.reduction == 0.0
    assert result.saved == 0
    assert result.passes == 0


def test_zero_stationary_cost_skips_the_temporal_search() -> None:
    circuit = QuantumCircuit(4)
    circuit.cx(0, 1)
    circuit.cx(2, 3)
    packets = build_distributable_packets(circuit)
    part = [0, 1, 0, 1]

    stationary = optimize_temporal_partition(
        packets, part, 2, 2, split_windows(packets, 1), seed=0
    )
    temporal = optimize_temporal_partition(
        packets, part, 2, 2, split_windows(packets, 2), seed=0
    )

    assert temporal.passes == stationary.passes == 1
    assert temporal.partition.assignments == stationary.partition.assignments * 2
    assert temporal.stationary_cost == temporal.cost.total == 0
    assert temporal.cost == temporal_ebit_cost(packets, temporal.partition, 2)


def test_zero_temporal_cost_ends_the_sweep_with_free_migration() -> None:
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cx(0, 2)
    packets = build_distributable_packets(circuit)
    windows = split_windows(packets, 2)

    result = optimize_temporal_partition(
        packets, [0, 0, 1], 2, 2, windows, migration_cost=0, max_passes=8, seed=0
    )

    assert result.static_cost == result.stationary_cost == 1
    assert result.cost.total == 0
    assert result.cost.moves == 1
    assert result.passes == 2
    assert result.cost == temporal_ebit_cost(
        packets, result.partition, 2, migration_cost=0
    )


def test_a_bad_first_window_is_reported_as_a_value_error() -> None:
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    packets = build_distributable_packets(qc)
    for windows in (((0, 1),), (TemporalWindow(0, 1), (1, 2))):
        partition = TemporalPartition(
            windows=cast(Any, windows), assignments=((0, 1),) * len(windows)
        )
        with pytest.raises(ValueError, match="TemporalWindow instances"):
            temporal_ebit_cost(packets, partition, 2)


def test_a_root_teleported_away_and_back_starts_a_new_epoch() -> None:
    """Moving the root restarts its copies, whether or not it comes back."""
    qc = QuantumCircuit(3)
    qc.cx(0, 1)  # packet rooted at 0, window 0
    qc.cx(2, 1)  # window 1
    qc.cx(0, 1)  # same packet, window 2
    packets = build_distributable_packets(qc)
    windows = (TemporalWindow(0, 1), TemporalWindow(1, 2), TemporalWindow(2, 3))

    def packet_ebits(*assignments: tuple[int, ...]) -> int:
        partition = TemporalPartition(windows=windows, assignments=assignments)
        return temporal_ebit_cost(packets, partition, 3).packet_ebits

    assert packet_ebits((0, 2, 2), (0, 2, 2), (0, 2, 2)) == 1
    assert packet_ebits((0, 2, 2), (1, 2, 2), (1, 2, 2)) == 2
    assert packet_ebits((0, 2, 2), (1, 2, 2), (0, 2, 2)) == 2


def test_a_plan_without_moves_reports_no_migration_saving() -> None:
    """A short phase-one budget must not turn re-placement into "migration".

    With ``max_passes=1`` the stationary phase stops early, and the temporal
    phase keeps improving the static placement through its whole-circuit
    interval. With migration priced out the plan moves nothing, so all of
    that is re-placement.
    """
    from qiskit import transpile

    from quport.pipeline import random_benchmark_circuit

    qc = transpile(
        random_benchmark_circuit(7, 10, 6),
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0,
        seed_transpiler=6,
    )
    packets = build_distributable_packets(qc)
    held = optimize_temporal_partition(
        packets,
        [qubit % 2 for qubit in range(7)],
        2,
        4,
        split_windows(packets, 3),
        migration_cost=10_000,
        max_passes=1,
        seed=6,
    )

    assert held.cost.moves == 0
    assert held.cost.total == held.stationary_cost
    assert held.migration_saved == 0
    assert held.migration_reduction == 0.0


def test_a_single_qpu_fit_cannot_need_temporal_migration() -> None:
    circuit = QuantumCircuit(4)
    for _ in range(4):
        circuit.swap(0, 1)
        circuit.swap(2, 3)
    for _ in range(3):
        circuit.swap(1, 2)
    for _ in range(4):
        circuit.swap(0, 1)
        circuit.swap(2, 3)
    packets = build_distributable_packets(circuit)
    windows = (TemporalWindow(0, 8), TemporalWindow(8, 11), TemporalWindow(11, 19))

    seed = optimize_temporal_partition(
        packets, [0, 0, 1, 1], 2, 4, windows, max_passes=0, seed=0
    )
    optimized = optimize_temporal_partition(
        packets, [0, 0, 1, 1], 2, 4, windows, seed=0
    )

    assert seed.cost.total == optimized.static_cost == 6
    assert optimized.cost.total == optimized.stationary_cost == 0
    assert optimized.migration_saved == optimized.cost.moves == 0
    assert temporal_ebit_cost(packets, optimized.partition, 2) == optimized.cost


def test_a_zero_search_budget_scores_a_static_placement_with_sparse_qpus() -> None:
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.swap(1, 2)
    circuit.cx(0, 1)
    packets = build_distributable_packets(circuit)
    windows = split_windows(packets, 3)
    n_qpus = 10**100
    part = [n_qpus - 1, 0, n_qpus - 2]
    held = static_temporal_partition(part, windows)

    result = optimize_temporal_partition(
        packets, part, n_qpus, 1, windows, max_passes=0, seed=0
    )

    assert result.partition == held
    assert result.cost == temporal_ebit_cost(packets, held, n_qpus)
    assert result.cost.total == result.static_cost == result.stationary_cost == 3
    assert result.passes == 0


def test_refinement_keeps_sparse_qpu_labels_in_the_result() -> None:
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.swap(1, 2)
    circuit.cx(0, 1)
    packets = build_distributable_packets(circuit)
    windows = split_windows(packets, 3)
    n_qpus = 10**100
    part = [n_qpus - 1, 0, n_qpus - 2]

    result = optimize_temporal_partition(packets, part, n_qpus, 2, windows, seed=0)

    assert result.static_cost == 3
    assert result.stationary_cost == result.cost.total == 1
    assert result.partition == static_temporal_partition(
        [0, n_qpus - 2, n_qpus - 2], windows
    )
    assert result.cost == temporal_ebit_cost(packets, result.partition, n_qpus)


def test_a_plan_never_loses_to_a_window_assignment_it_contains() -> None:
    """Phase two re-places qubits too; its windows are stationary placements.

    Here window 0's assignment held for the whole circuit costs 7 with no
    migration, while the time-varying plan cost 7 with three moves and the
    single-window search stopped at 9 -- so the plan claimed two pairs saved
    by migration that a plain re-placement it had found already saved.
    """
    qc = QuantumCircuit(8)
    qc.swap(6, 3)
    qc.cx(2, 7)
    qc.cz(6, 1)
    qc.cz(4, 0)
    qc.swap(4, 5)
    qc.cx(4, 6)
    qc.swap(3, 4)
    qc.cx(5, 2)
    qc.swap(7, 6)
    qc.h(0)
    qc.cx(0, 4)
    qc.cx(1, 3)
    qc.cx(0, 5)
    qc.cx(0, 1)
    packets = build_distributable_packets(qc)
    windows = split_windows(packets, 2)

    plan = optimize_temporal_partition(
        packets, [2, 0, 2, 0, 0, 1, 1, 2], 3, 3, windows, migration_cost=1, seed=311
    )

    held = [
        temporal_ebit_cost(
            packets, static_temporal_partition(assignment, windows), 3
        ).total
        for assignment in plan.partition.assignments
    ]
    assert plan.stationary_cost <= min(held)
    assert plan.cost.total <= plan.stationary_cost
    assert (plan.cost.moves, plan.migration_saved) == (0, 0)
    assert plan.cost.total == 7


def test_temporal_search_keeps_the_stationary_cost_of_an_intermediate_plan() -> None:
    qc = QuantumCircuit(7)
    qc.swap(1, 2)
    qc.swap(5, 6)
    qc.cx(1, 3)
    qc.swap(0, 3)
    qc.swap(6, 3)
    qc.cz(6, 2)
    qc.swap(1, 2)
    qc.cz(0, 1)
    qc.cz(6, 1)
    qc.swap(3, 2)
    qc.cz(5, 0)
    qc.cx(4, 5)
    packets = build_distributable_packets(qc)
    windows = split_windows(packets, 3)

    plan = optimize_temporal_partition(
        packets,
        [q % 2 for q in range(7)],
        2,
        6,
        windows,
        migration_cost=0,
        max_passes=2,
        seed=916,
    )

    assert plan.stationary_cost == plan.cost.total == 1
    assert plan.cost.moves == plan.migration_saved == 0
    assert temporal_ebit_cost(packets, plan.partition, 2) == plan.cost


def test_zero_cost_held_window_ends_the_temporal_search() -> None:
    circuit = QuantumCircuit(8)
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    bridges = [(0, 2), (1, 3), (4, 6), (5, 7)]
    windows = []
    for edges in (pairs, bridges, pairs, bridges):
        start = len(circuit)
        for root, partner in edges * 3:
            circuit.cx(root, partner)
            circuit.h(root)
        windows.append(TemporalWindow(start, len(circuit)))
    packets = build_distributable_packets(circuit)

    # Full QPUs trap the seed in a stationary local optimum. During the first
    # temporal sweep, holding the improved second window costs nothing even
    # though the moving plan still pays for migrations and other windows.
    result = optimize_temporal_partition(
        packets, [0, 0, 1, 1, 0, 0, 1, 1], 2, 4, windows, seed=6
    )

    assert result.static_cost == 24
    assert result.stationary_cost == result.cost.total == result.cost.moves == 0
    assert result.partition.assignments == ((0, 0, 0, 0, 1, 1, 1, 1),) * 4
    assert result.passes == 2
    assert result.cost == temporal_ebit_cost(packets, result.partition, 2)


@pytest.mark.parametrize("seed", range(12))
def test_a_moving_plan_is_strictly_cheaper_than_each_placement_it_contains(
    seed: int,
) -> None:
    from qiskit import transpile

    from quport.pipeline import random_benchmark_circuit

    rng = random.Random(seed)
    n = rng.randint(5, 9)
    qc = transpile(
        random_benchmark_circuit(n, rng.randint(6, 14), seed),
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0,
        seed_transpiler=0,
    )
    packets = build_distributable_packets(qc)
    part = [qubit % 3 for qubit in range(n)]
    windows = split_windows(packets, rng.randint(2, 4))
    plan = optimize_temporal_partition(
        packets,
        part,
        3,
        -(-n // 3),
        windows,
        max_passes=rng.choice([1, 2, 8]),
        seed=seed,
    )

    for assignment in set(plan.partition.assignments):
        held = temporal_ebit_cost(
            packets, static_temporal_partition(assignment, windows), 3
        ).total
        assert plan.stationary_cost <= held
        if plan.cost.moves:
            assert plan.cost.total < held


def test_optimize_temporal_partition_validates_its_seed() -> None:
    """random.Random refused a NumPy integer and took True as 1."""
    import numpy as np

    qc = QuantumCircuit(4)
    qc.cx(0, 2)
    qc.cx(1, 3)
    qc.cx(0, 3)
    qc.cx(1, 2)
    packets = build_distributable_packets(qc)
    windows = split_windows(packets, 2)

    numpy_seeded = optimize_temporal_partition(
        packets, [0, 0, 1, 1], 2, 2, windows, seed=np.int64(3)  # type: ignore[arg-type]
    )
    assert numpy_seeded == optimize_temporal_partition(
        packets, [0, 0, 1, 1], 2, 2, windows, seed=3
    )
    for bad in (True, np.bool_(False), 1.5, "3"):
        with pytest.raises(ValueError, match="seed must be an integer"):
            optimize_temporal_partition(
                packets, [0, 0, 1, 1], 2, 2, windows, seed=bad  # type: ignore[arg-type]
            )
