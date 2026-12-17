# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Callable, Mapping
from math import inf, nan
from sys import float_info
from typing import Any, cast

import pytest
from qiskit import QuantumCircuit

from quport.architecture import MultiQPUArchitecture, QPUBlock
from quport.config import MultiQPUConfig
from quport.layout import (
    build_initial_layout,
    choose_comm_logicals,
    choose_comm_logicals_diverse,
    compute_layout_hints,
)

Chooser = Callable[
    [int, list[int], Mapping[tuple[int, int], float], int, int], set[int]
]


def _arch(
    *,
    n_qpus: int = 2,
    compute: int = 1,
    comm: int = 1,
) -> MultiQPUArchitecture:
    return MultiQPUArchitecture(
        MultiQPUConfig(
            n_qpus=n_qpus,
            compute_qubits_per_qpu=compute,
            comm_qubits_per_qpu=comm,
        )
    )


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
def test_comm_selection_uses_deterministic_ties_and_fills_empty_ports(
    chooser: Chooser,
) -> None:
    assert chooser(4, [0, 0, 1, 1], {}, 2, 1) == {0, 2}


def test_topk_comm_selection_ranks_by_external_weight() -> None:
    comm = choose_comm_logicals(
        4,
        [0, 0, 1, 1],
        {(0, 2): 1.5, (1, 2): 4.0, (1, 3): 2.0},
        2,
        1,
    )

    assert comm == {1, 2}


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
@pytest.mark.parametrize("second_small_edge", [0.0, 1.0])
def test_comm_selection_preserves_small_external_weights(
    chooser: Chooser, second_small_edge: float
) -> None:
    assignments = [0, 0, 1, 1, 1]
    weights = {(0, 2): 1e16, (1, 2): 1e16, (1, 3): 1.0, (1, 4): second_small_edge}

    assert chooser(5, assignments, weights, 2, 1) == {1, 2}
    assert chooser(5, assignments, dict(reversed(weights.items())), 2, 1) == {1, 2}


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
def test_comm_selection_ranks_external_totals_beyond_float_range(
    chooser: Chooser,
) -> None:
    largest = float_info.max
    weights = {
        (0, 2): largest,
        (0, 3): largest,
        (1, 2): largest / 2,
        (1, 3): largest / 2,
    }
    assignments = [0, 0, 1, 1]

    assert chooser(4, assignments, weights, 2, 1) == {0, 2}
    scaled = {edge: weight / 4 for edge, weight in weights.items()}
    assert chooser(4, assignments, scaled, 2, 1) == {0, 2}


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
@pytest.mark.parametrize("numpy_integers", [False, True])
def test_comm_selection_keeps_integral_edge_weights_distinct(
    chooser: Chooser, numpy_integers: bool
) -> None:
    import numpy as np

    integer = np.int64 if numpy_integers else int
    weights = {(integer(0), 2): integer(2**53), (integer(1), 2): integer(2**53 + 1)}
    assert chooser(3, [0, 0, 1], weights, 2, 1) == {1, 2}


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
@pytest.mark.parametrize("unit", ["ns", "s"])
def test_comm_selection_rejects_durations_as_edge_indices(
    chooser: Chooser, unit: str
) -> None:
    import numpy as np

    weights = cast(Any, {(0, np.timedelta64(1, unit)): 1.0})
    with pytest.raises(ValueError, match="weights keys must contain integer"):
        chooser(2, [0, 1], weights, 2, 1)


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
def test_comm_selection_accepts_numpy_integer_geometry_and_placements(
    chooser: Chooser,
) -> None:
    import numpy as np

    n = cast(Any, np.uint64(3))
    part = cast(Any, [np.int64(0), np.uint64(0), np.int32(1)])
    n_qpus = cast(Any, np.int64(2))
    slots = cast(Any, np.uint64(1))

    assert chooser(n, part, {(0, 2): 1.0, (1, 2): 2.0}, n_qpus, slots) == {1, 2}


def test_layout_hints_normalize_numpy_integer_placements() -> None:
    import numpy as np

    circuit = QuantumCircuit(3)
    circuit.cx(1, 2)
    arch = _arch(n_qpus=2, compute=2, comm=1)
    part = cast(Any, [np.int64(0), np.uint64(0), np.int32(1)])

    hints = compute_layout_hints(circuit, arch, part)

    assert hints.qpu_of_logical == [0, 0, 1]
    assert all(type(qpu) is int for qpu in hints.qpu_of_logical)
    comm_logicals = cast(Any, {np.int32(1), np.uint64(2)})
    assert hints.initial_layout == build_initial_layout(
        arch, cast(Any, np.int64(3)), part, comm_logicals
    )
    assert hints.comm_logicals == {1, 2}


def test_distributed_layout_uses_communication_ports_for_gathered_box_operands() -> (
    None
):
    from qiskit.circuit import BoxOp

    from quport.compiler import compile_distributed

    arch = _arch(n_qpus=2, compute=1, comm=1)
    circuit = QuantumCircuit(4)
    circuit.x(0)
    body = QuantumCircuit(3)
    body.h(body.qubits)
    circuit.append(BoxOp(body), [1, 2, 3])

    result = compile_distributed(circuit, arch.cfg, strategy="balanced", seed=0)
    qpu = result.partition[0]
    (operand,) = (index for index in (1, 2, 3) if result.partition[index] == qpu)
    physical = result.physical_circuit.layout.initial_index_layout(filter_ancillas=True)

    assert physical[operand] in arch.block_of_qpu(qpu).comm
    assert len(result.routed_remote_ops) == 1


def test_diverse_comm_selection_keeps_traffic_after_cancelling_overlap() -> None:
    assignments = [0, 0, 0, 1, 2]
    weights = {(0, 3): 2.0**54, (1, 3): 2.0**53, (2, 3): 2.0**53, (2, 4): 1.0}

    comm = choose_comm_logicals_diverse(
        5, assignments, weights, 3, 2, diversity_penalty=1.0
    )

    assert comm == {0, 2, 3, 4}


def test_diverse_comm_selection_keeps_large_integer_penalty_exact() -> None:
    assignments = [0, 0, 0, 1, 2]
    penalty = 2**53 + 1
    weights = {(0, 3): 2**54, (1, 3): 1, (1, 4): penalty, (2, 4): 1.5}

    comm = choose_comm_logicals_diverse(
        5, assignments, weights, 3, 2, diversity_penalty=penalty
    )

    assert comm == {0, 2, 3, 4}


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
def test_comm_selection_only_visits_occupied_qpus(chooser: Chooser) -> None:
    n_qpus = 10**400
    assignments = [n_qpus - 1, 0, n_qpus - 1]

    assert chooser(3, assignments, {(1, 2): 1.0}, n_qpus, 1) == {1, 2}


def test_diverse_comm_selection_orders_scores_with_overflowing_penalties() -> None:
    assignments = [0, 0, 0, 1, 1, 1]
    weights = {(0, 3): 1.5e308, (1, 4): 1.15e308, (2, 5): 1e308}

    result = choose_comm_logicals_diverse(
        6, assignments, weights, 2, 2, diversity_penalty=2.0
    )

    assert result == {0, 2, 3, 5}


def test_diverse_comm_selection_compares_idle_qubits_with_negative_scores() -> None:
    assignments = [0, 0, 0, 1]
    weights = {(0, 3): 6.0, (1, 3): 4.0}

    # Qubit 0 covers QPU 1 first. The remaining scores on QPU 0 are -4 and 0.
    assert choose_comm_logicals_diverse(
        4, assignments, weights, 2, 2, diversity_penalty=2.0
    ) == {0, 2, 3}
    assert choose_comm_logicals_diverse(4, assignments, weights, 2, 2) == {0, 1, 3}


def test_diverse_comm_selection_prefers_remote_qpu_coverage() -> None:
    comm = choose_comm_logicals_diverse(
        5,
        [0, 0, 0, 1, 2],
        {
            (0, 3): 10.0,
            (1, 3): 9.0,
            (2, 4): 8.0,
        },
        3,
        2,
    )

    assert {0, 2}.issubset(comm)


def test_build_initial_layout_places_comm_logicals_on_comm_ports() -> None:
    arch = _arch(n_qpus=2, compute=2, comm=1)

    layout = build_initial_layout(arch, 4, [0, 0, 0, 1], {2})

    assert layout == [0, 1, 2, 3]


def test_initial_layout_normalizes_selected_integer_logical_indices() -> None:
    class ScopedLogical(int):
        def __eq__(self, other: object) -> bool:
            return isinstance(other, ScopedLogical) and int(self) == int(other)

        __hash__ = int.__hash__

    arch = _arch(n_qpus=2, compute=2, comm=1)
    selected: set[int] = {ScopedLogical(1), ScopedLogical(2)}

    layout = build_initial_layout(arch, 4, [0, 0, 1, 1], selected)

    assert layout == [0, 2, 5, 3]
    assert layout[1] in arch.block_of_qpu(0).comm
    assert layout[2] in arch.block_of_qpu(1).comm


def test_layout_hints_only_materialize_used_positions_in_sparse_blocks() -> None:
    compute = 10**100
    arch = _arch(n_qpus=5, compute=compute, comm=1)
    qc = QuantumCircuit(4)
    qc.cx(0, 2)

    hints = compute_layout_hints(qc, arch, [0, 4, 4, 0])

    base = 4 * (compute + 1)
    assert hints.comm_logicals == {0, 2}
    assert hints.initial_layout == [compute, base, base + compute, 0]


def test_layout_hints_use_an_architectures_custom_communication_positions() -> None:
    class CustomArchitecture(MultiQPUArchitecture):
        def block_of_qpu(self, qpu_id: int) -> QPUBlock:
            block = super().block_of_qpu(qpu_id)
            return QPUBlock(compute=block.comm, comm=block.compute)

    arch = CustomArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    qc = QuantumCircuit(2)
    qc.cx(0, 1)

    hints = compute_layout_hints(qc, arch, [0, 1])

    assert hints.initial_layout == [0, 2]
    interconnect = arch.build_interconnect_coupling_map()
    assert tuple(hints.initial_layout) in interconnect.get_edges()


@pytest.mark.parametrize("capacity", [3, 2**70 + 3])
@pytest.mark.parametrize("mode", ["topk", "diverse"])
def test_layout_hints_preserve_custom_sparse_block_ranges(
    capacity: int, mode: str
) -> None:
    class CustomRangeArchitecture(MultiQPUArchitecture):
        def _block_ranges(self, qpu_id: int) -> tuple[range, range]:
            compute, comm = super()._block_ranges(qpu_id)
            split = comm.stop if qpu_id == 0 else comm.stop - 2
            return range(compute.start, split), range(split, comm.stop)

    arch = CustomRangeArchitecture(
        MultiQPUConfig(
            n_qpus=2, compute_qubits_per_qpu=capacity - 1, comm_qubits_per_qpu=1
        )
    )
    mapped = QuantumCircuit(5)
    assignments = [0, 0, 1, 1, 1]
    hints = compute_layout_hints(mapped, arch, assignments, comm_mode=mode)
    expected = [0, 1, 2 * capacity - 2, 2 * capacity - 1, capacity]

    assert hints.comm_logicals == {2, 3}
    assert hints.initial_layout == expected
    assert build_initial_layout(arch, 5, assignments, {2, 3}) == expected


def test_custom_layout_returns_builtin_physical_indices() -> None:
    import json

    import numpy as np

    class CustomArchitecture(MultiQPUArchitecture):
        def block_of_qpu(self, qpu_id: int) -> QPUBlock:
            block = super().block_of_qpu(qpu_id)
            return QPUBlock(
                compute=list(map(np.int64, block.compute)),
                comm=list(map(np.uint64, block.comm)),
            )

    arch = CustomArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    assignments = [0, 1]

    hints = compute_layout_hints(qc, arch, assignments)
    initial = build_initial_layout(arch, 2, assignments, {1})
    assert json.loads(json.dumps(hints.initial_layout)) == [1, 3]
    assert json.loads(json.dumps(initial)) == [0, 3]


@pytest.mark.parametrize("owner", [False, 0.0])
def test_custom_layout_rejects_nonintegral_qpu_owners(owner: object) -> None:
    class CustomArchitecture(MultiQPUArchitecture):
        def qpu_of_phys(self, p: int) -> int:
            return cast(Any, owner)

    arch = CustomArchitecture(MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1))

    with pytest.raises(ValueError, match=r"qpu_of_phys\(0\) must be an integer"):
        build_initial_layout(arch, 1, [0], set())
    with pytest.raises(ValueError, match=r"qpu_of_phys\(1\) must be an integer"):
        compute_layout_hints(QuantumCircuit(1), arch, [0])


@pytest.mark.parametrize("mode", ["topk", "diverse"])
@pytest.mark.parametrize("first_qpu_ports", [0, 1])
def test_layout_hints_use_each_custom_blocks_actual_port_count(
    mode: str, first_qpu_ports: int
) -> None:
    queried_qpus = []

    class CustomArchitecture(MultiQPUArchitecture):
        def block_of_qpu(self, qpu_id: int) -> QPUBlock:
            queried_qpus.append(qpu_id)
            block = super().block_of_qpu(qpu_id)
            wires = block.compute + block.comm
            ports = first_qpu_ports if qpu_id == 0 else 3
            split = len(wires) - ports
            return QPUBlock(compute=wires[:split], comm=wires[split:])

    arch = CustomArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=2)
    )
    circuit = QuantumCircuit(7)
    for first, second, count in ((0, 3, 1), (1, 4, 2), (2, 5, 3), (2, 6, 1)):
        for _ in range(count):
            circuit.cx(first, second)
    partition = [0, 0, 0, 1, 1, 1, 1]

    hints = compute_layout_hints(circuit, arch, partition, comm_mode=mode)

    assert queried_qpus == [0, 1]
    assert hints.comm_logicals == ({2, 3, 4, 5} if first_qpu_ports else {3, 4, 5})
    actual = {
        logical
        for logical, physical in enumerate(hints.initial_layout)
        if physical in arch.block_of_qpu(partition[logical]).comm
    }
    assert actual == hints.comm_logicals


@pytest.mark.parametrize(
    ("wires", "message"),
    [
        ([0, 0], "reuses a physical qubit"),
        ([2, 3], "belongs to QPU 1, expected QPU 0"),
        ([0, 4], "physical qubit index out of range"),
    ],
)
def test_custom_layout_rejects_invalid_physical_wires(
    wires: list[int], message: str
) -> None:
    class CustomArchitecture(MultiQPUArchitecture):
        def block_of_qpu(self, qpu_id: int) -> QPUBlock:
            return QPUBlock(compute=wires, comm=[])

    arch = CustomArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )

    with pytest.raises(ValueError, match=message):
        build_initial_layout(arch, 2, [0, 0], set())
    with pytest.raises(ValueError, match=message):
        compute_layout_hints(QuantumCircuit(2), arch, [0, 0])


@pytest.mark.parametrize("physical", [-1, 4])
def test_custom_layout_checks_physical_range_separately_from_owner(
    physical: int,
) -> None:
    class CustomArchitecture(MultiQPUArchitecture):
        def block_of_qpu(self, qpu_id: int) -> QPUBlock:
            return QPUBlock(compute=[physical], comm=[])

        def qpu_of_phys(self, p: int) -> int:
            return 0

    arch = CustomArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )

    with pytest.raises(ValueError, match="physical qubit index out of range"):
        build_initial_layout(arch, 1, [0], set())
    with pytest.raises(ValueError, match="physical qubit index out of range"):
        compute_layout_hints(QuantumCircuit(1), arch, [0])


def test_initial_layout_uses_spare_ports_from_a_sparse_communication_range() -> None:
    arch = _arch(n_qpus=2, compute=1, comm=10**100)
    base = arch.block

    assert build_initial_layout(arch, 3, [1, 1, 1], {2}) == [
        base,
        base + 2,
        base + 1,
    ]


def test_compute_layout_hints_validates_partition_before_indexing() -> None:
    qc = QuantumCircuit(2)
    qc.cx(0, 1)

    with pytest.raises(ValueError, match="outside the valid QPU range"):
        compute_layout_hints(qc, _arch(), [0, 2])


@pytest.mark.parametrize(
    "n_logical,qpu_of_logical,n_qpus,match",
    [
        (True, [0], 2, "n_logical must be an integer"),
        (-1, [], 2, "n_logical must be non-negative"),
        (2, [0], 2, "qpu_of_logical length"),
        (2, (0, 1), 2, "qpu_of_logical must be a list"),
        (2, [0, 2], 2, "outside the valid QPU range"),
        (2, [0, -1], 2, "outside the valid QPU range"),
        (2, [0, True], 2, "must be an integer QPU index"),
        (2, [0, 1.0], 2, "must be an integer QPU index"),
        (2, [0, 1], True, "n_qpus must be an integer"),
        (2, [0, 1], 0, "n_qpus must be positive"),
    ],
)
def test_build_initial_layout_rejects_invalid_partition_assignments(
    n_logical: object,
    qpu_of_logical: object,
    n_qpus: object,
    match: str,
) -> None:
    arch = _arch(n_qpus=2)
    if n_qpus == 0:
        arch = _arch(n_qpus=1)
        object.__setattr__(arch.cfg, "n_qpus", 0)
    elif n_qpus is True:
        arch = _arch(n_qpus=1)
        object.__setattr__(arch.cfg, "n_qpus", True)

    with pytest.raises(ValueError, match=match):
        build_initial_layout(arch, n_logical, qpu_of_logical, set())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "comm_logicals,match",
    [
        ([0], "comm_logicals must be a set"),
        ({2}, "out-of-range logical index"),
        ({-1}, "out-of-range logical index"),
        ({True}, "must contain integer logical indices"),
        ({1.0}, "must contain integer logical indices"),
    ],
)
def test_build_initial_layout_rejects_invalid_comm_logicals(
    comm_logicals: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        build_initial_layout(_arch(), 2, [0, 1], comm_logicals)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
def test_comm_logical_selection_rejects_invalid_partition(chooser: Chooser) -> None:
    with pytest.raises(ValueError, match="outside the valid QPU range"):
        chooser(2, [0, 2], {(0, 1): 1}, 2, 1)


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
@pytest.mark.parametrize(
    "slots,match",
    [
        (True, "comm_slots_per_qpu must be an integer"),
        (-1, "comm_slots_per_qpu must be non-negative"),
        (1.0, "comm_slots_per_qpu must be an integer"),
    ],
)
def test_comm_logical_selection_rejects_invalid_slot_counts(
    chooser: Chooser, slots: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        chooser(2, [0, 1], {(0, 1): 1.0}, 2, slots)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "penalty,match",
    [
        (True, "diversity_penalty must be numeric, not boolean"),
        (object(), "diversity_penalty must be numeric"),
        (-0.1, "diversity_penalty must be non-negative"),
        (nan, "diversity_penalty must be finite"),
        (inf, "diversity_penalty must be finite"),
    ],
)
def test_diverse_comm_selection_rejects_invalid_diversity_penalty(
    penalty: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        choose_comm_logicals_diverse(2, [0, 1], {(0, 1): 1.0}, 2, 1, penalty)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
@pytest.mark.parametrize(
    "weights,match",
    [
        ([], "weights must be a mapping"),
        ({0: 1.0}, "weights keys must be 2-tuples"),
        ({(0, 1, 2): 1.0}, "weights keys must be 2-tuples"),
        ({(0, True): 1.0}, "weights keys must contain integer"),
        ({(0, -1): 1.0}, "out-of-range logical indices"),
        ({(0, 2): 1.0}, "out-of-range logical indices"),
        ({(0, 1): True}, "not booleans"),
        ({(0, 1): object()}, "weights must be numeric"),
        ({(0, 1): 10**400}, "weights must be numeric"),
        ({(0, 1): nan}, "weights must be finite"),
        ({(0, 1): inf}, "weights must be finite"),
        ({(0, 1): -1.0}, "weights must be non-negative"),
    ],
)
def test_comm_selection_rejects_invalid_weights_even_with_zero_slots(
    chooser: Chooser,
    weights: object,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        chooser(2, [0, 1], weights, 2, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "chooser", [choose_comm_logicals, choose_comm_logicals_diverse]
)
def test_comm_selection_ignores_zero_weight_and_self_loop_edges(
    chooser: Chooser,
) -> None:
    comm = chooser(2, [0, 1], {(0, 0): 100.0, (0, 1): 0.0}, 2, 1)

    assert comm == {0, 1}


def test_build_initial_layout_reports_overflow_after_valid_input() -> None:
    # Capacity is compute + comm = 2, so three logicals genuinely overflow QPU 0.
    with pytest.raises(RuntimeError, match="QPU 0 overflow: 3 logicals > 2 qubits"):
        build_initial_layout(_arch(n_qpus=1, compute=1, comm=1), 3, [0, 0, 0], set())


@pytest.mark.parametrize("comm_logicals", [set(), {0}, {0, 1}])
def test_build_initial_layout_spills_into_unused_comm_ports(
    comm_logicals: set[int],
) -> None:
    """A QPU filled to ``capacity_per_qpu()`` must map regardless of comm selection.

    Communication ports count toward per-QPU capacity, so ports the caller did
    not claim for boundary qubits still have to accept ordinary compute
    logicals instead of being reported as an overflow.
    """
    arch = _arch(n_qpus=1, compute=2, comm=2)
    assert arch.cfg.capacity_per_qpu() == 4

    layout = build_initial_layout(arch, 4, [0, 0, 0, 0], comm_logicals)

    assert sorted(layout) == [0, 1, 2, 3]
    comm_phys = set(arch.block_of_qpu(0).comm)
    # Selected comm logicals keep priority on the ports.
    for logical in comm_logicals:
        assert layout[logical] in comm_phys


def test_build_initial_layout_overflow_message_is_independent_of_comm_selection() -> (
    None
):
    arch = _arch(n_qpus=1, compute=1, comm=1)
    messages = set()
    for comm_logicals in (set(), {0}, {0, 1, 2}):
        with pytest.raises(RuntimeError) as excinfo:
            build_initial_layout(arch, 3, [0, 0, 0], comm_logicals)
        messages.add(str(excinfo.value))

    assert messages == {"QPU 0 overflow: 3 logicals > 2 qubits"}


def test_build_initial_layout_accepts_empty_circuit() -> None:
    assert build_initial_layout(_arch(), 0, [], set()) == []


def test_compute_layout_hints_rejects_unknown_comm_mode() -> None:
    with pytest.raises(ValueError, match="comm_mode must be one of"):
        compute_layout_hints(QuantumCircuit(1), _arch(), [0], comm_mode="bad")


def test_compute_layout_hints_returns_consistent_layout_hints() -> None:
    qc = QuantumCircuit(3)
    qc.cx(0, 2)
    qc.cx(1, 2)
    arch = _arch(n_qpus=2, compute=2, comm=1)

    assignments = [0, 0, 1]
    hints = compute_layout_hints(qc, arch, assignments, comm_mode="topk")
    assignments[:] = [1, 1, 0]

    assert hints.qpu_of_logical == [0, 0, 1]
    assert hints.comm_logicals == {0, 2}
    assert hints.initial_layout == [2, 0, 5]


def test_build_initial_layout_requires_a_comm_selection() -> None:
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.layout import build_initial_layout

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1)
    )
    with pytest.raises(ValueError, match="comm_logicals must be a set"):
        build_initial_layout(arch, 2, [0, 1], None)  # type: ignore[arg-type]
