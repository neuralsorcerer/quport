# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from decimal import Decimal
from fractions import Fraction
from typing import Any, SupportsIndex

import numpy as np
import pytest

pytest.importorskip("qiskit")

from qiskit import QuantumCircuit

from quport.interaction import (
    WeightValue,
    cut_weight,
    degree,
    extract_temporal_twoq_weights,
    extract_twoq_weights,
    validate_temporal_decay,
)


class OverflowFloat:
    def __float__(self) -> float:
        raise OverflowError("boom")


class BadFloat:
    def __float__(self) -> float:
        raise ValueError("boom")


class DualProtocolWeight:
    def __init__(self, floating: float, index: int | None) -> None:
        self.floating = floating
        self.index = index

    def __float__(self) -> float:
        return self.floating

    def __index__(self) -> int:
        if self.index is None:
            raise TypeError("this value has no integer representation")
        return self.index


@pytest.mark.parametrize("value", [np.timedelta64(2, "ns"), np.datetime64(2, "ns")])
def test_cut_weight_rejects_numpy_time_values(value: object) -> None:
    with pytest.raises(ValueError, match="weights must be numeric"):
        cut_weight({(0, 1): value}, [0, 1])  # type: ignore[dict-item]


@pytest.mark.parametrize("dtype", [np.int64, object])
def test_cut_weight_preserves_integer_precision_in_scalar_arrays(dtype: type) -> None:
    weight = np.array(2**53 + 1, dtype=dtype)

    assert cut_weight({(0, 1): weight, (0, 2): 1}, [0, 1, 1]) == 2**53 + 2


def test_extract_twoq_weights_counts_undirected_edges_and_ignores_non_2q_ops() -> None:
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(2, 0)
    qc.cz(0, 2)
    qc.ccx(0, 1, 2)
    qc.swap(1, 2)
    qc.measure_all()

    assert extract_twoq_weights(qc) == {(0, 2): 2, (1, 2): 1}


def test_extract_temporal_twoq_weights_applies_decay_only_to_2q_sequence() -> None:
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.cx(0, 1)
    qc.h(2)
    qc.cz(1, 2)
    qc.swap(2, 0)

    weights = extract_temporal_twoq_weights(qc, decay=0.5)

    assert weights == {(0, 1): 1.0, (1, 2): 0.5, (0, 2): 0.25}


def test_extract_twoq_weights_ignores_two_qubit_barrier_directives() -> None:
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.barrier(0, 2)
    qc.barrier(1, 2)

    assert extract_twoq_weights(qc) == {(0, 1): 1}


def test_extract_temporal_twoq_weights_ignores_two_qubit_barrier_directives() -> None:
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.barrier(0, 2)
    qc.cz(1, 2)

    # The barrier neither contributes weight nor advances the decay clock.
    assert extract_temporal_twoq_weights(qc, decay=0.5) == {
        (0, 1): 1.0,
        (1, 2): 0.5,
    }


def test_degree_and_cut_weight_accept_integral_and_float_like_valid_values() -> None:
    weights = {
        (0, 1): Decimal("1.25"),
        (1, 3): Decimal("1.5"),
    }

    assert degree(weights, 4) == [1.25, 2.75, 0.0, 1.5]
    assert cut_weight(weights, [0, 0, 1, 1]) == 1.5


def test_degree_preserves_small_weights_regardless_of_edge_order() -> None:
    edges = [((0, 1), 1e16), ((0, 2), 1.0), ((0, 3), 1.0)]
    expected = [1e16 + 2.0, 1e16, 1.0, 1.0]

    assert degree(dict(edges), 4) == expected
    assert degree(dict(reversed(edges)), 4) == expected


@pytest.mark.parametrize("integer", [int, np.int64])
def test_cut_and_degree_round_integral_weights_after_summing(
    integer: Callable[[int], SupportsIndex],
) -> None:
    large = 2**53
    weights: dict[tuple[int, int], WeightValue] = {
        (0, 1): integer(large + 1),
        (0, 2): 1.0,
    }

    assert degree(weights, 3) == [float(large + 2), float(large), 1.0]
    assert cut_weight(weights, [0, 1, 1]) == float(large + 2)


def test_exact_integer_protocol_preserves_weight_and_partition_optimum() -> None:
    from quport.exact import optimal_partition, partition_gap

    largest_exact = 2**53
    heavier = DualProtocolWeight(float(largest_exact + 1), largest_exact + 1)
    two_edges = {(0, 1): heavier, (0, 2): 1}
    assert cut_weight(two_edges, [0, 1, 1]) == float(largest_exact + 2)

    triangle = {(0, 1): largest_exact, (0, 2): heavier, (1, 2): largest_exact}
    result = optimal_partition(3, 2, 2, weights=triangle)

    assert result.proved_optimal
    assert result.part[0] == result.part[2]
    assert partition_gap([0, 0, 1], 2, 2, weights=triangle).absolute == 1.0


@pytest.mark.parametrize("index", [None, 2**54, 10**400])
def test_weight_preserves_float_when_its_index_is_unavailable_or_inconsistent(
    index: int | None,
) -> None:
    floating = float(2**53 + 4)

    weight = DualProtocolWeight(floating, index)

    assert cut_weight({(0, 1): weight}, [0, 1]) == floating


@pytest.mark.parametrize(
    ("weights", "n", "match"),
    [
        ([], 2, "weights must be a mapping"),
        ({(0, 2): 1.0}, 2, "out-of-range"),
        ({(-1, 1): 1.0}, 2, "out-of-range"),
        ({(0, 1): -1.0}, 2, "non-negative"),
        ({(0, 1): math.inf}, 2, "finite"),
        ({(0, 1): math.nan}, 2, "finite"),
        ({(0, 1): True}, 2, "not booleans"),
        ({(0, 1): object()}, 2, "numeric"),
        ({(0, 1): OverflowFloat()}, 2, "numeric"),
        ({("0", 1): 1.0}, 2, "integer logical indices"),
        ({(False, 1): 1.0}, 2, "integer logical indices"),
        ({(0, 1, 2): 1.0}, 3, "2-tuples"),
        ({"bad": 1.0}, 3, "2-tuples"),
    ],
)
def test_degree_rejects_invalid_weight_graphs(
    weights: Mapping[tuple[Any, ...], object], n: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        degree(weights, n)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("n", "match"),
    [
        (-1, "n must be non-negative"),
        (True, "n must be a non-negative integer"),
        (1.5, "n must be a non-negative integer"),
    ],
)
def test_degree_rejects_invalid_node_count(n: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        degree({}, n)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("part", "match"),
    [
        ((0, 1), "part must be a list"),
        ([0, True], r"part\[1\] must be an integer"),
        ([0, 1.5], r"part\[1\] must be an integer"),
        ([0, -1], r"part\[1\] must be non-negative"),
    ],
)
def test_cut_weight_rejects_invalid_partitions(part: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        cut_weight({(0, 1): 1.0}, part)  # type: ignore[arg-type]


def test_cut_weight_validates_weight_indices_against_partition_length() -> None:
    with pytest.raises(ValueError, match="out-of-range"):
        cut_weight({(0, 2): 1.0}, [0, 1])


def test_degree_and_cut_weight_ignore_zero_and_self_loop_edges() -> None:
    weights = {(0, 0): 10.0, (0, 1): 0.0, (1, 2): 2.5}

    assert degree(weights, 3) == [0.0, 2.5, 2.5]
    assert cut_weight(weights, [0, 0, 1]) == 2.5


def test_degree_and_cut_weight_handle_empty_inputs() -> None:
    assert degree({}, 0) == []
    assert cut_weight({}, []) == 0.0


@pytest.mark.parametrize(
    "weight", [Decimal(2**53 + 1), Fraction(2**53 + 1), str(2**53 + 1)]
)
def test_integer_weight_is_exact_across_scalar_types(
    weight: Decimal | Fraction | str,
) -> None:
    integer = 2**53 + 1
    weights = {(0, 1): weight, (0, 2): 1}

    assert cut_weight(weights, [0, 1, 1]) == float(integer + 1)
    assert degree(weights, 3)[0] == float(integer + 1)


@pytest.mark.parametrize(
    ("decay", "match"),
    [
        (True, "numeric, not boolean"),
        (0.0, r"within \(0, 1\]"),
        (-0.1, r"within \(0, 1\]"),
        (1.01, r"within \(0, 1\]"),
        (Decimal("1.00000000000000000001"), r"within \(0, 1\]"),
        (Fraction(2**60 + 1, 2**60), r"within \(0, 1\]"),
        ("1.00000000000000000001", r"within \(0, 1\]"),
        (math.nan, "finite"),
        (math.inf, "finite"),
        (object(), "numeric"),
        (BadFloat(), "numeric"),
        (OverflowFloat(), "numeric"),
        (np.timedelta64(1, "ns"), "numeric"),
        (np.datetime64(1, "ns"), "numeric"),
    ],
)
def test_validate_temporal_decay_rejects_invalid_values(
    decay: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        validate_temporal_decay(decay, label="temporal_decay")


@pytest.mark.parametrize(
    "decay", [1, 1.0, "0.5", Decimal("0.25"), Fraction(2**60 - 1, 2**60)]
)
def test_validate_temporal_decay_accepts_valid_values(decay: object) -> None:
    assert 0.0 < validate_temporal_decay(decay) <= 1.0


def test_cut_weight_rejects_non_integer_logical_indices() -> None:
    """Weight keys index the partition list, so a float index is a caller error.

    Silently coercing it would score an edge against the wrong qubit.
    """
    from quport.interaction import cut_weight

    with pytest.raises(ValueError, match="integer logical indices"):
        cut_weight({(0.5, 1): 1.0}, [0, 1])

    with pytest.raises(ValueError, match="integer logical indices"):
        cut_weight({(0, "1"): 1.0}, [0, 1])

    assert cut_weight({(0, 1): 1.0}, [0, 1]) == 1.0


def test_temporal_weights_converge_to_the_documented_geometric_total() -> None:
    """README quantifies how much of a circuit the decay actually looks at.

    It states the total weight converges to 1/(1-gamma) -- 50 for the default
    gamma=0.98 -- with 99% of it inside the first ~228 two-qubit operations.
    That is the argument for why the partitioner is driven by a prefix, so it
    should fail loudly if the weighting scheme changes.
    """
    from qiskit import QuantumCircuit

    from quport.interaction import extract_temporal_twoq_weights

    gamma = 0.98
    assert 1.0 / (1.0 - gamma) == pytest.approx(50.0)

    def weight_after(n_ops: int) -> float:
        circuit = QuantumCircuit(2)
        for _ in range(n_ops):
            circuit.cx(0, 1)
        return extract_temporal_twoq_weights(circuit, decay=gamma)[(0, 1)]

    # 228 is the first count reaching 99% of the limit; 227 falls just short
    assert weight_after(228) >= 0.99 * 50.0
    assert weight_after(227) < 0.99 * 50.0

    # and the total is bounded by the limit no matter how long the circuit runs
    assert weight_after(2000) < 50.0
    assert weight_after(2000) == pytest.approx(50.0, rel=1e-12)


def test_temporal_extraction_does_not_round_a_decayed_edge_back_to_uniform() -> None:
    from math import nextafter

    circuit = QuantumCircuit(2)
    for _ in range(3):
        circuit.cx(0, 1)

    weights = extract_temporal_twoq_weights(circuit, decay=nextafter(1.0, 0.0))

    assert weights == {(0, 1): nextafter(3.0, 0.0)}
    assert extract_temporal_twoq_weights(circuit, decay=1.0) == {(0, 1): 3.0}


def test_temporal_weight_sums_keep_a_preferred_partition_at_one_ulp() -> None:
    from fractions import Fraction
    from math import inf, nextafter

    from quport import MultiQPUConfig, compile_distributed

    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.cx(1, 2)
    decay = float.fromhex("0x1.3c6ef372fe950p-1")
    exact_decay = Fraction(decay)
    assert float(exact_decay + exact_decay**2) == nextafter(1.0, inf)
    config = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        optimization_level=0,
    )

    result = compile_distributed(
        circuit, config, strategy="tpccap", temporal_decay=decay, seed=0
    )

    first, second, third = result.partition
    assert first != second == third
    assert result.partition_cut == 1.0
    assert result.ebits.cut_gates == 1


def test_temporal_weight_underflows_to_zero_at_the_documented_step() -> None:
    """README names the exact step where gamma**t stops being representable.

    A single later contribution may round to zero and drop out of the graph.
    """
    from qiskit import QuantumCircuit

    from quport.interaction import extract_temporal_twoq_weights

    gamma = 0.98
    assert gamma**36_882 > 0.0
    assert gamma**36_883 == 0.0

    # the behavioural consequence, with a decay that underflows immediately
    tiny = 1e-200
    assert tiny**2 == 0.0

    circuit = QuantumCircuit(4)
    circuit.cx(0, 1)
    circuit.cx(0, 1)
    circuit.cx(2, 3)  # third two-qubit op: gamma**2 has already underflowed

    weights = extract_temporal_twoq_weights(circuit, decay=tiny)

    assert (2, 3) not in weights  # it was kept as a zero-weight edge
    assert weights[(0, 1)] > 0.0


def test_temporal_weights_round_subnormal_terms_after_combining_by_edge() -> None:
    from math import ulp

    circuit = QuantumCircuit(6)
    for _ in range(1074):
        circuit.cx(0, 1)
    circuit.cx(2, 3)  # One least subnormal.
    circuit.cx(4, 5)  # Half a least subnormal.
    circuit.cx(4, 5)  # A quarter, for a combined representable weight.
    circuit.cx(2, 3)

    assert extract_temporal_twoq_weights(circuit, decay=0.5) == {
        (0, 1): 2.0,
        (2, 3): ulp(0.0),
        (4, 5): ulp(0.0),
    }


def test_temporal_weight_keeps_a_tiny_term_that_breaks_a_rounding_tie() -> None:
    from math import inf, nextafter

    circuit = QuantumCircuit(4)
    for index in range(1201):
        if index in (0, 53, 1200):
            circuit.cx(0, 1)
        else:
            circuit.cx(2, 3)

    # The first two terms make exactly 1 + 2**-53. The third term still
    # controls the rounding direction even though the term rounds to zero.
    assert extract_temporal_twoq_weights(circuit, decay=0.5)[(0, 1)] == nextafter(
        1.0, inf
    )


def test_every_temporal_decay_default_is_the_documented_one() -> None:
    """The README's decay figures are quoted "for the default gamma=0.98".

    That default is written out in four independent places -- the extractor, the
    distributed compiler, the CLI option, and the tpccap_sa branch of the mapping
    pipeline. If one drifts, the documented convergence and underflow figures
    become true for some entry points and false for others, which is exactly the
    kind of inconsistency the decay table in the README warns about.
    """
    import inspect

    from quport.architecture import MultiQPUConfig
    from quport.cli import app
    from quport.compiler import compile_distributed
    from quport.interaction import extract_temporal_twoq_weights
    from quport.pipeline import map_and_transpile, random_benchmark_circuit

    documented = 0.98

    assert (
        inspect.signature(extract_temporal_twoq_weights).parameters["decay"].default
        == documented
    )
    assert (
        inspect.signature(compile_distributed).parameters["temporal_decay"].default
        == documented
    )

    cli_defaults = []
    for command in app.registered_commands:
        callback = command.callback
        assert callback is not None
        parameter = inspect.signature(callback).parameters.get("temporal_decay")
        if parameter is not None:
            option = parameter.default
            cli_defaults.append(getattr(option, "default", option))
    assert cli_defaults, "expected at least one CLI command to expose --temporal-decay"
    assert all(value == documented for value in cli_defaults), cli_defaults

    # the pipeline's tpccap_sa branch hardcodes the same value; pin it by behaviour
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=3,
        comm_qubits_per_qpu=1,
        optimization_level=0,
    )
    # depth 12 / seed 3 is chosen so that even a small drift in the decay changes
    # the partition; a shallower circuit gives the same answer for 0.95 and 0.98
    # and would let the literal move without failing anything.
    circuit = random_benchmark_circuit(n_logical=6, depth=12, seed=3)

    implicit = map_and_transpile(circuit, cfg, seed=3, strategy="tpccap_sa")
    explicit = map_and_transpile(
        circuit, cfg, seed=3, strategy="tpccap_sa", temporal_decay=documented
    )
    nearby = map_and_transpile(
        circuit, cfg, seed=3, strategy="tpccap_sa", temporal_decay=0.95
    )

    assert implicit.partition == explicit.partition
    # guard against the comparison being vacuous
    assert implicit.partition != nearby.partition


def test_interactions_inside_control_flow_count_on_the_qubits_they_touch() -> None:
    """A wide block holding CX gates contributed nothing, and a two-qubit block
    holding none counted as an interaction, so the partitioners split pairs
    that interact inside a box and reported a cut of zero."""
    qc = QuantumCircuit(4, 1)
    with qc.box():
        qc.cx(0, 1)
        qc.cx(1, 2)
    with qc.if_test((qc.clbits[0], 1)) as orelse:
        qc.cx(2, 3)
    with orelse:
        qc.cx(3, 0)
    with qc.for_loop(range(3)):
        qc.cz(1, 3)
    with qc.if_test((qc.clbits[0], 0)):
        qc.x(0)
        qc.barrier(0, 2)

    assert [[qc.find_bit(q).index for q in inst.qubits] for inst in qc.data] == [
        [0, 1, 2],
        [2, 3, 0],
        [1, 3],
        [0, 2],
    ]
    # The gates count, in program order; the blocks themselves do not.
    assert extract_twoq_weights(qc) == {
        (0, 1): 1,
        (1, 2): 1,
        (2, 3): 1,
        (0, 3): 1,
        (1, 3): 1,
    }
    temporal = extract_temporal_twoq_weights(qc, decay=0.5)
    assert temporal == pytest.approx(
        {(0, 1): 1.0, (1, 2): 0.5, (2, 3): 0.25, (0, 3): 0.125, (1, 3): 0.0625}
    )
    assert cut_weight(extract_twoq_weights(qc), [0, 1, 0, 1]) == 4.0
    # Weighing whole blocks, each top-level block also links its first operand
    # to each other one: (0,1) (0,2) | (2,3) (0,2) | (1,3) | (0,2).
    assert extract_twoq_weights(qc, block_operands=True) == {
        (0, 1): 2,
        (0, 2): 3,
        (1, 2): 1,
        (2, 3): 2,
        (0, 3): 1,
        (1, 3): 2,
    }


def test_a_block_spanning_qpus_weighs_what_splitting_it_costs() -> None:
    """A two-qubit condition holding only single-qubit gates weighed nothing,
    yet distributed compilation gathers the whole block on one QPU, so the
    partitioners split it six times over to save one gate elsewhere."""
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    qc = QuantumCircuit(4, 1)
    qc.measure(0, 0)
    for _ in range(6):
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(0)
            qc.x(1)
    qc.cx(0, 2)
    qc.cx(1, 3)

    assert extract_twoq_weights(qc) == {(0, 2): 1, (1, 3): 1}
    assert extract_twoq_weights(qc, block_operands=True) == {
        (0, 1): 6,
        (0, 2): 1,
        (1, 3): 1,
    }
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=1,
        basis_gates=("rz", "sx", "x", "cx", "if_else", "measure"),
    )
    for strategy in ("balanced", "tpccap"):
        result = compile_distributed(qc, cfg, seed=0, strategy=strategy)
        assert result.partition[0] == result.partition[1], strategy
        assert len(result.program.remote_ops) == 1, strategy


def test_weighing_whole_blocks_ties_every_operand_and_skips_empty_ones() -> None:
    """Linking only operands no gate touched left two separate gate groups in
    one block free to split, though the block still runs whole on one QPU; and
    a block on no qubit crashed the anchor lookup."""
    qc = QuantumCircuit(4, 1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.cx(0, 1)
        qc.cx(2, 3)
    with qc.if_test((qc.clbits[0], 0)):
        pass
    with qc.box():
        with qc.if_test((qc.clbits[0], 1)):
            qc.cx(1, 2)

    weights = extract_twoq_weights(qc, block_operands=True)
    first = qc.find_bit(qc.data[0].qubits[0]).index
    for other in range(4):
        if other != first:
            assert weights.get(tuple(sorted((first, other))), 0) >= 1
    # The condition nested in the box adds no link of its own.
    assert weights[(1, 2)] == 2


def test_a_loops_break_is_no_interaction() -> None:
    """``break`` spans the loop's qubits but couples none, as compute_metrics
    has it."""
    qc = QuantumCircuit(2, 1)
    with qc.while_loop((qc.clbits[0], 1)):
        qc.x(0)
        qc.h(1)
        qc.measure(0, 0)
        with qc.if_test((qc.clbits[0], 0)):
            qc.break_loop()

    loop_qubits = [qc.find_bit(q).index for q in qc.data[0].qubits]
    inner = qc.data[0].operation.blocks[0].data[-1]
    assert len(loop_qubits) == 2 and len(inner.qubits) == 2
    # No gate couples the pair; weighing whole blocks, the top-level loop
    # links it once, and neither the condition nested in it nor the break does.
    assert extract_twoq_weights(qc) == {}
    assert extract_twoq_weights(qc, block_operands=True) == {(0, 1): 1}


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
@pytest.mark.parametrize("conditional", [False, True])
def test_interaction_steps_skip_the_tail_after_a_direct_loop_exit(
    jump: str, conditional: bool
) -> None:
    def build(tail: bool) -> QuantumCircuit:
        circuit = QuantumCircuit(4, 1)
        circuit.cx(0, 1)
        with circuit.for_loop(range(2)):
            with (
                circuit.if_test((circuit.clbits[0], True))
                if conditional
                else nullcontext()
            ):
                circuit.cz(0, 2)
                getattr(circuit, jump)()
                if tail:
                    circuit.swap(0, 2)
            if conditional:
                circuit.cx(0, 2)
        circuit.cx(2, 3)
        return circuit

    plain, padded = build(False), build(True)
    assert extract_twoq_weights(plain) == {
        (0, 1): 1,
        (0, 2): 2 if conditional else 1,
        (2, 3): 1,
    }
    for block_operands in (False, True):
        assert extract_twoq_weights(padded, block_operands=block_operands) == (
            extract_twoq_weights(plain, block_operands=block_operands)
        )
        assert extract_temporal_twoq_weights(
            padded, decay=0.5, block_operands=block_operands
        ) == extract_temporal_twoq_weights(
            plain, decay=0.5, block_operands=block_operands
        )


@pytest.mark.parametrize("boxed", [False, True])
@pytest.mark.parametrize("block_operands", [False, True])
@pytest.mark.parametrize("loop_kind", ["for", "while"])
def test_zero_iteration_loops_add_no_interaction_steps(
    boxed: bool, block_operands: bool, loop_kind: str
) -> None:
    from qiskit.circuit.classical import expr

    def weights(
        iterations: int | None,
    ) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], float]]:
        circuit = QuantumCircuit(4)
        circuit.cx(0, 1)
        with circuit.box() if boxed else nullcontext():
            if boxed:
                circuit.cx(0, 2)
            if iterations is not None:
                loop = (
                    circuit.for_loop(range(iterations))
                    if loop_kind == "for"
                    else circuit.while_loop(expr.lift(bool(iterations)))
                )
                with loop:
                    circuit.cz(0, 2)
                    circuit.swap(0, 2)
                    if loop_kind == "while":
                        circuit.break_loop()
        circuit.cx(2, 3)
        return (
            extract_twoq_weights(circuit, block_operands=block_operands),
            extract_temporal_twoq_weights(
                circuit, decay=0.5, block_operands=block_operands
            ),
        )

    absent, empty, live = map(weights, (None, 0, 1))
    loop_weight = 3 if block_operands and not boxed else 2
    assert empty == absent
    assert live[0][(0, 2)] == absent[0].get((0, 2), 0) + loop_weight
    assert live[1][(2, 3)] < absent[1][(2, 3)]


@pytest.mark.parametrize("selector", ["if", "switch"])
@pytest.mark.parametrize("exhaustive", [False, True])
def test_interaction_weights_stop_after_exhaustive_loop_exits(
    selector: str, exhaustive: bool
) -> None:
    circuit = QuantumCircuit(4, 1)
    circuit.cx(0, 1)
    with circuit.for_loop(range(2)):
        circuit.cx(1, 2)
        if selector == "if":
            with circuit.if_test((circuit.clbits[0], True)) as otherwise:
                circuit.break_loop()
            if exhaustive:
                with otherwise:
                    circuit.continue_loop()
        else:
            with circuit.switch(circuit.clbits[0]) as case:
                with case(0):
                    circuit.break_loop()
                if exhaustive:
                    with case(1):
                        circuit.continue_loop()
        circuit.cx(2, 3)

    uniform = {(0, 1): 1, (1, 2): 1}
    temporal = {(0, 1): 1.0, (1, 2): 0.5}
    if not exhaustive:
        uniform[(2, 3)] = 1
        temporal[(2, 3)] = 0.25
    assert extract_twoq_weights(circuit) == uniform
    assert extract_temporal_twoq_weights(circuit, decay=0.5) == temporal


@pytest.mark.parametrize(
    ("value", "weight", "after_loop"),
    [(True, 1, 0.25), (False, 2, 0.125), (None, 3, 0.0625)],
)
def test_interaction_weights_follow_a_literal_boolean_arm(
    value: bool | None, weight: int, after_loop: float
) -> None:
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(4, 1)
    condition = expr.lift(circuit.clbits[0] if value is None else value)
    circuit.cx(0, 1)
    with circuit.for_loop(range(2)):
        with circuit.if_test(condition) as otherwise:
            circuit.cx(0, 2)
            circuit.break_loop()
        with otherwise:
            circuit.cz(0, 2)
        circuit.swap(0, 2)
    circuit.cx(2, 3)

    assert extract_twoq_weights(circuit) == {(0, 1): 1, (0, 2): weight, (2, 3): 1}
    assert extract_temporal_twoq_weights(circuit, decay=0.5)[(2, 3)] == after_loop


@pytest.mark.parametrize("loop_kind", ["for", "while"])
def test_zero_iteration_loop_does_not_change_the_distributed_partition(
    loop_kind: str,
) -> None:
    from qiskit.circuit.classical import expr

    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        basis_gates=("rz", "sx", "x", "cx", "swap", "for_loop", "while_loop"),
        optimization_level=0,
    )
    plain = QuantumCircuit(4)
    plain.cx(0, 1)
    plain.cx(2, 3)
    looped = QuantumCircuit(4)
    looped.cx(0, 1)
    loop = (
        looped.for_loop(range(0))
        if loop_kind == "for"
        else looped.while_loop(expr.lift(False))
    )
    with loop:
        for _ in range(5):
            looped.cx(0, 2)
            looped.swap(1, 3)
    looped.cx(2, 3)

    expected = compile_distributed(plain, cfg, seed=0, strategy="cluster")
    actual = compile_distributed(looped, cfg, seed=0, strategy="cluster")

    assert actual.partition == expected.partition
    assert actual.partition_cut == expected.partition_cut == 0


def test_a_box_of_gates_keeps_its_pairs_together_when_mapped() -> None:
    from quport.config import MultiQPUConfig
    from quport.pipeline import map_and_transpile

    qc = QuantumCircuit(4)
    with qc.box():
        for _ in range(3):
            qc.cx(0, 1)
            qc.cx(2, 3)
    cfg = MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)

    for strategy in ("balanced", "tpccap"):
        result = map_and_transpile(qc, cfg, seed=0, strategy=strategy)
        part = result.partition
        assert part[0] == part[1] and part[2] == part[3], strategy
        # The box itself spans both QPUs whatever the split; no gate in it does.
        assert result.metrics.remote_2q == 0


def test_compile_distributed_takes_an_empty_control_flow_block() -> None:
    """Weighing whole blocks looked up an operand of a block that has none, so
    compile_distributed raised IndexError on an empty condition or box."""
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        pass
    with qc.box():
        pass
    qc.cx(0, 1)
    cfg = MultiQPUConfig(
        n_qpus=2,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=1,
        basis_gates=("rz", "sx", "x", "cx", "if_else", "box", "measure"),
    )

    for strategy in ("balanced", "tpccap"):
        compile_distributed(qc, cfg, seed=0, strategy=strategy)


def test_a_blocks_operand_links_weigh_alike_and_come_before_its_body() -> None:
    """Each link took its own time step, after the block's body, so operands
    of one block weighed less the later they were listed, and less than the
    body, though each costs one teleport made before the body runs."""
    from quport.interaction import extract_temporal_twoq_weights

    qc = QuantumCircuit(4)
    with qc.box():
        qc.cz(0, 1)
        qc.x(2)
        qc.x(3)
    qc.cx(2, 3)

    assert extract_temporal_twoq_weights(qc, 0.5, block_operands=True) == {
        (0, 1): 1.5,
        (0, 2): 1.0,
        (0, 3): 1.0,
        (2, 3): 0.25,
    }
