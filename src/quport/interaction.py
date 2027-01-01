# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import SupportsFloat, SupportsIndex, TypeAlias

from qiskit import QuantumCircuit
from qiskit.circuit import BreakLoopOp, ContinueLoopOp, ControlFlowOp, Operation

from quport._qiskit_compat import (
    _is_inactive_control,
    _reachable_control_blocks,
    _scope_until_loop_exit,
)
from quport._validation import (
    _coerce_unitless_float,
    _is_integral_index,
    _precise_unit_endpoint,
    _sum_finite_weights,
    _validate_interaction_weight,
    is_boolean,
    validate_finite_result,
    validate_nonnegative_integral,
)

WeightValue: TypeAlias = SupportsFloat | SupportsIndex | str


def _iter_validated_weights(
    weights: Mapping[tuple[int, int], WeightValue], n: int
) -> Iterator[tuple[int, int, float]]:
    """Yield normalized positive weighted edges with clear public errors."""
    if not isinstance(weights, Mapping):
        raise ValueError("weights must be a mapping of 2-tuples to numeric values")
    n_value = validate_nonnegative_integral(n, label="n")

    for edge, raw_weight in weights.items():
        if not isinstance(edge, tuple) or len(edge) != 2:
            raise ValueError("weights keys must be 2-tuples of logical indices")
        i_raw, j_raw = edge
        if not _is_integral_index(i_raw):
            raise ValueError("weights keys must contain integer logical indices")
        if not _is_integral_index(j_raw):
            raise ValueError("weights keys must contain integer logical indices")
        i = int(i_raw)
        j = int(j_raw)
        if i < 0 or j < 0 or i >= n_value or j >= n_value:
            raise ValueError("weights contain out-of-range logical indices")
        weight = _validate_interaction_weight(raw_weight)
        if i == j or weight == 0.0:
            continue
        yield i, j, weight


def _mapped_operations(
    circuit: QuantumCircuit,
    *,
    skip_directives: bool = False,
    skip_inactive: bool = False,
) -> Iterator[tuple[Operation, tuple[int, ...], bool]]:
    """Visit operations in program order with operands mapped to the root."""

    def scope(
        body: QuantumCircuit, outer: Sequence[int], top: bool
    ) -> Iterator[tuple[Operation, tuple[int, ...], bool]]:
        positions = dict(zip(body.qubits, outer))
        instructions = _scope_until_loop_exit(body) if skip_inactive else body.data
        for inst in instructions:
            operation = inst.operation
            if (skip_directives and getattr(operation, "_directive", False)) or (
                skip_inactive and _is_inactive_control(operation)
            ):
                continue
            yield operation, tuple(positions[qubit] for qubit in inst.qubits), top

    pending = [scope(circuit, range(circuit.num_qubits), True)]
    while pending:
        item = next(pending[-1], None)
        if item is None:
            pending.pop()
            continue
        yield item
        operation, applied, _ = item
        if isinstance(operation, ControlFlowOp):
            blocks = (
                _reachable_control_blocks(operation)
                if skip_inactive
                else operation.blocks
            )
            pending.extend(scope(body, applied, False) for body in reversed(blocks))


def _interaction_steps(
    circuit: QuantumCircuit, *, block_operands: bool
) -> Iterator[tuple[tuple[int, int], ...]]:
    """The two-qubit interactions, in program order, a step at a time.

    Each step is a tuple of sorted index pairs: one two-qubit gate's pair,
    or the links a control-flow operation's operands share (below).

    The gates in a control-flow operation's bodies count on the qubits the
    block applies them to -- once each, in every reachable branch -- as
    :func:`quport.metrics.compute_metrics` counts them, so wrapping gates in a
    ``box`` or a condition does not hide them; the operation itself is no
    interaction. A loop's ``break`` or ``continue`` spans the loop's qubits but
    couples none. Control flow with no reachable body and tails after a
    guaranteed loop exit contribute no steps.

    With ``block_operands``, a top-level control-flow operation also links its
    first operand to each other one: distributed compilation gathers the whole
    operation on its first operand's QPU, teleporting each operand that sits
    elsewhere, so splitting any of them off makes it a remote operation. Those
    teleports all happen before the body runs, and each costs the same, so the
    links are one step, ahead of the body's. A nested operation adds nothing
    more, since it runs wherever its enclosing one is gathered.
    """
    for operation, applied, top in _mapped_operations(circuit, skip_inactive=True):
        if isinstance(operation, ControlFlowOp):
            if block_operands and top and applied:
                first = applied[0]
                links = tuple(
                    (first, other) if first < other else (other, first)
                    for other in dict.fromkeys(applied[1:])
                    if other != first
                )
                if links:
                    yield links
            continue
        if len(applied) != 2:
            continue
        # Compiler directives (e.g. a 2-qubit barrier) are not interactions.
        if getattr(operation, "_directive", False):
            continue
        if isinstance(operation, BreakLoopOp | ContinueLoopOp):
            continue
        i, j = applied
        if i == j:
            continue
        yield ((i, j) if i < j else (j, i),)


def extract_twoq_weights(
    qc: QuantumCircuit, *, block_operands: bool = False
) -> dict[tuple[int, int], int]:
    """Extract a weighted *undirected* interaction graph from a circuit.

    For each 2-qubit instruction acting on logical qubits (i, j), we increment
    weight[(min(i,j), max(i,j))]. Instructions inside control-flow bodies count
    too, once each, in every reachable branch, on the qubits the block applies them
    to. Zero-iteration loops and tails after a guaranteed loop exit contribute no
    weight.
    That is what global routing pays for. With ``block_operands``, a top-level
    control-flow operation also links its first operand to each other one,
    since distributed compilation gathers the whole operation on one QPU;
    ``compile_distributed`` partitions on that.

    This works for random circuits and any circuits with 2Q ops (cx, cz, ecr, rxx, etc.).
    """
    weights: dict[tuple[int, int], int] = defaultdict(int)
    steps = _interaction_steps(qc, block_operands=block_operands)
    for step in steps:
        for edge in step:
            weights[edge] += 1
    return dict(weights)


def _sum_weights(weights: Sequence[float]) -> float:
    """Round a sum of nonnegative edge weights once."""
    try:
        return _sum_finite_weights(weights)
    except OverflowError:
        return math.inf


def degree(weights: Mapping[tuple[int, int], WeightValue], n: int) -> list[float]:
    """Weighted degree of each node.

    Public callers may pass weights assembled outside :func:`extract_twoq_weights`;
    validate them here so malformed graphs fail with deterministic ``ValueError``
    messages instead of accidental ``IndexError``/``TypeError`` exceptions.
    """
    n_value = validate_nonnegative_integral(n, label="n")
    incident: dict[int, list[float]] = defaultdict(list)
    for i, j, weight in _iter_validated_weights(weights, n_value):
        incident[i].append(weight)
        incident[j].append(weight)
    degrees = [0.0] * n_value
    for node, weights_at_node in incident.items():
        degrees[node] = _sum_weights(weights_at_node)
    return degrees


def cut_weight(
    weights: Mapping[tuple[int, int], WeightValue], part: list[int]
) -> float:
    """Total weight of edges crossing partitions."""
    if not isinstance(part, list):
        raise ValueError("part must be a list of integer QPU indices")
    for idx, qpu in enumerate(part):
        if not _is_integral_index(qpu):
            raise ValueError(f"part[{idx}] must be an integer QPU index")
        if int(qpu) < 0:
            raise ValueError(f"part[{idx}] must be non-negative")

    cut = _sum_weights(
        [
            weight
            for i, j, weight in _iter_validated_weights(weights, len(part))
            if int(part[i]) != int(part[j])
        ]
    )
    return validate_finite_result(cut, label="cut weight")


def validate_temporal_decay(decay: object, *, label: str = "decay") -> float:
    """Validate and normalize temporal 2Q-weight decay factors."""
    if is_boolean(decay):
        raise ValueError(f"{label} must be numeric, not boolean")
    try:
        decay_value = _coerce_unitless_float(decay)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be numeric") from None
    if not math.isfinite(decay_value):
        raise ValueError(f"{label} must be finite")
    if decay_value <= 0.0 or _precise_unit_endpoint(decay, decay_value) > 1:
        raise ValueError(f"{label} must be within (0, 1]")
    return decay_value


def _rounded_temporal_weights(
    steps: Iterable[tuple[tuple[int, int], ...]],
    decay: float,
    precision: int,
) -> dict[tuple[int, int], float] | None:
    """Accumulate dyadic bounds and round once wherever they agree."""
    numerator, denominator = decay.as_integer_ratio()
    shift = denominator.bit_length() - 1
    one = 1 << precision
    lower = upper = one
    totals: dict[tuple[int, int], tuple[int, int]] = {}
    for index, step in enumerate(steps):
        if lower == 0 and index % 64 == 0:
            # Bound all remaining terms, including edges absent so far.
            tail = -(-(upper << shift) // (denominator - numerator))
            if not tail / one and all(
                low / one == (high + tail) / one for low, high in totals.values()
            ):
                break
        for edge in step:
            lo, hi = totals.get(edge, (0, 0))
            totals[edge] = lo + lower, hi + upper
        lower = (lower * numerator) >> shift
        upper = (upper * numerator + denominator - 1) >> shift

    weights = {}
    for edge, (low, high) in totals.items():
        rounded = low / one
        if low != high:
            # The first discarded bit makes both bounds strict. Probe just
            # inside them to resolve a bound that is itself a rounding tie.
            # Every binary64 rounding midpoint lies on the integer grid.
            rounded = (2 * low + 1) / (2 * one)
            if rounded != (2 * high - 1) / (2 * one):
                return None
        if rounded:
            weights[edge] = rounded
    return weights


def extract_temporal_twoq_weights(
    qc: QuantumCircuit,
    decay: object = 0.98,
    *,
    block_operands: bool = False,
) -> dict[tuple[int, int], float]:
    """Extract a *time-aware* 2Q interaction graph.

    Motivation
    ----------
    Some DQC compilation work observes that circuits often have non-uniform gate
    patterns across time ("hot" regions). A mapping that reduces remote ops
    early can reduce overall latency and decoherence sensitivity.

    This helper assigns higher weights to earlier 2Q interactions with an
    exponential decay:

        w_t = decay ** t

    where t is a monotonically increasing instruction index over 2Q ops, those
    inside control-flow bodies included, in program order. With
    ``block_operands``, the links a top-level control-flow operation adds share
    one index, ahead of its body's.

    Parameters
    ----------
    decay:
        Exponential decay factor in (0,1]. Values closer to 1 approach the
        uniform weighting of :func:`extract_twoq_weights`.
    block_operands:
        As for :func:`extract_twoq_weights`.

    Returns
    -------
    dict[(i,j)] -> float
        Time-decayed weights rounded to a float after summing each edge's terms.
    """
    decay_value = validate_temporal_decay(decay)

    if decay_value == 1.0:
        uniform = extract_twoq_weights(qc, block_operands=block_operands)
        return {edge: float(count) for edge, count in uniform.items()}

    # Every binary64 rounding midpoint fits in 1075 fractional bits. The
    # extra bits make the integer bounds agree even after many terms.
    precision = 1152
    while True:
        weights = _rounded_temporal_weights(
            _interaction_steps(qc, block_operands=block_operands),
            decay_value,
            precision,
        )
        if weights is not None:
            return weights
        precision *= 2
