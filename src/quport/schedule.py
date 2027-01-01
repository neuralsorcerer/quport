# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import heapq
import math
import operator
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import chain, groupby, pairwise
from numbers import Real
from sys import float_info
from typing import Any, TypeAlias, cast

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import (
    Barrier,
    BoxOp,
    BreakLoopOp,
    CircuitInstruction,
    Clbit,
    ContinueLoopOp,
    ControlFlowOp,
    Delay,
    Duration,
    ForLoopOp,
    IfElseOp,
    Instruction,
    ParameterExpression,
    Store,
    SwitchCaseOp,
    WhileLoopOp,
)
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import SwapGate

from quport._classical import iter_expression_wires
from quport._qiskit_compat import (
    _is_inactive_control,
    _reachable_control_blocks,
    _scope_until_loop_exit,
)
from quport._validation import (
    _coerce_unitless_float,
    _is_integral_index,
    is_boolean,
    validate_nonnegative_finite_float,
)
from quport.aggregation import (
    AggregationPlan,
    RemoteBlock,
    _filter_unroutable_blocks,
    _plan_port_shortfall,
    _require_cat_copy_semantics,
    _require_plan_for,
    aggregate_remote_operations,
)
from quport.architecture import MultiQPUArchitecture, _physical_count
from quport.config import (
    LatencyModel,
    MultiQPUConfig,
    _sum_latency_terms,
    _validate_latency_coefficient,
    validate_epr_success_prob,
)
from quport.entanglement import _is_native_swap, is_directive
from quport.network import UNREACHABLE_DISTANCE, QpuEdge, QpuShortestPaths, path_edges

UNSCHEDULABLE_PENALTY: float = float(UNREACHABLE_DISTANCE)


# Every finite binary64 duration is a whole number of the smallest positive
# subnormal. Keep the clock and resource intervals on that integer grid, so
# even a very late reservation can advance by any positive modeled duration.
_TICKS_PER_UNIT = 1 << 1074


def _time_ticks(value: int | float) -> int:
    numerator, denominator = value.as_integer_ratio()
    return numerator << (_TICKS_PER_UNIT.bit_length() - denominator.bit_length())


def _float_time(
    ticks: int, *, label: str = "schedule makespan", scale: int = 1
) -> float:
    try:
        return ticks / (_TICKS_PER_UNIT * scale)
    except OverflowError:
        raise ValueError(f"{label} must be finite") from None


def _audit_time(ticks: int, *, scale: int = 1) -> float:
    """Round an audit bound, which may exceed any finite report."""
    try:
        return _float_time(ticks, scale=scale)
    except ValueError:
        return math.inf


_PENALTY_TICKS = _time_ticks(UNSCHEDULABLE_PENALTY)


@dataclass(frozen=True)
class ScheduleSummary:
    """A coarse schedule summary (research metric).

    ``steps`` means something different for each estimator that returns this:
    the number of remote synchronisations for :func:`estimate_parallel_makespan`,
    and the number of DAG layers -- with or without remote operations -- for
    :func:`estimate_parallel_makespan_layered`.
    """

    makespan: float
    steps: int
    remote_ops: int


def _validated_bool(value: object, *, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _validated_nonnegative_int(value: object, *, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, not boolean")
    if not _is_integral_index(value):
        raise ValueError(f"{label} must be an integer")
    out = int(value)
    if out < 0:
        raise ValueError(f"{label} must be non-negative")
    return out


@dataclass(frozen=True)
class _ValidatedLatencyValues:
    oneq: int | float
    twoq: int | float
    swap: int | float
    epr_gen: int | float
    classical_rtt: int | float
    remote_gate_overhead: int | float

    def with_rounded_remote_inputs(self) -> _ValidatedLatencyValues:
        """Reproduce remote coefficients used before integer precision was kept."""
        return replace(
            self,
            epr_gen=float(self.epr_gen),
            classical_rtt=float(self.classical_rtt),
            remote_gate_overhead=float(self.remote_gate_overhead),
        )

    def remote_ticks(
        self,
        *,
        hops: int = 1,
        classical_ticks: int | None = None,
        reconfiguration: int | float = 0.0,
        scale: int = 1,
    ) -> int:
        if classical_ticks is None:
            classical_ticks = _time_ticks(self.classical_rtt) * scale
        return classical_ticks + scale * (
            hops * _time_ticks(self.epr_gen)
            + _time_ticks(self.remote_gate_overhead)
            + _time_ticks(reconfiguration)
        )

    def _legacy_remote_cost(
        self,
        *,
        hops: int = 1,
        classical_rtt: float | None = None,
        reconfiguration: float = 0.0,
    ) -> float:
        """Round the hop-scaled EPR term as historical traces did."""
        return _sum_latency_terms(
            hops * float(self.epr_gen),
            float(self.classical_rtt) if classical_rtt is None else classical_rtt,
            float(self.remote_gate_overhead),
            reconfiguration,
            label="schedule makespan",
        )


def _validated_latency_values(
    model: LatencyModel, *, exact_gate_costs: bool
) -> _ValidatedLatencyValues:
    # Persisted topology traces expose rounded per-layer durations that the
    # offline audit needs to sum without access to the circuit or latency model.
    validate_gate = (
        _validate_latency_coefficient
        if exact_gate_costs
        else validate_nonnegative_finite_float
    )
    return _ValidatedLatencyValues(
        oneq=validate_gate(model.oneq, label="oneq"),
        twoq=validate_gate(model.twoq, label="twoq"),
        swap=validate_gate(model.swap, label="swap"),
        epr_gen=_validate_latency_coefficient(model.epr_gen, label="epr_gen"),
        classical_rtt=_validate_latency_coefficient(
            model.classical_rtt, label="classical_rtt"
        ),
        remote_gate_overhead=_validate_latency_coefficient(
            model.remote_gate_overhead, label="remote_gate_overhead"
        ),
    )


def _validate_schedule_inputs(
    arch: MultiQPUArchitecture, model: LatencyModel, *, exact_gate_costs: bool = False
) -> _ValidatedLatencyValues:
    n_qpus = _validated_nonnegative_int(arch.cfg.n_qpus, label="n_qpus")
    if n_qpus == 0:
        raise ValueError("n_qpus must be positive")
    return _validated_latency_values(model, exact_gate_costs=exact_gate_costs)


def _qubit_qpu_indices(
    mapped: QuantumCircuit, arch: MultiQPUArchitecture
) -> tuple[dict[object, int], list[int]]:
    """Build logical-qubit and physical-to-QPU lookup tables with validation."""
    qubits = mapped.qubits
    qindex = {q: i for i, q in enumerate(qubits)}
    phys_to_qpu = [arch._validated_qpu_of_phys(phys) for phys in range(len(qubits))]
    return qindex, phys_to_qpu


def _instruction_qpus(
    qargs: tuple[object, ...] | list[object],
    qindex: dict[object, int],
    phys_to_qpu: list[int],
) -> tuple[int, ...]:
    """Map operation qargs to QPU ids with a small fast-path for 0/1/2 qubits."""
    argc = len(qargs)
    if argc == 0:
        return ()
    if argc == 1:
        return (phys_to_qpu[qindex[qargs[0]]],)
    if argc == 2:
        return (phys_to_qpu[qindex[qargs[0]]], phys_to_qpu[qindex[qargs[1]]])
    return tuple(phys_to_qpu[qindex[q]] for q in qargs)


def _first_remote_partner(qpus: Sequence[int]) -> int | None:
    """Return the first QPU differing from the operation's leading QPU.

    :func:`quport.distributed.split_into_qpus` turns an operation on three or
    more qubits that spans several QPUs into one remote event, between the QPU
    of its first operand and the first operand sitting on a different QPU. The
    layered and topology estimators mirror that choice so that every view of a
    circuit agrees on how many remote events it contains: the split program, the
    remote-op manifest, and all three schedule estimators.

    Returns ``None`` when every operand shares one QPU, i.e. the operation is
    local and costs local two-qubit time.
    """
    first = qpus[0]
    return next((qpu for qpu in qpus[1:] if qpu != first), None)


_DURATION_SI_DIVISORS = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9, "ps": 10**12}
_DURATION_ARITHMETIC = {
    expr.Binary.Op.ADD: operator.add,
    expr.Binary.Op.SUB: operator.sub,
    expr.Binary.Op.MUL: operator.mul,
    expr.Binary.Op.DIV: operator.truediv,
}
_DURATION_COMPARISONS = {
    expr.Binary.Op.EQUAL: operator.eq,
    expr.Binary.Op.NOT_EQUAL: operator.ne,
    expr.Binary.Op.LESS: operator.lt,
    expr.Binary.Op.LESS_EQUAL: operator.le,
    expr.Binary.Op.GREATER: operator.gt,
    expr.Binary.Op.GREATER_EQUAL: operator.ge,
}
_DURATION_BOOLEAN_LOGIC = {
    expr.Binary.Op.BIT_AND: operator.and_,
    expr.Binary.Op.BIT_OR: operator.or_,
    expr.Binary.Op.BIT_XOR: operator.xor,
    expr.Binary.Op.LOGIC_AND: operator.and_,
    expr.Binary.Op.LOGIC_OR: operator.or_,
}
_DURATION_UINT_BITWISE = {
    expr.Binary.Op.BIT_AND: operator.and_,
    expr.Binary.Op.BIT_OR: operator.or_,
    expr.Binary.Op.BIT_XOR: operator.xor,
    expr.Binary.Op.SHIFT_LEFT: operator.lshift,
    expr.Binary.Op.SHIFT_RIGHT: operator.rshift,
}


def _constant_duration_uint(
    node: expr.Expr, *, clock_period: Fraction | None
) -> tuple[int, int | None] | None:
    """Find a valid exact word and any available valid native word."""
    if not isinstance(node.type, types.Uint):
        return None
    value = _constant_duration_value(node, clock_period=clock_period)
    if value is None:
        return None
    exact, rounded, unit = value
    if (
        unit is not None
        or exact.denominator != 1
        or exact < 0
        or exact.numerator.bit_length() > node.type.width
    ):
        return None
    native_word = None
    if (
        rounded is not None
        and rounded >= 0
        and (native := int(rounded)) == rounded
        and native.bit_length() <= node.type.width
    ):
        native_word = native
    return exact.numerator, native_word


def _duration_bitwise_word(
    operation: expr.Binary.Op, left: int, right: int, width: int
) -> int | None:
    if operation is expr.Binary.Op.SHIFT_LEFT:
        bits = left.bit_length()
        if not left:
            return 0
        if bits + right > min(width, max(float_info.max_exp, bits)):
            # Leave overflow and large expansions to Qiskit.
            return None
    result = _DURATION_UINT_BITWISE[operation](left, right)
    return result if result.bit_length() <= width else None


def _constant_duration_bitwise(
    node: expr.Binary | expr.Unary, width: int, *, clock_period: Fraction | None
) -> tuple[int, int | None] | None:
    """Evaluate fixed-width bit operations without materializing huge integers."""
    if isinstance(node, expr.Unary):
        if node.operand.type != node.type:
            return None
        operand = _constant_duration_uint(node.operand, clock_period=clock_period)
        if operand is None:
            return None
        exact_word, native_word = operand
        if any(
            width > max(float_info.max_exp, word.bit_length())
            for word in (exact_word, native_word)
            if word is not None
        ):
            return None
        mask = (1 << width) - 1
        return mask ^ exact_word, None if native_word is None else mask ^ native_word

    if node.left.type != node.type:
        return None
    left = _constant_duration_uint(node.left, clock_period=clock_period)
    right = _constant_duration_uint(node.right, clock_period=clock_period)
    if left is None or right is None:
        return None
    exact = _duration_bitwise_word(node.op, left[0], right[0], width)
    if exact is None:
        return None
    if left[1] is None or right[1] is None:
        # A rounded-zero divisor may leave only the exact operand available.
        return exact, None
    if left[0] == left[1] and right[0] == right[1]:
        return exact, exact
    native = _duration_bitwise_word(node.op, left[1], right[1], width)
    return None if native is None else (exact, native)


class _ExactDurationZeroDivisor(ZeroDivisionError):
    """A duration expression divides by zero even before rounding."""


class _ExactDurationIndexError(ValueError):
    """A duration expression reads a bit outside its exact word width."""


_DurationValue: TypeAlias = tuple[Fraction, int | float | None, str | None]


def _is_proven_duration_zero(value: _DurationValue) -> bool:
    """Require exact zero and agreement from any available native result."""
    return value[0] == 0 and value[1] in (None, 0)


def _short_circuits_duration_logic(
    op: expr.Binary.Op, left: _DurationValue | None
) -> bool:
    """Check for a decisive Boolean value in both arithmetic evaluations."""
    if op is expr.Binary.Op.LOGIC_AND:
        return left == (0, 0, None)
    if op is expr.Binary.Op.LOGIC_OR:
        return left == (1, 1, None)
    return False


def _validate_exact_duration_expression(
    node: expr.Expr, *, clock_period: Fraction | None
) -> None:
    """Diagnose proven zero divisors and invalid bit offsets before native timing."""
    pending = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, expr.Binary):
            if current.left.type.kind is types.Bool and current.op in (
                expr.Binary.Op.LOGIC_AND,
                expr.Binary.Op.LOGIC_OR,
            ):
                try:
                    left = _constant_duration_value(
                        current.left, clock_period=clock_period
                    )
                except (ArithmeticError, ValueError, RecursionError):
                    left = None
                if _short_circuits_duration_logic(current.op, left):
                    pending.append(current.left)
                    continue
            if (
                current.op is expr.Binary.Op.DIV
                and current.left.type.kind is types.Duration
            ):
                try:
                    divisor = _constant_duration_value(
                        current.right, clock_period=clock_period
                    )
                except _ExactDurationZeroDivisor:
                    raise
                except (ArithmeticError, ValueError, RecursionError):
                    divisor = None
                if divisor is not None:
                    zero = divisor[0] == 0
                elif current.right.type.kind is types.Duration:
                    totals = _mixed_duration_clock_totals(current.right)
                    zero = totals is not None and (
                        not any(totals.values())
                        if clock_period is None
                        else totals["dt"] + totals["s"] / clock_period == 0
                    )
                else:
                    zero = False
                if zero:
                    raise _ExactDurationZeroDivisor(
                        "duration expression divides by zero"
                    )
            pending.extend((current.left, current.right))
        elif isinstance(current, expr.Cast | expr.Unary):
            pending.append(current.operand)
        elif isinstance(current, expr.Index):
            target_type = current.target.type
            if isinstance(target_type, types.Uint) and current.type.kind is types.Bool:
                try:
                    index = _constant_duration_uint(
                        current.index, clock_period=clock_period
                    )
                except _ExactDurationZeroDivisor:
                    raise
                except (ArithmeticError, ValueError, RecursionError):
                    index = None
                if index is not None and index[0] >= target_type.width:
                    raise _ExactDurationIndexError(
                        f"an out-of-range bit index for uint[{target_type.width}]"
                    )
            pending.extend((current.target, current.index))


def _constant_duration_value(
    node: expr.Expr,
    *,
    validate: bool = False,
    clock_period: Fraction | None = None,
) -> _DurationValue | None:
    """Evaluate a constant exactly and track its unit and native calculation.

    The native result is unavailable after floating-point overflow or when a
    nonzero exact divisor rounds to zero. Enclosing expressions still track the
    exact arithmetic when their native inputs are unavailable. With a calibrated
    clock period in seconds, both clock units are evaluated in device ticks.
    """
    if validate:
        _validate_exact_duration_expression(node, clock_period=clock_period)
    if isinstance(node, expr.Value):
        value = node.value
        if node.type.kind is types.Bool:
            # Qiskit can store Boolean literals as numeric scalars.
            if not (
                is_boolean(value)
                or _is_integral_index(value)
                or isinstance(value, float)
            ) or value not in (0, 1):
                return None
            bit = int(value)
            return Fraction(bit), bit, None
        if isinstance(value, Duration):
            magnitude, unit = value.value(), value.unit()
            if unit == "dt":
                return Fraction(magnitude), magnitude, unit
            divisor = _DURATION_SI_DIVISORS.get(unit)
            if divisor is None:
                return None
            exact = Fraction(magnitude) / divisor
            rounded = magnitude / divisor
            if clock_period is not None:
                native_ticks = rounded / float(clock_period)
                return (
                    exact / clock_period,
                    native_ticks if math.isfinite(native_ticks) else None,
                    "dt",
                )
            return exact, rounded, "s"
        if _is_integral_index(value):
            literal = int(value)
            # Explicit Float literals can store integer payloads even though
            # arithmetic on their declared type uses binary64.
            native_literal = (
                float(literal) if node.type.kind is types.Float else literal
            )
            return Fraction(literal), native_literal, None
        if isinstance(value, float):
            # Older Qiskit versions preserve binary64 subclasses such as
            # numpy.float64 in their expression values.
            number = float.__float__(value)
            return Fraction(number), number, None
        return None
    if isinstance(node, expr.Cast):
        kind = types.cast_kind(node.operand.type, node.type)
        if kind is types.CastKind.NONE:
            return None
        operand = _constant_duration_value(node.operand, clock_period=clock_period)
        if operand is None:
            return None
        exact, rounded, unit = operand
        if node.type.kind is types.Float:
            # Track binary64 conversion even when the value is lossless.
            # Later Float operations must round as floats, including on booleans.
            try:
                converted = float(rounded) if rounded is not None else None
            except OverflowError:
                converted = None
            return exact, converted, unit
        if kind in {types.CastKind.EQUAL, types.CastKind.LOSSLESS}:
            return operand
        if node.type.kind is types.Bool:
            return (
                Fraction(bool(exact)),
                (int(bool(rounded)) if rounded is not None else None),
                None,
            )
        if isinstance(node.type, types.Uint) and node.operand.type.kind is types.Float:
            # Truncate before testing the range, including fractions that
            # approach zero from below. Track the binary64 path separately.
            truncated = int(exact)
            if truncated < 0 or truncated.bit_length() > node.type.width:
                return None
            rounded_integer = int(rounded) if rounded is not None else None
            if rounded_integer is not None and (
                rounded_integer < 0 or rounded_integer.bit_length() > node.type.width
            ):
                rounded_integer = None
            return Fraction(truncated), rounded_integer, None
        if (
            isinstance(node.type, types.Uint)
            and exact.denominator == 1
            and exact >= 0
            and exact.numerator.bit_length() <= node.type.width
        ):
            # An in-range whole value needs neither truncation nor wrapping.
            if exact == rounded:
                return exact, exact.numerator, None
            if (
                isinstance(node.operand.type, types.Uint)
                and rounded is not None
                and (rounded_integer := int(rounded)) == rounded
                and rounded_integer >= 0
                and rounded_integer.bit_length() <= node.type.width
            ):
                # A previous Float conversion may have rounded the paths
                # differently; preserve both words when narrowing fits both.
                return exact, rounded_integer, None
        return None
    if isinstance(node, expr.Index):
        target_type = node.target.type
        if not isinstance(target_type, types.Uint) or node.type.kind is not types.Bool:
            return None
        words = _constant_duration_uint(node.target, clock_period=clock_period)
        positions = _constant_duration_uint(node.index, clock_period=clock_period)
        if words is None or positions is None or positions[0] >= target_type.width:
            return None
        # A Float cast can round either the word or its index. Extract the
        # corresponding bit when that evaluation has a valid word and offset.
        exact_bit = (words[0] >> positions[0]) & 1
        native_word, native_offset = words[1], positions[1]
        native_bit = (
            (native_word >> native_offset) & 1
            if native_word is not None
            and native_offset is not None
            and native_offset < target_type.width
            else None
        )
        return Fraction(exact_bit), native_bit, None
    if isinstance(node.type, types.Uint) and (
        (isinstance(node, expr.Unary) and node.op is expr.Unary.Op.BIT_NOT)
        or (isinstance(node, expr.Binary) and node.op in _DURATION_UINT_BITWISE)
    ):
        words = _constant_duration_bitwise(
            node, node.type.width, clock_period=clock_period
        )
        return None if words is None else (Fraction(words[0]), words[1], None)
    if isinstance(node, expr.Unary) and node.op.name == "NEGATE":
        operand = _constant_duration_value(node.operand, clock_period=clock_period)
        if operand is not None:
            exact, rounded, unit = operand
            return -exact, -rounded if rounded is not None else None, unit
    if (
        isinstance(node, expr.Unary)
        and node.op in (expr.Unary.Op.LOGIC_NOT, expr.Unary.Op.BIT_NOT)
        and node.type.kind is types.Bool
        and node.operand.type.kind is types.Bool
    ):
        operand = _constant_duration_value(node.operand, clock_period=clock_period)
        if operand is not None:
            exact, rounded, _ = operand
            return (
                Fraction(not exact),
                (int(not rounded) if rounded is not None else None),
                None,
            )
    if not isinstance(node, expr.Binary):
        return None
    arithmetic = _DURATION_ARITHMETIC.get(node.op)
    comparison = logic = None
    if node.type.kind is types.Bool:
        comparison = _DURATION_COMPARISONS.get(node.op)
        if node.left.type.kind is types.Bool and node.right.type.kind is types.Bool:
            logic = _DURATION_BOOLEAN_LOGIC.get(node.op)
    if arithmetic is None and comparison is None and logic is None:
        return None
    left = _constant_duration_value(node.left, clock_period=clock_period)
    if logic is not None and _short_circuits_duration_logic(node.op, left):
        return left
    right = _constant_duration_value(node.right, clock_period=clock_period)
    if left is None or right is None:
        if node.type.kind is not types.Duration:
            return None
        if (
            node.op is expr.Binary.Op.SUB
            and isinstance(node.left, expr.Stretch)
            and node.left == node.right
        ):
            return Fraction(0), 0, None
        if node.op is expr.Binary.Op.MUL:
            numeric_types = {types.Float, types.Uint}
            if (
                isinstance(node.left, expr.Stretch)
                and node.right.type.kind in numeric_types
            ):
                scalar = right
            elif (
                isinstance(node.right, expr.Stretch)
                and node.left.type.kind in numeric_types
            ):
                scalar = left
            else:
                scalar = None
            # A bare stretch represents a finite duration. Other unknown
            # expressions can contain invalid arithmetic such as division by zero.
            if (
                scalar is not None
                and scalar[2] is None
                and _is_proven_duration_zero(scalar)
            ):
                return Fraction(0), scalar[1], None
        return None
    left_exact, left_rounded, left_unit = left
    right_exact, right_rounded, right_unit = right
    if left_unit is not None and right_unit is not None and left_unit != right_unit:
        if (
            node.op is expr.Binary.Op.DIV
            and node.type.kind is types.Float
            and right_exact != 0
            and _is_proven_duration_zero(left)
        ):
            # Converting the clocks cannot change a zero numerator or make
            # an exact nonzero divisor zero. Preserve any native rounding
            # failure in the operands.
            native_zero = 0 if left_rounded is not None and right_rounded else None
            return left_exact, native_zero, None
        if node.type.kind is types.Duration and node.op in (
            expr.Binary.Op.ADD,
            expr.Binary.Op.SUB,
        ):
            # A proven zero needs no clock conversion. Returning the other
            # operand directly also avoids converting integer ticks to float.
            if _is_proven_duration_zero(right):
                return (
                    left_exact,
                    (left_rounded if right_rounded is not None else None),
                    left_unit,
                )
            if _is_proven_duration_zero(left):
                native_right = right_rounded if left_rounded is not None else None
                if node.op is expr.Binary.Op.ADD:
                    return right_exact, native_right, right_unit
                return (
                    -right_exact,
                    (-native_right if native_right is not None else None),
                    right_unit,
                )
        # A positive clock period preserves signs. Mixed-clock comparisons
        # need it only if both operands have the same nonzero sign.
        if comparison is None or any(
            first and second and (first < 0) == (second < 0)
            for first, second in (
                (left_exact, right_exact),
                (left_rounded, right_rounded),
            )
        ):
            return None
    if comparison is not None:
        return (
            Fraction(comparison(left_exact, right_exact)),
            (
                int(comparison(left_rounded, right_rounded))
                if left_rounded is not None and right_rounded is not None
                else None
            ),
            None,
        )
    if logic is not None:
        return (
            Fraction(logic(bool(left_exact), bool(right_exact))),
            (
                int(logic(bool(left_rounded), bool(right_rounded)))
                if left_rounded is not None and right_rounded is not None
                else None
            ),
            None,
        )
    assert arithmetic is not None
    if node.op is expr.Binary.Op.DIV and right_exact == 0:
        raise _ExactDurationZeroDivisor("duration expression divides by zero")
    uint_quotient = isinstance(node.type, types.Uint) and node.op is expr.Binary.Op.DIV
    if uint_quotient and (
        node.left.type != node.type
        or node.right.type != node.type
        or any(
            value.denominator != 1
            or value < 0
            or value.numerator.bit_length() > node.type.width
            for value in (left_exact, right_exact)
        )
    ):
        return None
    if uint_quotient:
        # The quotient truncates in the integer domain. Rounding already
        # incurred by a cast stays in the separately tracked operand values.
        arithmetic = operator.floordiv
        exact = Fraction(left_exact // right_exact)
    else:
        exact = arithmetic(left_exact, right_exact)
    rounded_result: int | float | None = None
    if (
        left_rounded is not None
        and right_rounded is not None
        and (node.op is not expr.Binary.Op.DIV or right_rounded != 0)
    ):
        try:
            rounded_result = arithmetic(left_rounded, right_rounded)
        except OverflowError:
            # Mixed arithmetic can fail while converting a wide Uint to float.
            rounded_result = None
        # Native Uint arithmetic can exceed the binary64 range exactly.
        if isinstance(rounded_result, float):
            if math.isinf(rounded_result):
                rounded_result = None
            elif math.isnan(rounded_result):
                return None
    if isinstance(node.type, types.Uint) and (
        exact.denominator != 1
        or exact < 0
        or exact.numerator.bit_length() > node.type.width
    ):
        # Conservatively leave fixed-width overflow to Qiskit.
        return None
    unit = (left_unit or right_unit) if node.type.kind is types.Duration else None
    return exact, rounded_result, unit


def _mixed_duration_clock_totals(duration: expr.Expr) -> dict[str, Fraction] | None:
    """Sum both clock components of a constant linear duration exactly."""
    totals: dict[str, Fraction] = {}
    pending = [(duration, Fraction(1))]
    try:
        while pending:
            operand, weight = pending.pop()
            if (
                isinstance(operand, expr.Unary)
                and operand.op.name == "NEGATE"
                and operand.type.kind is types.Duration
            ):
                pending.append((operand.operand, -weight))
                continue
            if isinstance(operand, expr.Binary):
                left, right = operand.left, operand.right
                if operand.op is expr.Binary.Op.ADD:
                    pending.extend(((left, weight), (right, weight)))
                    continue
                if operand.op is expr.Binary.Op.SUB:
                    pending.extend(((left, weight), (right, -weight)))
                    continue
                if operand.op in (expr.Binary.Op.MUL, expr.Binary.Op.DIV):
                    if (
                        operand.op is expr.Binary.Op.MUL
                        and right.type.kind is types.Duration
                    ):
                        left, right = right, left
                    if left.type.kind is types.Duration and right.type.kind in (
                        types.Float,
                        types.Uint,
                    ):
                        scalar = _constant_duration_value(right)
                        if scalar is None or scalar[2] is not None:
                            return None
                        factor = scalar[0]
                        if (
                            operand.op is expr.Binary.Op.MUL
                            and not factor
                            and not _is_proven_duration_zero(scalar)
                            and _constant_duration_value(left) is None
                        ):
                            # Native arithmetic may leave unresolved timing.
                            return None
                        scaled = (
                            weight * factor
                            if operand.op is expr.Binary.Op.MUL
                            else weight / factor
                        )
                        # Visit every term even under a proven zero multiplier.
                        pending.append((left, scaled))
                        continue
            value = _constant_duration_value(operand)
            if value is None:
                return None
            exact, _, unit = value
            if unit in ("dt", "s"):
                totals[unit] = totals.get(unit, Fraction()) + weight * exact
            elif not _is_proven_duration_zero(value):
                return None
    except (ArithmeticError, ValueError, RecursionError):
        return None
    return totals if len(totals) == 2 else None


def _duration_on_clock(node: expr.Expr, clock: str) -> expr.Expr:
    """Isolate one clock in a linear duration without regrouping its terms."""
    if node.type.kind is not types.Duration:
        return node
    if isinstance(node, expr.Value) and isinstance(node.value, Duration):
        source = "dt" if node.value.unit() == "dt" else "s"
        if source != clock:
            zero = Duration.dt(0) if clock == "dt" else Duration.s(0)
            return expr.Value(zero, node.type)
    elif isinstance(node, expr.Binary):
        return expr.Binary(
            node.op,
            _duration_on_clock(node.left, clock),
            _duration_on_clock(node.right, clock),
            node.type,
        )
    elif isinstance(node, expr.Unary):
        return expr.Unary(node.op, _duration_on_clock(node.operand, clock), node.type)
    elif isinstance(node, expr.Cast):
        return expr.Cast(
            _duration_on_clock(node.operand, clock), node.type, implicit=node.implicit
        )
    return node


def _is_zero_delay(operation: object) -> bool:
    """Recognize an idle-wire reference that consumes no modeled time."""
    if not isinstance(operation, Delay):
        return False
    duration = operation.duration
    if isinstance(duration, expr.Value) and isinstance(duration.value, Duration):
        duration = duration.value.value()
    elif isinstance(duration, ParameterExpression) and not duration.parameters:
        duration = duration.numeric()
    if isinstance(duration, expr.Expr):
        try:
            result = _constant_duration_value(duration)
            # A rounded zero can hide a positive duration, and rounded arithmetic
            # can leave a residue in an expression that cancels exactly.
            if result is not None:
                return _is_proven_duration_zero(result)
            totals = _mixed_duration_clock_totals(duration)
            if totals is None or any(totals.values()):
                return False
            # Exact clock totals lose the authored grouping. Check each clock
            # separately so a rounded residue cannot disappear in that sum.
            return all(
                (value := _constant_duration_value(_duration_on_clock(duration, clock)))
                is not None
                and _is_proven_duration_zero(value)
                for clock in totals
            )
        except (ArithmeticError, ValueError, RecursionError):
            return False
    return isinstance(duration, Real) and duration == 0


def _is_timing_noop(operation: object) -> bool:
    """Recognize operations with no modeled work or timing dependencies."""
    return (
        isinstance(operation, BreakLoopOp | ContinueLoopOp)
        or _is_inactive_control(operation)
        or _is_zero_delay(operation)
    )


def _dag_layer_work(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    lat: _ValidatedLatencyValues,
    *,
    port_count: Callable[[int], int],
    shortest_paths: QpuShortestPaths | None = None,
) -> Iterator[tuple[float, list[QpuEdge]]]:
    """Yield local duration and one representative pair per remote operation.

    A gate with a portless or unreachable remote operand names that operand
    and its host so the pair records the resource preventing execution. Other
    gates keep their first remote pair.
    """
    from qiskit.converters import circuit_to_dag

    replacements: dict[int, CircuitInstruction | None] = {}
    qubits = tuple(mapped.qubits)
    clbits = set(mapped.clbits)
    variables = set(mapped.iter_vars())
    stretches = set(mapped.iter_stretches())
    for index, instruction in enumerate(mapped.data):
        operation = instruction.operation
        if _is_timing_noop(operation):
            # A timing no-op must not create an extra synchronization layer.
            replacements[index] = None
        elif qubits and isinstance(operation, Barrier) and not instruction.qubits:
            # Qiskit drops zero-wire barriers from DAG layers. Give global
            # synchronizations explicit quantum wires before building the DAG.
            replacements[index] = instruction.replace(
                operation=Barrier(len(qubits), label=operation.label),
                qubits=qubits,
            )
        elif isinstance(operation, SwapGate) and not _is_native_swap(operation):
            # DAG conversion can pack an authored SWAP subclass as native,
            # although timing must still use the original gate's classification.
            replacements[index] = instruction.replace(
                operation=Instruction("gate_timing", 2, 0, [])
            )
        else:
            arguments = _dag_timing_arguments(instruction, clbits, variables, stretches)
            if arguments is not None:
                # Layering only uses this node's wires and operation count.
                # A placeholder box carries variable dependencies when needed.
                bits, captures = arguments
                width = len(instruction.qubits)
                timing_op = (
                    BoxOp(QuantumCircuit(width, len(bits), captures=captures))
                    if captures
                    else Instruction("classical_timing", width, len(bits), [])
                )
                replacements[index] = instruction.replace(
                    operation=timing_op, clbits=bits
                )
    if replacements:
        normalized = mapped.copy_empty_like()
        for index, instruction in enumerate(mapped.data):
            updated = replacements.get(index, instruction)
            if updated is not None:
                normalized.append(updated)
        mapped = normalized

    qindex, phys_to_qpu = _qubit_qpu_indices(mapped, arch)
    for layer in circuit_to_dag(mapped).layers():
        local_duration = 0.0
        remote_pairs: list[QpuEdge] = []
        for node in layer["graph"].op_nodes():
            if is_directive(node.op) or not node.qargs:
                continue
            qpus = _instruction_qpus(node.qargs, qindex, phys_to_qpu)
            partner = _first_remote_partner(qpus)
            if partner is not None:
                host = qpus[0]
                if len(qpus) > 2:
                    blocked = None
                    if shortest_paths is not None:
                        distances = shortest_paths.dist[host]
                        blocked = next(
                            (
                                qpu
                                for qpu in qpus[1:]
                                if distances[qpu] >= UNREACHABLE_DISTANCE
                            ),
                            None,
                        )
                    if blocked is None:
                        blocked = next(
                            (
                                qpu
                                for qpu in qpus[1:]
                                if qpu != host and not port_count(qpu)
                            ),
                            partner,
                        )
                    partner = blocked
                remote_pairs.append((min(host, partner), max(host, partner)))
                continue
            if len(qpus) == 1:
                duration = lat.oneq
            elif _is_native_swap(node.op):
                duration = lat.swap
            else:
                duration = lat.twoq
            local_duration = max(local_duration, duration)
        yield local_duration, remote_pairs


_ClassicalWire: TypeAlias = Clbit | expr.Var
_KNOWN_CONTROL_FLOW = (BoxOp, ForLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp)


def _classical_reference_wires(reference: object) -> Iterator[_ClassicalWire]:
    if isinstance(reference, Clbit):
        yield reference
    elif isinstance(reference, ClassicalRegister):
        yield from reference
    elif isinstance(reference, expr.Expr):
        yield from iter_expression_wires(reference)


def _control_references(operation: ControlFlowOp) -> tuple[object, object]:
    condition = getattr(operation, "condition", None)
    if isinstance(condition, tuple):
        condition = condition[0]
    return condition, getattr(operation, "target", None)


def _direct_classical_wires(
    instruction: CircuitInstruction,
) -> tuple[_ClassicalWire, ...]:
    """Read the classical wires of an instruction with no nested scope."""
    operation = instruction.operation
    if isinstance(operation, Store):
        return tuple(
            dict.fromkeys(
                (
                    *instruction.clbits,
                    *iter_expression_wires(operation.lvalue),
                    *iter_expression_wires(operation.rvalue),
                )
            )
        )
    if isinstance(operation, BreakLoopOp | ContinueLoopOp):
        return ()
    return cast(tuple[Clbit, ...], instruction.clbits)


@dataclass(frozen=True)
class _ClassicalScope:
    body: QuantumCircuit
    outer_bits: dict[Clbit, Clbit]
    captures: tuple[expr.Var, ...]


def _classical_scope_items(
    instruction: CircuitInstruction,
) -> Iterator[_ClassicalWire | _ClassicalScope]:
    """Yield direct references and child scopes in their authored order."""
    operation = instruction.operation
    if _is_inactive_control(operation):
        # A statically inactive block never reads or writes its body's wires.
        return
    if not isinstance(operation, ControlFlowOp) or isinstance(
        operation, BreakLoopOp | ContinueLoopOp
    ):
        yield from _direct_classical_wires(instruction)
        return

    known_control = type(operation) in _KNOWN_CONTROL_FLOW
    if not known_control:
        yield from instruction.clbits
    for reference in _control_references(operation):
        yield from _classical_reference_wires(reference)
    for block in _reachable_control_blocks(operation):
        captures = tuple(block.iter_captured_vars())
        if not known_control:
            yield from captures
        # Qiskit may carry idle formal bits for an entire register. The
        # actual body accesses refer to the outer bits by position.
        if len(block.clbits) != len(instruction.clbits):
            yield from instruction.clbits
        yield _ClassicalScope(
            block, dict(zip(block.clbits, instruction.clbits)), captures
        )


def _classical_wires(instruction: CircuitInstruction) -> tuple[_ClassicalWire, ...]:
    """Every classical wire an operation reads or writes in its parent scope."""
    if not isinstance(instruction.operation, ControlFlowOp):
        return _direct_classical_wires(instruction)

    wires: dict[_ClassicalWire, None] = {}
    pending: list[
        tuple[
            Iterator[_ClassicalWire | _ClassicalScope],
            dict[_ClassicalWire, None],
            _ClassicalScope | None,
        ]
    ] = [(_classical_scope_items(instruction), wires, None)]
    while pending:
        entries, found, scope = pending[-1]
        item = next(entries, None)
        if isinstance(item, _ClassicalScope):
            body = chain.from_iterable(
                map(_classical_scope_items, _scope_until_loop_exit(item.body))
            )
            pending.append((body, {}, item))
        elif item is not None:
            found[item] = None
        else:
            pending.pop()
            if scope is not None:
                outer = pending[-1][1]
                for wire in found:
                    if isinstance(wire, Clbit):
                        outer[scope.outer_bits.get(wire, wire)] = None
                    elif wire in scope.captures:
                        # Captures keep their identity; local variables stay local.
                        outer[wire] = None
    return tuple(wires)


def _dag_timing_arguments(
    instruction: CircuitInstruction,
    parent_bits: set[Clbit],
    parent_vars: set[expr.Var],
    parent_stretches: set[expr.Stretch],
) -> tuple[tuple[Clbit, ...], tuple[expr.Var | expr.Stretch, ...]] | None:
    """Resolve the timing DAG's classical dependencies to actual accesses."""
    operation = instruction.operation
    references: tuple[object, ...]
    captures: set[expr.Var] = set()
    stretch_captures: dict[expr.Stretch, None] = {}
    if isinstance(operation, Store):
        references = operation.lvalue, operation.rvalue
    elif type(operation) in _KNOWN_CONTROL_FLOW:
        if any(
            len(block.clbits) != len(instruction.clbits) for block in operation.blocks
        ):
            return None
        references = _control_references(operation)
        for block in operation.blocks:
            captures.update(block.iter_captured_vars())
            stretch_captures.update(dict.fromkeys(block.iter_captured_stretches()))
    else:
        return None

    explicit_or_register = set(instruction.clbits)
    has_expression = False
    for reference in references:
        if isinstance(reference, expr.Expr):
            has_expression = True
            explicit_or_register.update(
                wire
                for wire in iter_expression_wires(
                    reference, narrow_register_indices=False
                )
                if isinstance(wire, Clbit)
            )
    if not (has_expression or explicit_or_register or captures):
        return None

    bits: list[Clbit] = []
    variables: list[expr.Var] = []
    for wire in _classical_wires(instruction):
        if isinstance(wire, Clbit) and wire in parent_bits:
            bits.append(wire)
        elif isinstance(wire, expr.Var) and wire in parent_vars:
            variables.append(wire)
        else:
            # Keep Qiskit's dependencies if a wire cannot be located.
            return None
    # Older DAG converters walk the expression again using Python recursion.
    # A timing placeholder already has the resolved wires and needs no AST.
    if (
        has_expression
        or explicit_or_register.difference(bits)
        or captures.difference(variables)
    ):
        if not parent_stretches.issuperset(stretch_captures):
            return None
        # Stretches are timing inputs, so retain them while narrowing bit and
        # variable accesses in the placeholder operation.
        return tuple(bits), (*variables, *stretch_captures)
    return None


def estimate_parallel_makespan(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
) -> ScheduleSummary:
    """Estimate execution makespan assuming QPUs run in parallel with sync on remote ops.

    Model (coarse):
    - Each QPU has its own timeline.
    - Local gates add (oneq/twoq/swap) to that QPU's time.
    - Remote ops require:
        * every involved QPU to reach a synchronization point -- for an
          operation on three or more qubits that is each QPU holding an
          operand, not only the two endpoints its manifest entry names
        * add remote cost to each of those timelines (EPR + RTT + overhead)
    - An operation that touches a classical bit waits for the previous
      operation on that bit, whichever QPU ran it, so feedforward cannot start
      before the measurement it reads.
    - A barrier consumes no time but synchronizes the QPUs it spans.

    This is intended for *comparative* studies across mappings/topologies.
    """
    lat = _validate_schedule_inputs(arch, model, exact_gate_costs=True)
    # Validate QPU mappings before downstream splitting/scheduling logic.
    qindex, phys_to_qpu = _qubit_qpu_indices(mapped, arch)

    t = [0] * arch.cfg.n_qpus
    oneq = _time_ticks(lat.oneq)
    twoq = _time_ticks(lat.twoq)
    swap = _time_ticks(lat.swap)

    # Build a simplified linear scan over original circuit instructions, applying costs.

    # The remote events, chosen exactly as split_into_qpus chooses them. They
    # are read off the circuit rather than off a split, which a circuit with
    # classical variables cannot be turned into, but which every estimator
    # here can schedule.
    remote_indices = _cross_qpu_operation_indices(mapped, arch)
    remote_cost = lat.remote_ticks()
    steps = 0
    # When each classical bit and variable was last touched. A measurement on
    # one QPU and the conditional on another that reads it share no qubit, so
    # the QPU timelines alone would let the conditional run first.
    classical_ready: dict[Any, int] = {}

    for idx, inst in enumerate(mapped.data):
        if _is_timing_noop(inst.operation):
            continue
        wires = _classical_wires(inst)
        after = max((classical_ready.get(wire, 0) for wire in wires), default=0)
        if not inst.qubits and not isinstance(inst.operation, Barrier):
            # A classical store, or a block acting on classical data only,
            # takes no QPU time and synchronizes no QPU, but it carries data:
            # whatever reads what it writes waits for what it read.
            for wire in wires:
                classical_ready[wire] = after
            continue
        # Compiler directives (barriers) synchronize but consume no time; they
        # are never RemoteOps (split_into_qpus handles them separately). A
        # barrier with no qubits spans the whole machine.
        if getattr(inst.operation, "_directive", False):
            spanned = set(_instruction_qpus(inst.qubits, qindex, phys_to_qpu))
            if not inst.qubits:
                spanned = set(range(len(t)))
            if spanned:
                sync_time = max(t[qpu] for qpu in spanned)
                for qpu in spanned:
                    t[qpu] = sync_time
            continue
        qpus = _instruction_qpus(inst.qubits, qindex, phys_to_qpu)
        if idx in remote_indices:
            # Still one remote event, as split_into_qpus counts it, but every
            # QPU holding an operand takes part: a wide operation cannot start
            # while one of its qubits is still busy elsewhere.
            participants = tuple(dict.fromkeys(qpus))
            sync_time = max([t[qpu] for qpu in participants] + [after])
            finish = sync_time + remote_cost
            for qpu in participants:
                t[qpu] = finish
            steps += 1
        else:
            if len(qpus) == 1:
                qpu = qpus[0]
                t[qpu] = max(t[qpu], after) + oneq
                finish = t[qpu]
            elif len(qpus) == 2:
                qpu0, qpu1 = qpus
                if qpu0 == qpu1:
                    duration = swap if _is_native_swap(inst.operation) else twoq
                    t[qpu0] = max(t[qpu0], after) + duration
                    finish = t[qpu0]
                else:
                    # should have been remote op; be safe
                    sync_time = max(t[qpu0], t[qpu1], after)
                    t[qpu0] = sync_time + remote_cost
                    t[qpu1] = sync_time + remote_cost
                    finish = t[qpu0]
                    steps += 1
            else:
                # conservative: serialize on first qpu
                t[qpus[0]] = max(t[qpus[0]], after) + twoq
                finish = t[qpus[0]]
        for wire in wires:
            classical_ready[wire] = finish

    makespan = _float_time(max(t))
    return ScheduleSummary(
        makespan=makespan, steps=steps, remote_ops=len(remote_indices)
    )


def estimate_parallel_makespan_layered(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
) -> ScheduleSummary:
    """Estimate a parallel makespan using a DAG-layer scheduler with comm-port constraints.

    This is a more *paper-friendly* estimator than :func:`estimate_parallel_makespan`.

    Key differences
    ---------------
    - Uses the circuit DAG layers (i.e., an approximate parallel schedule under gate dependencies).
    - Within a layer, local ops on different QPUs are assumed to proceed in parallel.
    - Remote ops in the same layer are executed in parallel **up to comm port capacity**.

    Remote ops are charged in "rounds", each QPU taking part in at most as many
    remote ops per round as it has communication ports. The round count is the
    largest per-QPU lower bound ``ceil(remote ops / comm ports)``, not the
    result of packing the ops: three QPUs exchanging pairwise with one port
    each need three rounds and are charged two. That optimism is of a piece with
    the best-case model below; :func:`estimate_parallel_makespan_topology`
    packs the rounds explicitly.

    The per-layer duration is computed as:
        max(local_layer_duration, remote_rounds * remote_cost + penalties)

    Each remote operation with a portless participant adds one penalty.

    This corresponds to a best-case overlap model where remote communication can be pipelined
    alongside local compute when it uses distinct comm resources.
    """
    lat = _validate_schedule_inputs(arch, model, exact_gate_costs=True)

    _validated_nonnegative_int(
        arch.cfg.comm_qubits_per_qpu, label="comm_qubits_per_qpu"
    )
    ports: list[int] | None = None

    def port_count(qpu: int) -> int:
        nonlocal ports
        if ports is None:
            ports = arch._communication_port_counts()
        return ports[qpu]

    total = 0
    remote_cost = lat.remote_ticks()
    total_remote = 0
    steps = 0

    for layer_local, remote_pairs in _dag_layer_work(
        mapped, arch, lat, port_count=port_count
    ):
        steps += 1
        local_ticks = _time_ticks(layer_local)

        remote_time = 0
        if remote_pairs:
            total_remote += len(remote_pairs)
            degrees: Counter[int] = Counter()
            for a, b in remote_pairs:
                if port_count(a) and port_count(b):
                    degrees[a] += 1
                    degrees[b] += 1
                else:
                    remote_time += _PENALTY_TICKS
            rounds = max(
                (
                    (degree + port_count(qpu) - 1) // port_count(qpu)
                    for qpu, degree in degrees.items()
                ),
                default=0,
            )
            remote_time += rounds * remote_cost

        total += max(local_ticks, remote_time)

    makespan = _float_time(total)
    return ScheduleSummary(makespan=makespan, steps=steps, remote_ops=total_remote)


def _json_ready_nonnegative_int(value: object, *, label: str) -> int:
    """Validate an integer schedule-manifest field before JSON export."""
    return _validated_nonnegative_int(value, label=label)


def _json_ready_nonnegative_float(value: object, *, label: str) -> float:
    """Validate a finite non-negative timing field before JSON export."""
    return validate_nonnegative_finite_float(value, label=label)


def _json_ready_pair(value: object, *, label: str) -> list[int]:
    """Validate an unordered non-self QPU/link pair and return a JSON list."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{label} must contain two entries")
    a = _json_ready_nonnegative_int(value[0], label=f"{label}[0]")
    b = _json_ready_nonnegative_int(value[1], label=f"{label}[1]")
    if a == b:
        raise ValueError(f"{label} entries must be distinct")
    return [a, b]


@dataclass(frozen=True)
class TopologyScheduleSummary:
    """Topology- and resource-aware schedule summary (paper-friendly)."""

    makespan: float
    layers: int
    remote_ops: int
    remote_rounds: int
    peak_link_util: int
    peak_qpu_ports_used: int

    def to_dict(self) -> dict[str, float | int]:
        """Return a stable JSON-ready representation of the summary."""
        return {
            "makespan": _json_ready_nonnegative_float(
                self.makespan, label="summary.makespan"
            ),
            "layers": _json_ready_nonnegative_int(self.layers, label="summary.layers"),
            "remote_ops": _json_ready_nonnegative_int(
                self.remote_ops, label="summary.remote_ops"
            ),
            "remote_rounds": _json_ready_nonnegative_int(
                self.remote_rounds, label="summary.remote_rounds"
            ),
            "peak_link_util": _json_ready_nonnegative_int(
                self.peak_link_util, label="summary.peak_link_util"
            ),
            "peak_qpu_ports_used": _json_ready_nonnegative_int(
                self.peak_qpu_ports_used, label="summary.peak_qpu_ports_used"
            ),
        }


@dataclass(frozen=True)
class RemoteRoundTrace:
    """Resource usage for one packed remote-operation communication round.

    ``start_time`` and ``end_time`` are absolute offsets in the schedule plan.
    They make the trace directly consumable by simulators and visualization tools
    without re-integrating layer and round durations from the summary.

    A round is one of two kinds, and ``unschedulable_ops`` tells them apart:

    ``unschedulable_ops == 0``
        A real round. ``qpu_pairs`` lists the operations placed in it, one entry
        each, and ``qpu_ports_used`` and ``link_utilization`` are exactly what
        those operations consume.
    ``unschedulable_ops > 0``
        A penalty round for an operation no port, link, or route could serve:
        ``unschedulable_ops`` is 1, and the round lasts one
        :data:`UNSCHEDULABLE_PENALTY`. ``qpu_pairs`` still names the operation,
        recording the first unreachable pair for a disconnected composite.
        The count of operations a round accounts for is ``unschedulable_ops
        or len(qpu_pairs)`` -- never their sum, which would count a penalty
        operation twice.
    """

    layer_index: int
    round_index: int
    qpu_pairs: tuple[tuple[int, int], ...]
    duration: float
    qpu_ports_used: tuple[int, ...]
    link_utilization: tuple[tuple[tuple[int, int], int], ...]
    unschedulable_ops: int = 0
    start_time: float = 0.0
    end_time: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-ready representation of this communication round."""
        return {
            "layer_index": _json_ready_nonnegative_int(
                self.layer_index, label="round.layer_index"
            ),
            "round_index": _json_ready_nonnegative_int(
                self.round_index, label="round.round_index"
            ),
            "qpu_pairs": [
                _json_ready_pair(pair, label=f"round.qpu_pairs[{idx}]")
                for idx, pair in enumerate(self.qpu_pairs)
            ],
            "duration": _json_ready_nonnegative_float(
                self.duration, label="round.duration"
            ),
            "qpu_ports_used": [
                _json_ready_nonnegative_int(
                    port_count, label=f"round.qpu_ports_used[{idx}]"
                )
                for idx, port_count in enumerate(self.qpu_ports_used)
            ],
            "link_utilization": [
                {
                    "edge": _json_ready_pair(
                        edge, label=f"round.link_utilization[{idx}].edge"
                    ),
                    "count": _json_ready_nonnegative_int(
                        count, label=f"round.link_utilization[{idx}].count"
                    ),
                }
                for idx, (edge, count) in enumerate(self.link_utilization)
            ],
            "unschedulable_ops": _json_ready_nonnegative_int(
                self.unschedulable_ops, label="round.unschedulable_ops"
            ),
            "start_time": _json_ready_nonnegative_float(
                self.start_time, label="round.start_time"
            ),
            "end_time": _json_ready_nonnegative_float(
                self.end_time, label="round.end_time"
            ),
        }


@dataclass(frozen=True)
class LayerScheduleTrace:
    """Detailed schedule trace for one circuit DAG layer.

    ``start_time`` and ``end_time`` are absolute offsets in the schedule plan.
    Local work is assumed to occupy the layer interval while remote rounds are
    serialized from ``start_time`` until their cumulative duration is complete.
    """

    layer_index: int
    local_duration: float
    remote_ops: int
    remote_rounds: tuple[RemoteRoundTrace, ...]
    duration: float
    start_time: float = 0.0
    end_time: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-ready representation of this DAG-layer schedule."""
        return {
            "layer_index": _json_ready_nonnegative_int(
                self.layer_index, label="layer.layer_index"
            ),
            "local_duration": _json_ready_nonnegative_float(
                self.local_duration, label="layer.local_duration"
            ),
            "remote_ops": _json_ready_nonnegative_int(
                self.remote_ops, label="layer.remote_ops"
            ),
            "remote_rounds": [
                round_trace.to_dict() for round_trace in self.remote_rounds
            ],
            "duration": _json_ready_nonnegative_float(
                self.duration, label="layer.duration"
            ),
            "start_time": _json_ready_nonnegative_float(
                self.start_time, label="layer.start_time"
            ),
            "end_time": _json_ready_nonnegative_float(
                self.end_time, label="layer.end_time"
            ),
        }


@dataclass(frozen=True)
class TopologySchedulePlan:
    """Topology schedule summary plus per-layer/per-round trace details."""

    summary: TopologyScheduleSummary
    layers: tuple[LayerScheduleTrace, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-ready schedule manifest.

        The manifest preserves absolute layer and round timing, resource usage,
        and unschedulable penalty rounds, making compiled schedules easier to
        feed into visualization, simulation, or artifact-export workflows.
        """
        return {
            "summary": self.summary.to_dict(),
            "layers": [layer.to_dict() for layer in self.layers],
        }


@dataclass(frozen=True)
class _NetworkLimits:
    """Interconnect limits the topology-aware estimator schedules against."""

    link_capacity: int
    switch_like: bool
    switch_parallel_links: int
    switch_reconfig_delay: int | float


def _network_limits(cfg: MultiQPUConfig) -> _NetworkLimits:
    """Validate and resolve the interconnect limits of ``cfg``.

    The switch budgets only apply to a switch-like fabric, so they are read --
    and validated -- only there. Clos counts as one only with the two ports its
    2-level approximation needs; with one port it falls back to a ring.
    """
    link_capacity = _validated_nonnegative_int(
        getattr(cfg, "link_capacity", 1), label="link_capacity"
    )
    ports = _validated_nonnegative_int(
        cfg.comm_qubits_per_qpu, label="comm_qubits_per_qpu"
    )
    switch_like = cfg.inter_topology in ("switch", "mesh") or (
        cfg.inter_topology == "clos" and ports >= 2
    )
    switch_parallel_links = 1_000_000
    switch_reconfig_delay: int | float = 0.0
    if switch_like:
        switch_parallel_links = _validated_nonnegative_int(
            getattr(cfg, "switch_parallel_links", 1_000_000),
            label="switch_parallel_links",
        )
        switch_reconfig_delay = _validate_latency_coefficient(
            getattr(cfg, "switch_reconfig_delay", 0.0), label="switch_reconfig_delay"
        )
    return _NetworkLimits(
        link_capacity=link_capacity,
        switch_like=switch_like,
        switch_parallel_links=switch_parallel_links,
        switch_reconfig_delay=switch_reconfig_delay,
    )


def validate_network_limits(cfg: MultiQPUConfig) -> None:
    """Check the interconnect limits the schedule estimators read, up front.

    The estimators read ``link_capacity`` -- and, on a switch-like fabric,
    ``switch_parallel_links`` and ``switch_reconfig_delay`` -- only once they
    reach the remote operations, which in a compile comes after partitioning
    and routing. This runs the same checks without scheduling anything.
    """
    _network_limits(cfg)


def _classical_overlap(cfg: MultiQPUConfig) -> float:
    async_classical = _validated_bool(
        getattr(cfg, "async_classical", False), label="async_classical"
    )
    if async_classical:
        overlap = validate_nonnegative_finite_float(
            getattr(cfg, "async_overlap", 0.0), label="async_overlap"
        )
        return min(1.0, overlap)
    return 0.0


def _effective_classical_rtt(
    cfg: MultiQPUConfig, lat: _ValidatedLatencyValues
) -> float:
    """Compute classical RTT in the historical floating-point model."""
    return float(lat.classical_rtt) * (1.0 - _classical_overlap(cfg))


def _effective_classical_rtt_tick_ratio(
    cfg: MultiQPUConfig, lat: _ValidatedLatencyValues
) -> tuple[int, int]:
    """Return the exact classical RTT as a ratio of base clock ticks."""
    overlap, scale = _classical_overlap(cfg).as_integer_ratio()
    numerator = _time_ticks(lat.classical_rtt) * (scale - overlap)
    divisor = math.gcd(numerator, scale)
    return numerator // divisor, scale // divisor


def _topology_schedule_plan(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
) -> TopologySchedulePlan:
    """Build a topology-aware schedule summary and detailed trace.

    Compared to :func:`estimate_parallel_makespan_layered`, this estimator:

    - respects comm port capacity (comm qubits per QPU)
    - respects per-link capacity on the inter-QPU topology
    - charges remote ops proportional to QPU distance (hop count)
    - optionally includes a per-round switch reconfiguration delay

    This is intended for paper plots comparing different topologies/port budgets.

    Notes
    -----
    - We use Qiskit's DAG layers as a dependency-aware parallelization heuristic.
    - Within each layer, local ops are parallel across QPUs.
    - Remote ops are packed into rounds using a greedy algorithm.

    The public summary function projects this plan down to the historical
    :class:`TopologyScheduleSummary` return type.
    """
    lat = _validate_schedule_inputs(arch, model)

    cfg = arch.cfg
    n_qpus = cfg.n_qpus
    ports = arch._communication_port_counts()
    limits = _network_limits(cfg)
    link_cap = limits.link_capacity
    is_switch_like = limits.switch_like
    sw_pairs_cap = limits.switch_parallel_links
    sw_reconf = limits.switch_reconfig_delay
    no_link_or_ports = link_cap == 0 or not any(ports)

    sp = arch._validated_qpu_shortest_paths()
    classical_ticks, scale = _effective_classical_rtt_tick_ratio(cfg, lat)
    penalty = _PENALTY_TICKS * scale

    total_ticks = 0
    layers = 0
    total_remote = 0
    total_rounds = 0
    peak_link = 0
    peak_ports = 0
    layer_traces: list[LayerScheduleTrace] = []

    edge_cache: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    hop_cache: dict[tuple[int, int], int] = {}
    cost_cache: dict[tuple[int, int], int] = {}

    def pair_key(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    def hops_for(a: int, b: int) -> int:
        key = pair_key(a, b)
        if key not in hop_cache:
            hop_cache[key] = sp.dist[a][b]
        return hop_cache[key]

    def edges_for(a: int, b: int) -> tuple[tuple[int, int], ...]:
        # Route the canonical orientation, not the one the caller happened to
        # pass. A BFS next-hop table need not be reversal-symmetric, so
        # `path_edges(sp, a, b)` and `path_edges(sp, b, a)` can name different
        # links of the same length; caching either under an unordered key would
        # make an operation's route depend on the orientation it was first seen
        # with, and disagree with every other reader of the same pair.
        key = pair_key(a, b)
        cached = edge_cache.get(key)
        if cached is None:
            cached = tuple(path_edges(sp, key[0], key[1]))
            edge_cache[key] = cached
        return cached

    def is_reachable(a: int, b: int) -> bool:
        return hops_for(a, b) < UNREACHABLE_DISTANCE

    def remote_ticks(a: int, b: int) -> int:
        key = pair_key(a, b)
        if key not in cost_cache:
            # EPR generation cost grows with hops (a proxy for path loss and
            # entanglement swapping). Only reachable pairs enter the packer.
            cost_cache[key] = lat.remote_ticks(
                hops=hops_for(a, b),
                classical_ticks=classical_ticks,
                reconfiguration=sw_reconf,
                scale=scale,
            )
        return cost_cache[key]

    def append_unschedulable_round_trace(
        a: int,
        b: int,
        round_traces: list[RemoteRoundTrace],
        *,
        layer_start_ticks: int,
        elapsed_round_ticks: int,
        qpu_ports_used: tuple[int, ...] | None = None,
    ) -> int:
        """Append one penalty round and return updated remote-round elapsed time."""
        round_start_ticks = layer_start_ticks + elapsed_round_ticks
        elapsed_round_ticks += penalty
        round_traces.append(
            RemoteRoundTrace(
                layer_index=layers - 1,
                round_index=len(round_traces),
                qpu_pairs=(pair_key(a, b),),
                duration=UNSCHEDULABLE_PENALTY,
                qpu_ports_used=qpu_ports_used or (0,) * n_qpus,
                link_utilization=(),
                unschedulable_ops=1,
                start_time=_float_time(round_start_ticks, scale=scale),
                end_time=_float_time(
                    layer_start_ticks + elapsed_round_ticks, scale=scale
                ),
            )
        )
        return elapsed_round_ticks

    def append_layer_trace(
        *,
        local_duration: float,
        remote_ops: int,
        remote_rounds: list[RemoteRoundTrace],
        duration_ticks: int,
        layer_start_ticks: int,
    ) -> None:
        layer_traces.append(
            LayerScheduleTrace(
                layer_index=layers - 1,
                local_duration=local_duration,
                remote_ops=remote_ops,
                remote_rounds=tuple(remote_rounds),
                duration=_float_time(duration_ticks, scale=scale),
                start_time=_float_time(layer_start_ticks, scale=scale),
                end_time=_float_time(layer_start_ticks + duration_ticks, scale=scale),
            )
        )

    for layer_local, remote_pairs in _dag_layer_work(
        mapped, arch, lat, port_count=ports.__getitem__, shortest_paths=sp
    ):
        layer_start_ticks = total_ticks
        local_ticks = _time_ticks(layer_local) * scale
        layers += 1

        if not remote_pairs:
            total_ticks += local_ticks
            append_layer_trace(
                local_duration=layer_local,
                remote_ops=0,
                remote_rounds=[],
                duration_ticks=local_ticks,
                layer_start_ticks=layer_start_ticks,
            )
            continue

        total_remote += len(remote_pairs)
        round_traces: list[RemoteRoundTrace] = []

        if no_link_or_ports:
            # Remote ops impossible: either no comm ports or zero link capacity.
            unschedulable_ops = len(remote_pairs)
            rounds_ticks = 0
            for a, b in remote_pairs:
                rounds_ticks = append_unschedulable_round_trace(
                    a,
                    b,
                    round_traces,
                    layer_start_ticks=layer_start_ticks,
                    elapsed_round_ticks=rounds_ticks,
                )
            layer_ticks = max(local_ticks, rounds_ticks)
            total_ticks += layer_ticks
            total_rounds += unschedulable_ops
            append_layer_trace(
                local_duration=layer_local,
                remote_ops=len(remote_pairs),
                remote_rounds=round_traces,
                duration_ticks=layer_ticks,
                layer_start_ticks=layer_start_ticks,
            )
            continue

        reachable_pairs: list[tuple[int, int]] = []
        rounds_ticks = 0
        rounds_here = 0
        for a, b in remote_pairs:
            if ports[a] and ports[b] and is_reachable(a, b):
                reachable_pairs.append((a, b))
            else:
                rounds_here += 1
                rounds_ticks = append_unschedulable_round_trace(
                    a,
                    b,
                    round_traces,
                    layer_start_ticks=layer_start_ticks,
                    elapsed_round_ticks=rounds_ticks,
                )

        # Greedy round packing with port + link constraints for reachable pairs.
        remaining = sorted(
            reachable_pairs,
            key=lambda ab: hops_for(ab[0], ab[1]),
            reverse=True,
        )

        # Fast path: zero switch pair budget makes every remaining reachable op unschedulable.
        if is_switch_like and sw_pairs_cap == 0 and remaining:
            for a, b in remaining:
                rounds_ticks = append_unschedulable_round_trace(
                    a,
                    b,
                    round_traces,
                    layer_start_ticks=layer_start_ticks,
                    elapsed_round_ticks=rounds_ticks,
                )
            rounds_here += len(remaining)
            remaining = []

        while remaining:
            used_ports = [0] * n_qpus
            # A plain dict, not a defaultdict: the feasibility probe below reads
            # an edge that may never be used, and a defaultdict would insert it
            # at zero. Those phantom entries reach `link_utilization`, which is
            # supposed to say what the round's placed operations consume.
            used_link: dict[tuple[int, int], int] = {}  # edge->count
            used_pairs: set[tuple[int, int]] = set()
            placed_pairs: list[tuple[int, int]] = []
            placed_any = False
            round_max_ticks = 0

            next_remaining: list[tuple[int, int]] = []
            for a, b in remaining:
                if used_ports[a] >= ports[a] or used_ports[b] >= ports[b]:
                    next_remaining.append((a, b))
                    continue

                # switch network optional cap on distinct pairs
                key = pair_key(a, b)
                if (
                    is_switch_like
                    and len(used_pairs) >= sw_pairs_cap
                    and key not in used_pairs
                ):
                    next_remaining.append((a, b))
                    continue

                edges = edges_for(a, b)
                feasible = True
                for e in edges:
                    if used_link.get(e, 0) >= link_cap:
                        feasible = False
                        break
                if not feasible:
                    next_remaining.append((a, b))
                    continue

                # place op
                placed_pairs.append(key)
                used_ports[a] += 1
                used_ports[b] += 1
                peak_ports = max(peak_ports, used_ports[a], used_ports[b])
                used_pairs.add(key)
                for e in edges:
                    carried = used_link.get(e, 0) + 1
                    used_link[e] = carried
                    peak_link = max(peak_link, carried)

                placed_any = True
                round_max_ticks = max(round_max_ticks, remote_ticks(a, b))

            if not placed_any:
                # Termination guard, not a costing path. Every round starts with
                # empty port/link/pair usage. Zero endpoint, link or switch
                # capacity has already been handled before this loop.
                # A round that places nothing would leave `remaining` unchanged and
                # spin forever, so charge one penalty round and defer the rest.
                skipped = remaining[0]
                next_remaining = remaining[1:]
                rounds_ticks = append_unschedulable_round_trace(
                    skipped[0],
                    skipped[1],
                    round_traces,
                    layer_start_ticks=layer_start_ticks,
                    elapsed_round_ticks=rounds_ticks,
                    qpu_ports_used=tuple(used_ports),
                )
                rounds_here += 1
                remaining = next_remaining
                continue

            remaining = next_remaining

            # Round each published boundary independently of the duration.
            round_start_ticks = layer_start_ticks + rounds_ticks
            rounds_ticks += round_max_ticks
            rounds_here += 1
            round_traces.append(
                RemoteRoundTrace(
                    layer_index=layers - 1,
                    round_index=len(round_traces),
                    qpu_pairs=tuple(placed_pairs),
                    duration=_float_time(round_max_ticks, scale=scale),
                    qpu_ports_used=tuple(used_ports),
                    link_utilization=tuple(sorted(used_link.items())),
                    start_time=_float_time(round_start_ticks, scale=scale),
                    end_time=_float_time(layer_start_ticks + rounds_ticks, scale=scale),
                )
            )

        total_rounds += rounds_here
        layer_ticks = max(local_ticks, rounds_ticks)
        total_ticks += layer_ticks
        append_layer_trace(
            local_duration=layer_local,
            remote_ops=len(remote_pairs),
            remote_rounds=round_traces,
            duration_ticks=layer_ticks,
            layer_start_ticks=layer_start_ticks,
        )

    summary = TopologyScheduleSummary(
        makespan=_float_time(total_ticks, scale=scale),
        layers=layers,
        remote_ops=total_remote,
        remote_rounds=total_rounds,
        peak_link_util=peak_link,
        peak_qpu_ports_used=peak_ports,
    )
    return TopologySchedulePlan(summary=summary, layers=tuple(layer_traces))


def estimate_parallel_makespan_topology(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
) -> TopologyScheduleSummary:
    """Estimate makespan with **comm-port + link-capacity** constraints."""
    return _topology_schedule_plan(mapped, arch, model).summary


def estimate_topology_schedule_plan(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
) -> TopologySchedulePlan:
    """Return a topology-aware schedule summary plus per-layer/per-round trace.

    The trace exposes which QPU pairs were packed into each communication round,
    per-QPU port usage, per-link utilization, and unschedulable penalty rounds.
    """
    return _topology_schedule_plan(mapped, arch, model)


def _is_pair_sequence(items: object) -> bool:
    """Recognize two-field records from dataclasses or a JSON round trip."""
    return isinstance(items, (tuple, list)) and all(
        isinstance(item, (tuple, list)) and len(item) == 2 for item in items
    )


def _audit_numeric_problems(
    counts: Sequence[tuple[str, object]], durations: Sequence[tuple[str, object]]
) -> list[str]:
    """Check that values are safe to compare and use in schedule arithmetic."""
    problems: list[str] = []
    for label, count in counts:
        if not _is_integral_index(count) or count < 0:
            problems.append(f"{label} is {count!r}, not a non-negative integer")
    for label, duration in durations:
        try:
            valid = (
                not is_boolean(duration)
                and isinstance(duration, Real)
                and math.isfinite(_coerce_unitless_float(duration))
                and cast(float, duration) >= 0
            )
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            problems.append(
                f"{label} is {duration!r}, not a finite non-negative number"
            )
    return problems


def _topology_timing_problems(
    plan: TopologySchedulePlan, round_ticks: Sequence[Sequence[int]], *, scale: int = 1
) -> list[str]:
    """Check the independently rounded clocks of the layers and rounds."""

    def boundary(ticks: int) -> float:
        return _audit_time(ticks, scale=scale)

    problems: list[str] = []
    elapsed = 0
    for index, (layer, durations) in enumerate(zip(plan.layers, round_ticks)):
        where = f"layer {index}"
        start = boundary(elapsed)
        if layer.start_time != start:
            problems.append(
                f"{where}: starts at {layer.start_time}, but the layers before it "
                f"end at {start}"
            )
        rounds_time = 0
        for r_index, (rnd, ticks) in enumerate(zip(layer.remote_rounds, durations)):
            spot = f"{where} round {r_index}"
            start = boundary(elapsed + rounds_time)
            rounds_time += ticks
            end = boundary(elapsed + rounds_time)
            duration = boundary(ticks)
            if rnd.start_time != start:
                problems.append(
                    f"{spot}: starts at {rnd.start_time}, but the rounds before it "
                    f"end at {start}"
                )
            if rnd.end_time != end:
                problems.append(
                    f"{spot}: ends at {rnd.end_time}, but its scheduled end is {end}"
                )
            if rnd.duration != duration:
                if rnd.unschedulable_ops:
                    problems.append(
                        f"{spot}: penalty round lasts {rnd.duration}, not {duration}"
                    )
                else:
                    problems.append(
                        f"{spot}: lasts {rnd.duration}, but its slowest operation "
                        f"takes {duration}"
                    )

        layer_ticks = max(_time_ticks(float(layer.local_duration)) * scale, rounds_time)
        elapsed += layer_ticks
        duration = boundary(layer_ticks)
        end = boundary(elapsed)
        if layer.duration != duration:
            problems.append(
                f"{where}: lasts {layer.duration}, not max(local {layer.local_duration},"
                f" rounds {boundary(rounds_time)})"
            )
        if layer.end_time != end:
            problems.append(
                f"{where}: ends at {layer.end_time}, but its scheduled end is {end}"
            )
        if layer.remote_rounds and layer.remote_rounds[-1].end_time > layer.end_time:
            problems.append(
                f"{where}: its last round ends at {layer.remote_rounds[-1].end_time}, "
                f"after the layer ends at {layer.end_time}"
            )

    trace_end = plan.layers[-1].end_time if plan.layers else 0.0
    if plan.summary.makespan != trace_end:
        problems.append(
            f"summary: makespan {plan.summary.makespan}, but the trace ends at {trace_end}"
        )
    elif plan.summary.makespan != boundary(elapsed):
        problems.append(
            f"summary: makespan {plan.summary.makespan}, but the scheduled work "
            f"takes {boundary(elapsed)}"
        )
    return problems


def _matches_historical_topology_timing(
    plan: TopologySchedulePlan, *, allow_separately_rounded_ends: bool
) -> bool:
    """Recognize traces that accumulated and rounded their clocks as floats."""
    elapsed = 0.0
    cumulative_ends = True
    separate_ends = allow_separately_rounded_ends
    for layer in plan.layers:
        if layer.start_time != elapsed:
            return False
        rounds_time = 0.0
        for rnd in layer.remote_rounds:
            start = elapsed + rounds_time
            rounds_time += float(rnd.duration)
            # Older traces rounded each end from an already rounded start,
            # while later ones used the same boundary for the next start.
            cumulative_ends &= rnd.end_time == elapsed + rounds_time
            separate_ends &= rnd.end_time == start + float(rnd.duration)
            if rnd.start_time != start or not (cumulative_ends or separate_ends):
                return False
        duration = max(float(layer.local_duration), rounds_time)
        elapsed += duration
        if layer.duration != duration or layer.end_time != elapsed:
            return False
    return plan.summary.makespan == elapsed


def audit_topology_schedule_plan(
    plan: TopologySchedulePlan,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
    mapped: QuantumCircuit | None = None,
) -> tuple[str, ...]:
    """Re-derive a schedule plan's numbers from the outside, and report mismatches.

    The estimator computes the summary and the trace in one pass, which means
    nothing in it cross-checks the two, or checks either against the resource
    budgets the plan claims to respect. A downstream consumer of
    ``schedule_trace.json`` has no way to tell a sound manifest from a
    self-consistent-looking wrong one. This walks the finished plan and rebuilds
    each figure independently:

    - layer and round timestamps match the cumulative work at each boundary,
      rounded to floats for the trace; historical float-clock traces are
      replayed with their original rounding;
    - a layer lasts ``max(local_duration, sum of its round durations)``. Its
      local duration is zero or one of the modeled local gate durations.
      The layer's operations also need distinct physical operands across all
      of its communication rounds;
    - each round's ``qpu_ports_used`` and ``link_utilization`` are exactly what
      routing its ``qpu_pairs`` over shortest paths consumes, within each QPU's
      communication port budget and each link's ``link_capacity``. On a
      switch-like fabric a round holds at most ``switch_parallel_links`` distinct
      pairs;
    - each round lasts as long as its slowest placed operation;
    - a penalty round stands for exactly one operation, which no port, link,
      or route could serve, and consumes no port or link;
    - the six summary fields agree with the trace they summarise.

    Passing ``mapped`` also checks each layer's local duration and the multiset
    of representative QPU pairs the rounds must account for. Each spanning
    operation counts once, including a composite with an unreachable operand.

    What this does *not* re-derive is the cost model itself -- per-hop EPR time,
    classical-RTT overlap, and the round-packing policy are taken as given, since
    they are modelling choices rather than claims. It checks that the plan is a
    faithful, feasible account of those choices.

    Returns
    -------
    tuple[str, ...]
        One description per inconsistency, in the order found. Empty means every
        figure was reproduced.
    """
    if not isinstance(plan, TopologySchedulePlan):
        return ("plan must be a TopologySchedulePlan",)
    if not isinstance(plan.summary, TopologyScheduleSummary):
        return ("plan.summary must be a TopologyScheduleSummary",)
    if not isinstance(plan.layers, (tuple, list)):
        return ("plan.layers must be a sequence of layer records",)

    lat = _validate_schedule_inputs(arch, model)
    cfg = arch.cfg
    n_qpus = cfg.n_qpus
    sp = arch._validated_qpu_shortest_paths()
    ports = arch._communication_port_counts()
    limits = _network_limits(cfg)
    link_cap = limits.link_capacity
    reconfig = limits.switch_reconfig_delay
    classical_ticks, scale = _effective_classical_rtt_tick_ratio(cfg, lat)
    rounded_lat = lat.with_rounded_remote_inputs()
    rounded_reconfig = float(reconfig)
    rounded_inputs = rounded_lat != lat or rounded_reconfig != reconfig
    rounded_classical_ticks, rounded_scale = _effective_classical_rtt_tick_ratio(
        cfg, rounded_lat
    )
    classical_eff = _effective_classical_rtt(cfg, rounded_lat)
    legacy_classical_ticks = _time_ticks(classical_eff)
    penalty = _PENALTY_TICKS * scale
    # The estimator places a remote operation unless one of these holds; only
    # then does it charge a penalty round instead.
    nothing_serves = (
        not any(ports)
        or link_cap == 0
        or (limits.switch_like and limits.switch_parallel_links == 0)
    )

    summary = plan.summary
    problems = _audit_numeric_problems(
        (
            ("summary.layers", summary.layers),
            ("summary.remote_ops", summary.remote_ops),
            ("summary.remote_rounds", summary.remote_rounds),
            ("summary.peak_link_util", summary.peak_link_util),
            ("summary.peak_qpu_ports_used", summary.peak_qpu_ports_used),
        ),
        (("summary.makespan", summary.makespan),),
    )
    if problems:
        return tuple(problems)

    seen_rounds = 0
    seen_remote = 0
    peak_link = 0
    peak_ports = 0
    traced_pairs: list[Counter[QpuEdge]] = []
    round_ticks: list[list[int]] = []
    rounded_round_ticks: list[list[int]] = []
    previous_round_ticks: list[list[int]] = []
    historical_costs_match = True
    older_costs_match = True
    costs_by_hops: dict[int, tuple[int, int, int, float, float]] = {}
    local_durations = tuple(sorted({0.0, lat.oneq, lat.twoq, lat.swap}))
    # The standard resolver assigns a fixed-width physical block to each QPU.
    # A custom resolver may place physical wires differently.
    qubits_per_qpu = (
        arch.block
        if mapped is None
        and getattr(arch.qpu_of_phys, "__func__", None)
        is MultiQPUArchitecture.qpu_of_phys
        else None
    )

    for index, layer in enumerate(plan.layers):
        where = f"layer {index}"
        if not isinstance(layer, LayerScheduleTrace):
            return (*problems, f"{where}: expected a LayerScheduleTrace")
        if not isinstance(layer.remote_rounds, (tuple, list)):
            return (*problems, f"{where}: remote_rounds must be a sequence of rounds")
        invalid = _audit_numeric_problems(
            (
                (f"{where}.layer_index", layer.layer_index),
                (f"{where}.remote_ops", layer.remote_ops),
            ),
            (
                (f"{where}.local_duration", layer.local_duration),
                (f"{where}.duration", layer.duration),
                (f"{where}.start_time", layer.start_time),
                (f"{where}.end_time", layer.end_time),
            ),
        )
        if invalid:
            return tuple(problems + invalid)
        if mapped is None and layer.local_duration not in local_durations:
            problems.append(
                f"{where}: local duration {layer.local_duration} is outside the "
                f"modeled local durations {local_durations}"
            )
        layer_pairs: Counter[QpuEdge] = Counter()
        traced_pairs.append(layer_pairs)
        layer_operands: Counter[int] = Counter()
        if layer.layer_index != index:
            problems.append(f"{where}: layer_index is {layer.layer_index}")
        durations: list[int] = []
        round_ticks.append(durations)
        rounded_durations: list[int] = []
        rounded_round_ticks.append(rounded_durations)
        previous_durations: list[int] = []
        previous_round_ticks.append(previous_durations)
        counted = 0
        for r_index, rnd in enumerate(layer.remote_rounds):
            spot = f"{where} round {r_index}"
            if not isinstance(rnd, RemoteRoundTrace):
                return (*problems, f"{spot}: expected a RemoteRoundTrace")
            if not _is_pair_sequence(rnd.qpu_pairs):
                return (*problems, f"{spot}: each remote operation must name two QPUs")
            if not _is_pair_sequence(rnd.link_utilization):
                return (
                    *problems,
                    f"{spot}: each link utilization needs an edge and count",
                )
            if not isinstance(rnd.qpu_ports_used, (tuple, list)):
                return (
                    *problems,
                    f"{spot}: qpu_ports_used must be a sequence of counts",
                )
            invalid = _audit_numeric_problems(
                (
                    (f"{spot}.layer_index", rnd.layer_index),
                    (f"{spot}.round_index", rnd.round_index),
                    (f"{spot}.unschedulable_ops", rnd.unschedulable_ops),
                    *(
                        (f"{spot}.qpu_ports_used[{qpu}]", used)
                        for qpu, used in enumerate(rnd.qpu_ports_used)
                    ),
                    *(
                        (f"{spot}.link_utilization[{edge}].count", count)
                        for edge, count in rnd.link_utilization
                    ),
                ),
                (
                    (f"{spot}.duration", rnd.duration),
                    (f"{spot}.start_time", rnd.start_time),
                    (f"{spot}.end_time", rnd.end_time),
                ),
            )
            if invalid:
                return tuple(problems + invalid)
            if rnd.layer_index != index:
                problems.append(f"{spot}: layer_index is {rnd.layer_index}")
            if rnd.round_index != r_index:
                problems.append(f"{spot}: round_index is {rnd.round_index}")
            previous_duration = _time_ticks(float(rnd.duration))
            exact_duration = previous_duration * scale
            rounded_duration = previous_duration * rounded_scale
            historical_duration = older_duration = float(rnd.duration)

            if len(rnd.qpu_ports_used) != n_qpus:
                problems.append(
                    f"{spot}: qpu_ports_used has {len(rnd.qpu_ports_used)} entries "
                    f"for {n_qpus} QPUs"
                )
            for qpu, used in enumerate(rnd.qpu_ports_used):
                if qpu < n_qpus and used > ports[qpu]:
                    problems.append(
                        f"{spot}: QPU {qpu} holds {used} ports, budget is {ports[qpu]}"
                    )
                peak_ports = max(peak_ports, used)
            reported_link: list[tuple[QpuEdge, int]] = []
            for edge, count in rnd.link_utilization:
                if (
                    not isinstance(edge, (tuple, list))
                    or len(edge) != 2
                    or any(not _is_integral_index(qpu) for qpu in edge)
                ):
                    problems.append(
                        f"{spot}: link {edge!r} must contain two integer QPU indices"
                    )
                else:
                    reported_link.append(((int(edge[0]), int(edge[1])), count))
                if count > link_cap:
                    problems.append(
                        f"{spot}: link {edge} carries {count}, capacity is {link_cap}"
                    )
                peak_link = max(peak_link, count)

            valid_qpus = all(
                _is_integral_index(qpu) and 0 <= int(qpu) < n_qpus
                for pair in rnd.qpu_pairs
                for qpu in pair
            )
            if not valid_qpus:
                # Checked first, for penalty rounds as well: nothing else about
                # a round can be judged once it names a QPU that does not exist.
                problems.append(
                    f"{spot}: pairs {list(rnd.qpu_pairs)} name a QPU outside the "
                    f"{n_qpus}-QPU architecture"
                )
            elif any(a == b for a, b in rnd.qpu_pairs):
                problems.append(
                    f"{spot}: pairs {list(rnd.qpu_pairs)} name one QPU twice, which "
                    "is not a remote operation"
                )
            elif rnd.unschedulable_ops:
                # A penalty round stands for one operation that could not be
                # placed, and is charged one penalty. It still lists the pair it
                # was going to serve, for diagnostics, so its operands are named
                # twice and count once.
                exact_duration = penalty
                previous_duration = _PENALTY_TICKS
                rounded_duration = _PENALTY_TICKS * rounded_scale
                historical_duration = older_duration = UNSCHEDULABLE_PENALTY
                if rnd.unschedulable_ops != 1 or len(rnd.qpu_pairs) != 1:
                    # Folding operations into one penalty round charges one
                    # penalty for several, or hides a servable one beside an
                    # unservable one.
                    problems.append(
                        f"{spot}: names {len(rnd.qpu_pairs)} pairs for "
                        f"{rnd.unschedulable_ops} unschedulable operations; a "
                        "penalty round stands for exactly one"
                    )
                elif not nothing_serves and all(
                    ports[a] and ports[b] and sp.dist[a][b] < UNREACHABLE_DISTANCE
                    for a, b in rnd.qpu_pairs
                ):
                    problems.append(
                        f"{spot}: is a penalty round for {list(rnd.qpu_pairs)}, which "
                        "a port, a link and a route are there to serve"
                    )
                if any(rnd.qpu_ports_used) or rnd.link_utilization:
                    problems.append(
                        f"{spot}: a penalty round places nothing, but reports ports "
                        f"{list(rnd.qpu_ports_used)} and links "
                        f"{list(rnd.link_utilization)}"
                    )
            elif not rnd.qpu_pairs:
                # The estimator only closes a round once it has placed an
                # operation, so a real round with none can only be padding.
                problems.append(f"{spot}: places no operation but lasts {rnd.duration}")
            elif any(sp.dist[a][b] >= UNREACHABLE_DISTANCE for a, b in rnd.qpu_pairs):
                # No route joins them, so no round can place the operation; the
                # estimator charges it as a penalty round instead.
                problems.append(
                    f"{spot}: places an operation between unreachable QPUs in "
                    f"{list(rnd.qpu_pairs)}; only a penalty round can stand for it"
                )
            else:
                distinct = len({tuple(sorted(pair)) for pair in rnd.qpu_pairs})
                if limits.switch_like and distinct > limits.switch_parallel_links:
                    problems.append(
                        f"{spot}: holds {distinct} distinct QPU pairs, the switch "
                        f"budget is {limits.switch_parallel_links}"
                    )
                expected_ports = [0] * n_qpus
                expected_link: dict[QpuEdge, int] = {}
                exact_duration = rounded_duration = previous_duration = 0
                historical_duration = older_duration = 0.0
                for a, b in rnd.qpu_pairs:
                    expected_ports[a] += 1
                    expected_ports[b] += 1
                    for edge in path_edges(sp, min(a, b), max(a, b)):
                        expected_link[edge] = expected_link.get(edge, 0) + 1
                    hops = sp.dist[a][b]
                    if hops not in costs_by_hops:
                        exact = lat.remote_ticks(
                            hops=hops,
                            classical_ticks=classical_ticks,
                            reconfiguration=reconfig,
                            scale=scale,
                        )
                        rounded = rounded_lat.remote_ticks(
                            hops=hops,
                            classical_ticks=rounded_classical_ticks,
                            reconfiguration=rounded_reconfig,
                            scale=rounded_scale,
                        )
                        previous = rounded_lat.remote_ticks(
                            hops=hops,
                            classical_ticks=legacy_classical_ticks,
                            reconfiguration=rounded_reconfig,
                        )
                        try:
                            historical = rounded_lat._legacy_remote_cost(
                                hops=hops,
                                classical_rtt=classical_eff,
                                reconfiguration=rounded_reconfig,
                            )
                        except ValueError:
                            historical = math.inf
                        older = (
                            hops * rounded_lat.epr_gen
                            + classical_eff
                            + rounded_lat.remote_gate_overhead
                            + rounded_reconfig
                        )
                        costs_by_hops[hops] = (
                            exact,
                            rounded,
                            previous,
                            historical,
                            older,
                        )
                    exact, rounded, previous, historical, older = costs_by_hops[hops]
                    exact_duration = max(exact_duration, exact)
                    rounded_duration = max(rounded_duration, rounded)
                    previous_duration = max(previous_duration, previous)
                    historical_duration = max(historical_duration, historical)
                    older_duration = max(older_duration, older)
                if tuple(expected_ports) != tuple(rnd.qpu_ports_used):
                    problems.append(
                        f"{spot}: reports ports {list(rnd.qpu_ports_used)}, but its "
                        f"pairs consume {expected_ports}"
                    )
                if (
                    len(reported_link) != len(expected_link)
                    or dict(reported_link) != expected_link
                ):
                    problems.append(
                        f"{spot}: reports links {list(rnd.link_utilization)}, but its "
                        f"pairs consume {sorted(expected_link.items())}"
                    )
            durations.append(exact_duration)
            rounded_durations.append(rounded_duration)
            previous_durations.append(previous_duration)
            historical_costs_match &= rnd.duration == historical_duration
            older_costs_match &= rnd.duration == older_duration
            if valid_qpus:
                if mapped is not None:
                    layer_pairs.update((min(a, b), max(a, b)) for a, b in rnd.qpu_pairs)
                else:
                    for a, b in rnd.qpu_pairs:
                        if a != b:
                            layer_operands.update((a, b))
            seen_rounds += 1
            counted += int(rnd.unschedulable_ops) or len(rnd.qpu_pairs)

        seen_remote += counted
        if layer.remote_ops != counted:
            problems.append(
                f"{where}: claims {layer.remote_ops} remote ops, its rounds hold "
                f"{counted}"
            )
        if mapped is None:
            if qubits_per_qpu is None:
                # Owners can expose arbitrary physical ranges. The total
                # width still bounds distinct operands without probing them.
                used = sum(layer_operands.values())
                available = arch.n_phys - used
                if available < 0:
                    problems.append(
                        f"{where}: needs at least {used} distinct physical operands, "
                        f"but the device has {arch.n_phys} physical qubits"
                    )
                capacity_message = (
                    f"the device has {max(available, 0)} physical qubits remaining"
                )
            else:
                for qpu, used in sorted(layer_operands.items()):
                    if used > qubits_per_qpu:
                        problems.append(
                            f"{where}: QPU {qpu} needs at least {used} distinct physical "
                            f"operands, but its physical qubit capacity is {qubits_per_qpu}"
                        )
                occupied = (
                    min(layer_operands.values()) if len(layer_operands) == n_qpus else 0
                )
                available = qubits_per_qpu - occupied
                capacity_message = (
                    f"the largest remaining capacity is {max(available, 0)}"
                )
            if 0 < layer.local_duration and layer.local_duration in local_durations:
                # A representative pair accounts for at least one wire on
                # each endpoint. A local gate must fit on one QPU's other wires.
                required = 1 if layer.local_duration == lat.oneq else 2
                if required > available:
                    qubit_label = "qubit" if required == 1 else "qubits"
                    problems.append(
                        f"{where}: local duration {layer.local_duration} requires a QPU "
                        f"with at least {required} available {qubit_label}, but "
                        f"{capacity_message}"
                    )
    if summary.layers != len(plan.layers):
        problems.append(
            f"summary: claims {summary.layers} layers, the trace has "
            f"{len(plan.layers)}"
        )
    if summary.remote_ops != seen_remote:
        problems.append(
            f"summary: claims {summary.remote_ops} remote ops, the trace holds "
            f"{seen_remote}"
        )
    if summary.remote_rounds != seen_rounds:
        problems.append(
            f"summary: claims {summary.remote_rounds} rounds, the trace has "
            f"{seen_rounds}"
        )
    if summary.peak_link_util != peak_link:
        problems.append(
            f"summary: peak_link_util {summary.peak_link_util}, the trace peaks at "
            f"{peak_link}"
        )
    if summary.peak_qpu_ports_used != peak_ports:
        problems.append(
            f"summary: peak_qpu_ports_used {summary.peak_qpu_ports_used}, the trace "
            f"peaks at {peak_ports}"
        )

    if mapped is not None:
        circuit_layers = list(
            _dag_layer_work(
                mapped, arch, lat, port_count=ports.__getitem__, shortest_paths=sp
            )
        )
        actual = sum(len(pairs) for _local, pairs in circuit_layers)
        if summary.remote_ops != actual:
            problems.append(
                f"summary: accounts for {summary.remote_ops} remote ops, the circuit "
                f"has {actual} operations spanning more than one QPU"
            )
        if len(plan.layers) != len(circuit_layers):
            problems.append(
                f"trace has {len(plan.layers)} layers, the circuit has "
                f"{len(circuit_layers)} DAG layers"
            )
        for index, (layer, pairs, (local, circuit_pairs)) in enumerate(
            zip(plan.layers, traced_pairs, circuit_layers)
        ):
            if pairs != Counter(circuit_pairs):
                problems.append(
                    f"layer {index}: traces QPU pairs {sorted(pairs.elements())}, "
                    f"the circuit uses {sorted(circuit_pairs)}"
                )
            if layer.local_duration != local:
                problems.append(
                    f"layer {index}: local duration is {layer.local_duration}, "
                    f"the circuit's local gates take {local}"
                )

    timing_problems = _topology_timing_problems(plan, round_ticks, scale=scale)
    if timing_problems and not (
        # Previous exact clocks rounded remote inputs. The first of those
        # clocks also rounded effective RTT before accumulating it.
        (
            rounded_inputs
            and not _topology_timing_problems(
                plan, rounded_round_ticks, scale=rounded_scale
            )
        )
        or (
            legacy_classical_ticks * rounded_scale != rounded_classical_ticks
            and not _topology_timing_problems(plan, previous_round_ticks)
        )
        or (
            (historical_costs_match or older_costs_match)
            and _matches_historical_topology_timing(
                plan, allow_separately_rounded_ends=older_costs_match
            )
        )
    ):
        problems.extend(timing_problems)
    return tuple(problems)


def _cross_qpu_operation_indices(
    mapped: QuantumCircuit, arch: MultiQPUArchitecture
) -> set[int]:
    """Instruction indices of the operations that span more than one QPU."""
    qindex, phys_to_qpu = _qubit_qpu_indices(mapped, arch)
    indices: set[int] = set()
    for index, instruction in enumerate(mapped.data):
        if (
            len(instruction.qubits) < 2
            or is_directive(instruction.operation)
            or _is_timing_noop(instruction.operation)
        ):
            continue
        qpus = _instruction_qpus(instruction.qubits, qindex, phys_to_qpu)
        if _first_remote_partner(qpus) is not None:
            indices.add(index)
    return indices


# ---------------------------------------------------------------------------
# Entanglement-aware event-driven scheduling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntanglementScheduleSummary:
    """Makespan and resource usage under an aggregated entanglement plan.

    Attributes
    ----------
    makespan:
        End of the last activity on any qubit, comm port, or link.
    epr_pairs:
        EPR pairs requested by the plan, counting two per teleport block.
    entanglement_time:
        Total wall time links spend distributing entanglement, summed over
        links. Divided by ``makespan`` it gives average interconnect occupancy.
    unschedulable_gates:
        Cross-QPU gates that no port/link budget could serve. Each is charged
        :data:`UNSCHEDULABLE_PENALTY` so infeasible designs stay comparable
        rather than raising.
    peak_ports_in_use:
        Per QPU, the largest number of comm ports occupied at any instant. Never
        exceeds the QPU's port budget.
    port_busy_time / qpu_busy_time:
        Per QPU, total comm-port occupancy and total local gate time. Both are
        summed over transactions and gates respectively, so either can exceed the
        makespan: a QPU holds several ports at once and runs gates on disjoint
        qubits concurrently, and every one of those is counted.
    link_busy_time:
        Per inter-QPU link, total occupancy, sorted by link.
    """

    makespan: float
    blocks: int
    epr_pairs: int
    remote_gates: int
    unschedulable_gates: int
    entanglement_time: float
    peak_ports_in_use: tuple[int, ...]
    port_busy_time: tuple[float, ...]
    qpu_busy_time: tuple[float, ...]
    link_busy_time: tuple[tuple[QpuEdge, float], ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-ready representation of the summary."""
        return {
            "makespan": _json_ready_nonnegative_float(
                self.makespan, label="entanglement.makespan"
            ),
            "blocks": _json_ready_nonnegative_int(
                self.blocks, label="entanglement.blocks"
            ),
            "epr_pairs": _json_ready_nonnegative_int(
                self.epr_pairs, label="entanglement.epr_pairs"
            ),
            "remote_gates": _json_ready_nonnegative_int(
                self.remote_gates, label="entanglement.remote_gates"
            ),
            "unschedulable_gates": _json_ready_nonnegative_int(
                self.unschedulable_gates, label="entanglement.unschedulable_gates"
            ),
            "entanglement_time": _json_ready_nonnegative_float(
                self.entanglement_time, label="entanglement.entanglement_time"
            ),
            "peak_ports_in_use": [
                _json_ready_nonnegative_int(
                    value, label=f"entanglement.peak_ports_in_use[{index}]"
                )
                for index, value in enumerate(self.peak_ports_in_use)
            ],
            "port_busy_time": [
                _json_ready_nonnegative_float(
                    value, label=f"entanglement.port_busy_time[{index}]"
                )
                for index, value in enumerate(self.port_busy_time)
            ],
            "qpu_busy_time": [
                _json_ready_nonnegative_float(
                    value, label=f"entanglement.qpu_busy_time[{index}]"
                )
                for index, value in enumerate(self.qpu_busy_time)
            ],
            "link_busy_time": [
                {
                    "edge": _json_ready_pair(
                        edge, label=f"entanglement.link_busy_time[{index}].edge"
                    ),
                    "busy": _json_ready_nonnegative_float(
                        busy, label=f"entanglement.link_busy_time[{index}].busy"
                    ),
                }
                for index, (edge, busy) in enumerate(self.link_busy_time)
            ],
        }


_STANDARD_EXPECTED_EPR_TIME = LatencyModel.expected_epr_time


class _EntanglementClock:
    """An integer grid shared by gate, expected distribution, and message times."""

    def __init__(
        self,
        cfg: MultiQPUConfig,
        model: LatencyModel,
        lat: _ValidatedLatencyValues,
        *,
        round_custom_distribution: bool = False,
    ) -> None:
        probability = validate_epr_success_prob(model.epr_success_prob)
        expected_epr = model.expected_epr_time
        if getattr(expected_epr, "__func__", None) is _STANDARD_EXPECTED_EPR_TIME:
            self._custom_distribution = None
            success, attempt_scale = probability.as_integer_ratio()
            distribution = _time_ticks(lat.epr_gen) * attempt_scale
        else:
            self._custom_distribution = expected_epr
            distribution, success = 0, 1
        self._validate_distribution = (
            validate_nonnegative_finite_float
            if round_custom_distribution
            else _validate_latency_coefficient
        )
        divisor = math.gcd(distribution, success)
        epr_scale = success // divisor
        classical, classical_scale = _effective_classical_rtt_tick_ratio(cfg, lat)
        self.scale = math.lcm(epr_scale, classical_scale)
        self.distribute_per_hop = distribution // divisor * (self.scale // epr_scale)
        self.classical = classical * (self.scale // classical_scale)

    def distribution(self, hops: int) -> int:
        if self._custom_distribution is None:
            return hops * self.distribute_per_hop
        modeled = self._validate_distribution(
            self._custom_distribution(hops), label="expected EPR time"
        )
        return self.ticks(modeled)

    def ticks(self, duration: int | float) -> int:
        return _time_ticks(duration) * self.scale

    def time(self, ticks: int, *, label: str = "schedule makespan") -> float:
        return _float_time(ticks, label=label, scale=self.scale)

    def audit_time(self, ticks: int) -> float:
        return _audit_time(ticks, scale=self.scale)


class _ResourcePool:
    """A fixed set of interchangeable servers tracked by next-free time.

    ``acquire`` returns the earliest time any server frees up and removes it
    from the pool; ``release`` returns it with a new free time. Holding a server
    across many instructions is what lets a cat copy pin a comm port for its
    whole window.
    """

    __slots__ = ("_free", "capacity")

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._free: list[int] = [0] * capacity

    def available(self) -> bool:
        return bool(self._free)

    def acquire(self) -> int:
        return heapq.heappop(self._free)

    def release(self, free_at: int) -> None:
        heapq.heappush(self._free, free_at)

    def horizon(self) -> int:
        return max(self._free, default=0)


@dataclass
class _BlockRuntime:
    """Mutable schedule state for one in-flight communication block."""

    ready: int = 0
    port_start: int = 0
    host_available_at: int = 0
    distribution: int = 0
    edges: tuple[QpuEdge, ...] = ()
    holds_port: bool = False
    feasible: bool = True


def _needs_host_port_reservation(
    block: RemoteBlock, setup_time: int, gate_time: int
) -> bool:
    return bool(setup_time or gate_time or block.start_index != block.end_index)


def _routable_schedule_blocks(
    blocks: Sequence[RemoteBlock], sp: QpuShortestPaths, link_capacity: int
) -> Sequence[RemoteBlock]:
    """Keep transfers only for gates that can gather all their operands."""
    return _filter_unroutable_blocks(
        blocks,
        lambda source, host: link_capacity > 0
        and sp.dist[source][host] < UNREACHABLE_DISTANCE,
    )


def estimate_entanglement_schedule(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
    *,
    plan: AggregationPlan | None = None,
    ports_per_qpu: int | Sequence[int] | None = None,
) -> EntanglementScheduleSummary:
    """Schedule a mapped circuit as an entanglement-resource-constrained system.

    How this differs from the other estimators
    ------------------------------------------
    :func:`estimate_parallel_makespan_layered` and
    :func:`estimate_parallel_makespan_topology` slice the circuit into DAG layers
    and charge each layer its slowest operation. That imposes a global barrier
    between layers, which over-serialises a machine whose QPUs only ever
    synchronise on shared qubits, and it charges one entanglement transaction per
    cross-QPU gate.

    This estimator instead runs an as-soon-as-possible list schedule in program
    order against explicit resources:

    - one timeline per physical qubit, so independent QPUs drift apart freely;
    - one per classical bit, so feedforward waits for the measurement it reads
      even when that measurement ran on another QPU;
    - a pool of communication ports sized for each QPU. The host holds a port
      for the full block, while the root QPU needs one for establishment and
      for the return distribution of a teleport;
    - ``link_capacity`` channels on every inter-QPU link along the routed path;
    - hop-scaled, probabilistic entanglement distribution
      (:meth:`quport.config.LatencyModel.expected_epr_time`).

    Gates are grouped by :func:`quport.aggregation.aggregate_remote_operations`,
    so a run of gates sharing one root and one remote QPU costs a single EPR pair
    and a single protocol setup. An unroutable gate incurs only its penalty.
    The block and EPR counts describe the requested plan.

    Parameters
    ----------
    plan:
        A pre-computed aggregation plan. When omitted, one is built with the
        architecture's own port budget. A supplied plan's routable blocks
        must fit the budget the schedule uses.
    ports_per_qpu:
        Override the comm-port budget, matching the parameter of
        :func:`quport.aggregation.aggregate_remote_operations`. Passing a large
        value measures the port-unconstrained makespan.

    Raises
    ------
    ValueError
        If the routable blocks need more comm ports on some QPU at once than the
        schedule's budget allows: more live cat copies than it has ports, or no
        port left over for the entangler of a block rooted there.

    Returns
    -------
    EntanglementScheduleSummary
    """
    lat = _validate_schedule_inputs(arch, model, exact_gate_costs=True)
    cfg = arch.cfg
    clock = _EntanglementClock(cfg, model, lat)
    n_qpus = cfg.n_qpus
    qindex, phys_to_qpu = _qubit_qpu_indices(mapped, arch)
    n_phys = len(mapped.qubits)

    ports = _normalized_port_budget(ports_per_qpu, arch)
    link_cap = _validated_nonnegative_int(
        getattr(cfg, "link_capacity", 1), label="link_capacity"
    )

    supplied = plan is not None
    if plan is None:
        plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=ports)
    else:
        _require_schedule_plan_for(plan, mapped, arch, ports)

    sp = arch._validated_qpu_shortest_paths()
    oneq = clock.ticks(lat.oneq)
    twoq = clock.ticks(lat.twoq)
    swap = clock.ticks(lat.swap)
    overhead = clock.ticks(lat.remote_gate_overhead)
    penalty = _PENALTY_TICKS * clock.scale

    blocks = _routable_schedule_blocks(plan.blocks, sp, link_cap)
    if supplied and (problem := _schedule_plan_port_problem(plan, blocks, ports)):
        raise ValueError(problem)
    runtime = [_BlockRuntime() for _ in blocks]
    # Blocks established and not yet released, by root. A gate a block serves
    # runs on the cat copy's timeline, not the root's, so a barrier over the
    # root has to reach the copy through these.
    open_blocks: dict[int, set[int]] = {}
    starts: dict[int, list[int]] = {}
    members: dict[int, list[int]] = {}
    ends: dict[int, list[int]] = {}
    for ordinal, block in enumerate(blocks):
        starts.setdefault(block.start_index, []).append(ordinal)
        ends.setdefault(block.end_index, []).append(ordinal)
        for gate_index in block.gate_indices:
            members.setdefault(gate_index, []).append(ordinal)

    qubit_ready = [0] * n_phys
    classical_ready: dict[Any, int] = {}
    # A pool never serves more than two acquisitions per block: the host takes
    # one port, the source uses one per trip, and each link one per distribution.
    # A teleport makes two trips. An untouched server is always the
    # earliest free, so servers beyond that many are never reached. Capping
    # there keeps a huge budget, the documented way to remove a constraint,
    # from allocating one slot per server, and changes no result.
    pool_cap = 2 * len(blocks)
    port_pools = [_ResourcePool(min(ports[qpu], pool_cap)) for qpu in range(n_qpus)]
    link_pools: dict[QpuEdge, _ResourcePool] = {}
    link_busy: dict[QpuEdge, int] = {}
    port_intervals: list[list[tuple[int, int]]] = [[] for _ in range(n_qpus)]
    qpu_work = [0] * n_qpus
    unschedulable = 0
    remote_gates = 0

    def link_pool(edge: QpuEdge) -> _ResourcePool:
        pool = link_pools.get(edge)
        if pool is None:
            pool = _ResourcePool(min(link_cap, pool_cap))
            link_pools[edge] = pool
        return pool

    def free_port(qpu: int, start: int, finish: int, *, available_at: int) -> None:
        # An empty interval leaves the port free at its previous time, even
        # when this zero-width reservation needed to wait for a late gate.
        port_pools[qpu].release(finish if finish > start else available_at)
        port_intervals[qpu].append((start, finish))

    def reserve_links(edges: tuple[QpuEdge, ...], earliest: int, duration: int) -> int:
        """Occupy one channel per edge for ``duration``.

        Returns the actual start, which can be later than ``earliest`` when
        a link along the path is saturated.
        """
        if not duration:
            # A transfer with no elapsed time has no interval that could
            # overlap another reservation. Retain the route in the summary.
            for edge in edges:
                link_busy.setdefault(edge, 0)
            return earliest

        held: list[tuple[QpuEdge, _ResourcePool]] = []
        start = earliest
        for edge in edges:
            pool = link_pool(edge)
            start = max(start, pool.acquire())
            held.append((edge, pool))
        finish = start + duration
        for edge, pool in held:
            pool.release(finish)
            link_busy[edge] = link_busy.get(edge, 0) + duration
        return start

    def establish(ordinal: int, gate_duration: int) -> None:
        block = blocks[ordinal]
        state = runtime[ordinal]
        source = block.root_qpu
        host = block.remote_qpu
        hops = sp.dist[source][host]
        root_ready = qubit_ready[block.root_phys]
        open_blocks.setdefault(block.root_phys, set()).add(ordinal)

        if not port_pools[host].available() or not port_pools[source].available():
            state.feasible = False
            state.ready = root_ready
            # The gates this block would have served are counted, and charged
            # the penalty, where they are reached: once per gate, as for a gate
            # the aggregator could not serve at all, so an operation gathered by
            # several blocks -- a wide gate needing one teleport per foreign
            # operand -- counts once, not once per block.
            return

        state.distribution = clock.distribution(hops)
        state.edges = tuple(path_edges(sp, source, host))

        # Distribute the pair, then run the entangler (a local CX, a Z-basis
        # measurement, and one classical message) plus the protocol overhead.
        distribute = state.distribution
        setup_time = distribute + clock.classical + overhead
        if not _needs_host_port_reservation(block, setup_time, gate_duration):
            # The entire protocol can happen when the gate's inputs are
            # ready, including any other blocks that gather this gate.
            # Preserve the route without occupying a host interval.
            state.ready = reserve_links(state.edges, root_ready, 0)
            return

        host_port = port_pools[host].acquire()
        # Plan validation still requires a source port. When setup takes no
        # time, the source has no occupancy interval to schedule.
        source_port = port_pools[source].acquire() if setup_time else None
        earliest = max(root_ready, host_port, source_port or 0)
        start = reserve_links(state.edges, earliest, distribute)
        ready = start + setup_time

        state.ready = ready
        state.port_start = start
        state.host_available_at = host_port
        state.holds_port = True
        if source_port is not None:
            free_port(source, start, ready, available_at=source_port)
        qubit_ready[block.root_phys] = ready

    def release(ordinal: int) -> None:
        block = blocks[ordinal]
        state = runtime[ordinal]
        host = block.remote_qpu
        open_blocks.get(block.root_phys, set()).discard(ordinal)

        if not state.feasible:
            qubit_ready[block.root_phys] = max(
                qubit_ready[block.root_phys], state.ready
            )
            return

        if block.protocol == "teleport":
            # Keep the host port and take a receiver port on the root QPU for
            # the second distribution, just as the outward trip needs both.
            source = block.root_qpu
            distribute = state.distribution
            return_time = distribute + clock.classical
            source_ready = port_pools[source].acquire() if return_time else None
            start = reserve_links(
                state.edges, max(state.ready, source_ready or 0), distribute
            )
            finish = start + return_time
            if source_ready is not None:
                free_port(source, start, finish, available_at=source_ready)
        else:
            # Cat-disentangler: an X-basis measurement plus one classical message.
            finish = state.ready + clock.classical

        qubit_ready[block.root_phys] = max(qubit_ready[block.root_phys], finish)
        if state.holds_port:
            free_port(
                host, state.port_start, finish, available_at=state.host_available_at
            )
            state.holds_port = False

    for index, instruction in enumerate(mapped.data):
        operation = instruction.operation
        if _is_timing_noop(operation):
            continue
        qubits = [qindex[qubit] for qubit in instruction.qubits]
        wires = _classical_wires(instruction)
        after = max((classical_ready.get(wire, 0) for wire in wires), default=0)

        if not qubits and not isinstance(operation, Barrier):
            # A classical store, or a block acting on classical data only,
            # takes no time on any qubit but carries data: whatever reads what
            # it writes waits for what it read.
            for wire in wires:
                classical_ready[wire] = after
            continue

        if is_directive(operation):
            # A barrier with no qubits spans them all.
            targets = qubits if qubits else list(range(n_phys))
            copies = [
                ordinal for qubit in targets for ordinal in open_blocks.get(qubit, ())
            ]
            if targets:
                sync = max(
                    [qubit_ready[qubit] for qubit in targets]
                    + [runtime[ordinal].ready for ordinal in copies]
                )
                for qubit in targets:
                    qubit_ready[qubit] = sync
                for ordinal in copies:
                    runtime[ordinal].ready = sync
            continue

        ordinals = members.get(index)
        if ordinals is not None:
            duration = swap if _is_native_swap(operation) else twoq
            for ordinal in starts.get(index, ()):
                establish(ordinal, duration)
            remote_gates += 1
            host = blocks[ordinals[0]].remote_qpu
            if any(not runtime[ordinal].feasible for ordinal in ordinals):
                # Charged like a gate no block serves: the penalty, on every
                # operand, once for this gate however many blocks gather it.
                unschedulable += 1
                start = max(
                    [runtime[ordinal].ready for ordinal in ordinals]
                    + [qubit_ready[qubit] for qubit in qubits]
                    + [after]
                )
                finish = start + penalty
                for ordinal in ordinals:
                    runtime[ordinal].ready = finish
                for qubit in qubits:
                    qubit_ready[qubit] = finish
                for wire in wires:
                    classical_ready[wire] = finish
                for ordinal in ends.get(index, ()):
                    release(ordinal)
                continue
            roots = {blocks[ordinal].root_phys for ordinal in ordinals}
            start = max(
                [runtime[ordinal].ready for ordinal in ordinals]
                + [qubit_ready[qubit] for qubit in qubits if qubit not in roots]
                + [after]
            )
            finish = start + duration
            for ordinal in ordinals:
                runtime[ordinal].ready = finish
            for qubit in qubits:
                if qubit not in roots:
                    qubit_ready[qubit] = finish
            for wire in wires:
                classical_ready[wire] = finish
            qpu_work[host] += duration

            for ordinal in ends.get(index, ()):
                release(ordinal)
            continue

        qpus = {phys_to_qpu[qubit] for qubit in qubits}
        if len(qpus) > 1:
            # A cross-QPU gate the aggregator could not serve at all.
            remote_gates += 1
            unschedulable += 1
            start = max([qubit_ready[qubit] for qubit in qubits] + [after])
            finish = start + penalty
            for qubit in qubits:
                qubit_ready[qubit] = finish
            for wire in wires:
                classical_ready[wire] = finish
            continue

        qpu = phys_to_qpu[qubits[0]]
        if len(qubits) == 1:
            duration = oneq
        elif _is_native_swap(operation):
            duration = swap
        else:
            duration = twoq
        # An explicit delay also waits for the qubit's live cat copies and
        # holds them until the delay finishes. Proven zero delays are skipped.
        delay_copies = (
            open_blocks.get(qubits[0], ()) if isinstance(operation, Delay) else ()
        )
        start = max(
            [qubit_ready[qubit] for qubit in qubits]
            + [runtime[ordinal].ready for ordinal in delay_copies]
            + [after]
        )
        finish = start + duration
        for qubit in qubits:
            qubit_ready[qubit] = finish
        for ordinal in delay_copies:
            runtime[ordinal].ready = finish
        for wire in wires:
            classical_ready[wire] = finish
        qpu_work[qpu] += duration

    # Any block still holding a port ran past the end of the instruction list.
    for ordinal, state in enumerate(runtime):
        if state.holds_port:
            release(ordinal)

    makespan = max(qubit_ready, default=0)
    for pool in port_pools:
        makespan = max(makespan, pool.horizon())
    for pool in link_pools.values():
        makespan = max(makespan, pool.horizon())

    return EntanglementScheduleSummary(
        makespan=clock.time(makespan),
        blocks=len(plan.blocks),
        epr_pairs=plan.epr_pairs,
        remote_gates=remote_gates,
        unschedulable_gates=unschedulable,
        entanglement_time=clock.time(
            sum(link_busy.values()), label="entanglement time"
        ),
        peak_ports_in_use=tuple(
            _peak_overlap(intervals) for intervals in port_intervals
        ),
        port_busy_time=tuple(
            clock.time(
                sum(finish - start for start, finish in intervals),
                label="port busy time",
            )
            for intervals in port_intervals
        ),
        qpu_busy_time=tuple(
            clock.time(work, label="QPU busy time") for work in qpu_work
        ),
        link_busy_time=tuple(
            (edge, clock.time(busy, label="link busy time"))
            for edge, busy in sorted(link_busy.items())
        ),
    )


# Allow for rounding distribution, classical overlap, and phase additions
# when earlier schedulers accumulated their clock in floats.
_SETUP_ROUNDING_STEPS = 6
_RETURN_ROUNDING_STEPS = 5


@dataclass(frozen=True)
class _AuditBlockTimes:
    distribution: int
    setup: int
    return_time: int
    setup_floor: int
    return_floor: int
    edges: tuple[QpuEdge, ...]
    source_qpu: int
    host_qpu: int


@dataclass(frozen=True, slots=True)
class _HoldResourceEvent:
    index: int
    parents: tuple[int, ...]
    edges: tuple[QpuEdge, ...] = ()
    distribution: int = 0
    port_qpu: int | None = None
    port_duration: int = 0
    receiving_copy: int | None = None
    active_copies: frozenset[int] = frozenset()


class _HostHoldChains:
    """Lower bounds on elapsed dependency work between a copy's first and last uses."""

    def __init__(
        self,
        blocks: Sequence[RemoteBlock],
        clock: _EntanglementClock,
        *,
        enabled: bool,
        link_capacity: int,
        port_capacities: Sequence[int],
    ) -> None:
        self.bounds = [(0, 0)] * len(blocks)
        self.link_bounds = [(0, 0)] * len(blocks)
        self.source_port_bounds = [(0, 0)] * len(blocks)
        self.receiver_port_bounds = [(0, 0)] * len(blocks)
        self._starts: dict[int, list[int]] = {}
        self._ends: dict[int, int] = {}
        self._by_wire: dict[int | _ClassicalWire, dict[int, tuple[int, int]]] = {}
        self._events: list[_HoldResourceEvent] = []
        self._event_on_wire: dict[int | _ClassicalWire, int] = {}
        self._copies_over_port_event: dict[int, list[int]] = {}
        self._first_gates: dict[int, tuple[int, int]] = {}
        self._receiver_starts: dict[int, tuple[int, int, frozenset[int]]] = {}
        self._clock = clock
        self._link_capacity = link_capacity
        self._port_capacities = port_capacities
        self._blocks = blocks
        if enabled:
            for ordinal, block in enumerate(blocks):
                if block.start_index != block.end_index:
                    self._ends[ordinal] = block.end_index
                    self._starts.setdefault(block.start_index, []).append(ordinal)

    def _write_event(self, wire: int | _ClassicalWire, event: int | None) -> None:
        if event is None:
            self._event_on_wire.pop(wire, None)
        else:
            self._event_on_wire[wire] = event

    def _join_events(
        self, index: int, wires: Sequence[int | _ClassicalWire]
    ) -> int | None:
        if not self._event_on_wire:
            return None
        parents = tuple(
            dict.fromkeys(
                self._event_on_wire[wire]
                for wire in wires
                if wire in self._event_on_wire
            )
        )
        if len(parents) < 2:
            return parents[0] if parents else None
        self._events.append(_HoldResourceEvent(index, parents))
        return len(self._events) - 1

    def _resource_event(
        self,
        index: int,
        wire: int,
        timing: _AuditBlockTimes | None,
        duration: int,
        copies: dict[int, tuple[int, int]],
    ) -> int | None:
        previous = self._event_on_wire.get(wire)
        if not copies:
            return None
        if timing is None:
            return previous
        distribution = timing.distribution if self._link_capacity else 0
        source_duration = duration if self._port_capacities else 0
        if not (distribution or source_duration):
            return previous
        parents = (previous,) if previous is not None else ()
        self._events.append(
            _HoldResourceEvent(
                index=index,
                parents=parents,
                edges=timing.edges,
                distribution=distribution,
                port_qpu=timing.source_qpu,
                port_duration=source_duration,
                active_copies=frozenset(copies),
            )
        )
        return len(self._events) - 1

    def _port_work_bound(
        self, windows_by_qpu: dict[int, Counter[int]], host: int, steps_per_round: int
    ) -> tuple[int, int]:
        bound = (0, 0)
        for qpu, windows in windows_by_qpu.items():
            # The held copy takes one port throughout this work on its host.
            capacity = self._port_capacities[qpu] - int(qpu == host)
            if 0 < capacity < windows.total():
                work, rounds = _resource_window_floor(windows, capacity, self._clock)
                bound = max(bound, (work, rounds * steps_per_round))
        return bound

    def _resource_work_bounds(
        self, ordinal: int, event: int, last_gate: int
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        first_index, first_gate = self._first_gates[ordinal]
        host = self._blocks[ordinal].remote_qpu
        link_windows: dict[QpuEdge, Counter[int]] = {}
        source_windows: dict[int, Counter[int]] = {}
        receiver_windows: dict[int, Counter[int]] = {}
        pending = [event]
        visited: set[int] = set()
        while pending:
            event = pending.pop()
            if event in visited:
                continue
            visited.add(event)
            node = self._events[event]
            if node.index < first_index:
                continue
            if ordinal in node.active_copies:
                if node.distribution:
                    for edge in node.edges:
                        link_windows.setdefault(edge, Counter())[node.distribution] += 1
                if node.port_qpu is not None and node.port_duration:
                    windows = (
                        source_windows
                        if node.receiving_copy is None
                        else receiver_windows
                    )
                    windows.setdefault(node.port_qpu, Counter())[
                        node.port_duration
                    ] += 1
                    if node.port_qpu == host:
                        # This reservation lies inside the hold, so it needs
                        # its own port while this copy still occupies one.
                        self._copies_over_port_event.setdefault(event, []).append(
                            ordinal
                        )
            pending.extend(node.parents)
        link_bound = max(
            (
                _resource_window_floor(edge_windows, self._link_capacity, self._clock)
                for edge_windows in link_windows.values()
                if edge_windows.total() > self._link_capacity
            ),
            default=(0, 0),
        )
        source_bound = self._port_work_bound(
            source_windows, host, _SETUP_ROUNDING_STEPS
        )
        # Source and receiver reservations consume the same QPU port pool.
        for qpu, receiver_slots in receiver_windows.items():
            source_slots = source_windows.get(qpu)
            if source_slots is not None:
                receiver_slots.update(source_slots)
        receiver_bound = self._port_work_bound(
            receiver_windows, host, _SETUP_ROUNDING_STEPS + 1
        )

        def with_endpoint_gates(bound: tuple[int, int]) -> tuple[int, int]:
            work, steps = bound
            if not work:
                return 0, 0
            # Required work follows the first gate and reaches the last, so
            # neither endpoint can overlap it.
            return work + first_gate + last_gate, steps + int(first_gate > 0) + int(
                last_gate > 0
            )

        return (
            with_endpoint_gates(link_bound),
            with_endpoint_gates(source_bound),
            with_endpoint_gates(receiver_bound),
        )

    def port_overlap_bounds(
        self,
    ) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
        peaks: list[tuple[int, int, int]] = []
        shared_windows: dict[frozenset[int], Counter[int]] = {}
        sources_by_host: dict[int, dict[frozenset[int], _HoldResourceEvent]] = {}
        receivers_by_host: dict[int, dict[frozenset[int], _HoldResourceEvent]] = {}
        for event, ordinals in self._copies_over_port_event.items():
            host = self._blocks[ordinals[0]].remote_qpu
            reservation = self._events[event]
            duration = reservation.port_duration
            peaks.append((host, duration, len(ordinals) + 1))
            if len(ordinals) > 1:
                copies = frozenset(ordinals)
                shared_windows.setdefault(copies, Counter())[duration] += 1
                pools = (
                    sources_by_host
                    if reservation.receiving_copy is None
                    else receivers_by_host
                )
                representatives = pools.setdefault(host, {})
                previous = representatives.get(copies)
                if previous is None or duration > previous.port_duration:
                    representatives[copies] = reservation

        common_windows = {
            copies: windows.copy() for copies, windows in shared_windows.items()
        }
        copy_groups = Counter(
            ordinal for copies in shared_windows for ordinal in copies
        )
        anchored_groups: dict[int, list[frozenset[int]]] = {}
        for copies in shared_windows:
            anchor = min(copies, key=copy_groups.__getitem__)
            anchored_groups.setdefault(anchor, []).append(copies)
        for copies, windows in shared_windows.items():
            # When another copy joins a reservation, the original copies
            # are still pinned for its whole interval. A single anchor per
            # observed group counts each additional window only once.
            for ordinal in copies:
                for common in anchored_groups.get(ordinal, ()):
                    if common < copies:
                        common_windows[common].update(windows)

        shared_work = [(0, 0)] * len(self._blocks)

        def record_work(
            copies: frozenset[int], windows: Counter[int], capacity: int
        ) -> None:
            if 0 < capacity < windows.total():
                work, rounds = _resource_window_floor(windows, capacity, self._clock)
                bound = (work, rounds * (_SETUP_ROUNDING_STEPS + 1))
                for ordinal in copies:
                    shared_work[ordinal] = max(shared_work[ordinal], bound)

        for copies, windows in common_windows.items():
            host = self._blocks[next(iter(copies))].remote_qpu
            record_work(copies, windows, self._port_capacities[host] - len(copies))

        def record_serial_windows(
            host: int, representatives: dict[frozenset[int], _HoldResourceEvent]
        ) -> None:
            capacity = self._port_capacities[host]
            common = frozenset[int]()
            selected: list[tuple[frozenset[int], int]] = []
            serial: Counter[int] = Counter()
            for copies, reservation in sorted(
                representatives.items(),
                key=lambda item: (-item[1].port_duration, tuple(sorted(item[0]))),
            ):
                remaining = common & copies if selected else copies
                receiver = reservation.receiving_copy
                occupied_copies = copies if receiver is None else copies | {receiver}
                own_source = int(receiver is None)
                # A receiving copy may also enclose another reservation.
                # Count its host port once in the union of occupied copies.
                if remaining and all(
                    len(occupied_copies | other_copies) + own_source + other_source
                    > capacity
                    for other_copies, other_source in selected
                ):
                    common = remaining
                    selected.append((occupied_copies, own_source))
                    serial[reservation.port_duration] += 1
            record_work(common, serial, 1)

        for host, sources in sources_by_host.items():
            record_serial_windows(host, sources)
        for host, receivers in receivers_by_host.items():
            # Keep the source-only proof even if a longer receiver changes
            # the representative chosen for its group in the combined proof.
            combined = sources_by_host.get(host, {}).copy()
            for copies, reservation in receivers.items():
                previous = combined.get(copies)
                if (
                    previous is None
                    or reservation.port_duration > previous.port_duration
                ):
                    combined[copies] = reservation
            record_serial_windows(host, combined)
        return peaks, shared_work

    def establish(
        self,
        index: int,
        root: int,
        copy: int,
        duration: int,
        timing: _AuditBlockTimes | None,
    ) -> None:
        if not self._ends:
            return
        steps = _SETUP_ROUNDING_STEPS * int(duration > 0)
        # Both wires must wait for setup after the physical root is ready.
        ready = {
            ordinal: (elapsed + duration, count + steps)
            for ordinal, (elapsed, count) in self._by_wire.get(root, {}).items()
            if index <= self._ends[ordinal]
        }
        self._by_wire[root] = ready
        self._by_wire[copy] = ready
        event = self._resource_event(index, root, timing, duration, ready)
        if timing is not None and self._port_capacities and ready:
            self._receiver_starts[copy] = timing.host_qpu, duration, frozenset(ready)
        self._write_event(root, event)
        self._write_event(copy, event)

    def release(
        self,
        index: int,
        root: int,
        copy: int,
        duration: int,
        timing: _AuditBlockTimes | None,
    ) -> None:
        if not self._ends:
            return
        steps = _RETURN_ROUNDING_STEPS * int(duration > 0)
        ready = {
            ordinal: bound
            for ordinal, bound in self._by_wire.get(root, {}).items()
            if index < self._ends[ordinal]
        }
        # Return or disentanglement follows the copy's work. It can overlap
        # independent work on the physical root, so extend only the copy path.
        copy_paths = {
            ordinal: (elapsed + duration, count + steps)
            for ordinal, (elapsed, count) in self._by_wire.pop(copy, {}).items()
            if index < self._ends[ordinal]
        }
        for ordinal, bound in copy_paths.items():
            ready[ordinal] = max(bound, ready.get(ordinal, (0, 0)))
        self._by_wire[root] = ready
        event = self._resource_event(index, copy, timing, duration, copy_paths)
        self._write_event(copy, event)
        self._write_event(
            root, self._join_events(index, (root, copy)) if ready else None
        )
        self._write_event(copy, None)

    def advance(
        self,
        index: int,
        qubits: Sequence[int],
        classical_wires: Sequence[_ClassicalWire],
        duration: int,
        ending_copies: Iterable[tuple[int, int]] = (),
    ) -> None:
        if not self._ends:
            return
        wires = (*qubits, *classical_wires)
        preceding: dict[int, tuple[int, int]] = {
            ordinal: (0, 0) for ordinal in self._starts.get(index, ())
        }
        if self._link_capacity or self._port_capacities:
            for ordinal in preceding:
                self._first_gates[ordinal] = index, duration
        for wire in wires:
            for ordinal, path in self._by_wire.get(wire, {}).items():
                if index <= self._ends[ordinal]:
                    preceding[ordinal] = max(path, preceding.get(ordinal, (0, 0)))
        event = self._join_events(index, wires) if preceding else None
        following: dict[int, tuple[int, int]] = {}
        for ordinal, (elapsed, steps) in preceding.items():
            bound = elapsed + duration, steps + int(duration > 0)
            if index == self._ends[ordinal]:
                if event is not None:
                    (
                        self.link_bounds[ordinal],
                        self.source_port_bounds[ordinal],
                        self.receiver_port_bounds[ordinal],
                    ) = self._resource_work_bounds(ordinal, event, duration)
                self.bounds[ordinal] = bound
            else:
                following[ordinal] = bound
        # A receiver stays reserved from setup through its last served gate.
        # Gate outputs carry that completed prefix to dependent instructions.
        # Return work can continue after these outputs are ready.
        for copy, receiving_ordinal in ending_copies:
            receiver = self._receiver_starts.pop(copy, None)
            if receiver is None:
                continue
            qpu, setup, origins = receiver
            active = origins.intersection(following)
            if (setup or duration) and active:
                self._events.append(
                    _HoldResourceEvent(
                        index=index,
                        parents=(event,) if event is not None else (),
                        port_qpu=qpu,
                        port_duration=setup + duration,
                        receiving_copy=receiving_ordinal,
                        active_copies=active,
                    )
                )
                event = len(self._events) - 1
        # Each operand leaves the instruction with the strongest incoming chain.
        # Wires share this snapshot and discard completed chains on next use.
        for wire in wires:
            self._by_wire[wire] = following
            self._write_event(wire, event if following else None)


@dataclass(frozen=True)
class _GateWork:
    qubit_load: list[int]
    local_work: list[int]
    local_counts: list[int]
    remote: list[tuple[int, list[int]]]
    remote_host_work: dict[int, tuple[tuple[int, ...], int]]
    host_operands: dict[int, tuple[int, ...]]
    local_host_times: dict[int, tuple[int, int]]
    dependency_floor: int
    rounding_steps: int
    block_delays: list[int]
    block_scoped_holds: list[tuple[int, int]]
    block_dependency_holds: list[tuple[int, int]]
    block_link_holds: list[tuple[int, int]]
    block_source_port_holds: list[tuple[int, int]]
    block_receiver_port_holds: list[tuple[int, int]]
    block_shared_port_work: list[tuple[int, int]]
    port_overlap_windows: list[tuple[int, int, int]]
    block_starts: list[tuple[int, int]]
    block_preparation: list[tuple[int, int]]
    block_returns: list[tuple[int, int]]
    block_local_tails: list[tuple[int, int]]
    global_barriers: list[int]
    scoped_barriers: list[tuple[int, list[int]]]
    phase_bounds: list[tuple[int, int]]
    local_phase_work: dict[int, dict[int, tuple[int, int]]]


def _local_work_after_release(
    blocks: Sequence[RemoteBlock],
    release_loads: Sequence[tuple[int, tuple[int, int]]],
    synchronization_loads: Sequence[tuple[int, dict[int, tuple[int, int]]]],
    final_loads: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Follow local work after release along quantum and classical dependencies."""
    tails = [(0, 0)] * len(blocks)
    downstream = [(0, 0)] * len(final_loads)
    next_loads = list(final_loads)

    def followup(qubit: int, prefix: tuple[int, int]) -> tuple[int, int]:
        stop, stop_steps = next_loads[qubit]
        later, later_steps = downstream[qubit]
        return stop - prefix[0] + later, stop_steps - prefix[1] + later_steps

    synchronizations = reversed(synchronization_loads)
    pending = next(synchronizations, None)
    for ordinal, root_load in reversed(release_loads):
        block = blocks[ordinal]
        while pending is not None and pending[0] > block.end_index:
            _, loads = pending
            # An instruction waits for every operand before advancing any.
            # Take the longest continuation across its outputs,
            # since later operations on different wires can run in parallel.
            later = max(followup(qubit, prefix) for qubit, prefix in loads.items())
            for qubit, prefix in loads.items():
                next_loads[qubit] = prefix
                downstream[qubit] = later
            pending = next(synchronizations, None)
        tails[ordinal] = followup(block.root_phys, root_load)
    return tails


def _gate_work(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    lat: _ValidatedLatencyValues,
    clock: _EntanglementClock,
    blocks: Sequence[RemoteBlock],
    block_times: Sequence[_AuditBlockTimes | None],
    host_of: dict[int, int],
    failed: set[int],
    link_capacity: int,
    port_capacities: Sequence[int],
    reported_peaks: Sequence[int],
) -> _GateWork:
    """Find local work and the longest gate dependency chain.

    The chain includes gate execution, penalties and protocol phases. It
    follows each live remote copy or teleported state separately from its
    root and omits waits for ports and links. Count explicit delays within
    each block to bound its host port hold. Track readiness before setup and
    before a teleport returns, and local work that follows release.
    Barriers covering all used quantum wires divide the dependency chain into
    phases with their own durations and rounding steps.
    """
    qindex, phys_to_qpu = _qubit_qpu_indices(mapped, arch)
    oneq, twoq, swap = (
        clock.ticks(lat.oneq),
        clock.ticks(lat.twoq),
        clock.ticks(lat.swap),
    )
    load = [0] * mapped.num_qubits
    load_steps = [0] * mapped.num_qubits
    work = [0] * arch.cfg.n_qpus
    counts = [0] * arch.cfg.n_qpus
    remote: list[tuple[int, list[int]]] = []
    remote_host_work: dict[int, tuple[tuple[int, ...], int]] = {}
    host_operands: dict[int, tuple[int, ...]] = {}
    local_host_times: dict[int, tuple[int, int]] = {}
    spanning_hosts = {
        block.remote_qpu for block in blocks if len(block.gate_indices) > 1
    }
    ready = [0] * mapped.num_qubits
    block_delays = [0] * len(blocks)
    block_scoped_holds = [(0, 0)] * len(blocks)
    # Earlier schedules could partially run an unroutable gate. Their failed
    # blocks do not establish the same gate dependencies as a routed copy.
    timed_distributions = 0
    port_holds: Counter[int] = Counter()
    for block, times in zip(blocks, block_times):
        if times is not None:
            teleport = block.protocol == "teleport"
            timed_distributions += (1 + int(teleport)) * int(times.distribution > 0)
            port_holds[block.root_qpu] += int(times.setup_floor > 0) + int(
                teleport and times.return_floor > 0
            )
            port_holds[block.remote_qpu] += 1
    track_ports = any(
        count >= port_capacities[qpu] and count > 0 for qpu, count in port_holds.items()
    ) or any(
        qpu < len(reported_peaks) and port_holds[qpu] > reported_peaks[qpu]
        for qpu in spanning_hosts
    )
    host_hold_chains = _HostHoldChains(
        blocks,
        clock,
        enabled=not failed,
        link_capacity=link_capacity if timed_distributions > link_capacity else 0,
        port_capacities=port_capacities if track_ports else (),
    )
    block_starts = [(0, 0)] * len(blocks)
    block_preparation = [(0, 0)] * len(blocks)
    block_returns = [(0, 0)] * len(blocks)
    block_release_loads: list[tuple[int, tuple[int, int]]] = []
    synchronization_loads: list[tuple[int, dict[int, tuple[int, int]]]] = []
    global_barriers: list[int] = []
    scoped_barriers: list[tuple[int, list[int]]] = []
    phase_bounds: list[tuple[int, int]] = []
    local_phase_work: dict[int, dict[int, tuple[int, int]]] = {}
    phase_loads = [(-1, 0, 0)] * mapped.num_qubits if timed_distributions else []
    track_local_phase = False
    phase_qubits: set[object] | None = None
    steps = 0
    prior_sync = prior_steps = 0
    copy_starts: dict[int, list[tuple[int, int, int]]] = {}
    copy_ends: dict[int, list[tuple[int, int, int]]] = {}
    copy_operands: dict[int, dict[int, int]] = {}
    open_copies: dict[int, set[int]] = {}
    scoped_loads: dict[int, dict[int, tuple[int, int]]] = {}
    for block, times in zip(blocks, block_times):
        root, copy = block.root_phys, len(ready)
        ready.append(0)
        setup = return_time = 0
        if times is not None:
            setup, return_time = times.setup_floor, times.return_floor
        copy_starts.setdefault(block.start_index, []).append((root, copy, setup))
        copy_ends.setdefault(block.end_index, []).append((root, copy, return_time))
        for gate_index in block.gate_indices:
            copy_operands.setdefault(gate_index, {})[root] = copy

    classical_ready: dict[Any, int] = {}
    classical_load_indices: dict[_ClassicalWire, int] = {}

    def record_local_phase(index: int, targets: Iterable[int]) -> None:
        incoming = local_phase_work.setdefault(index, {})
        for wire in targets:
            before, ticks, count = phase_loads[wire]
            incoming[before] = max(
                incoming.get(before, (0, 0)),
                (load[wire] - ticks, load_steps[wire] - count),
            )
            phase_loads[wire] = index, load[wire], load_steps[wire]

    for index, instruction in enumerate(mapped.data):
        operation = instruction.operation
        if _is_timing_noop(operation):
            continue
        qubits = [qindex[qubit] for qubit in instruction.qubits]
        if is_directive(operation) and (qubits or isinstance(operation, Barrier)):
            targets = qubits if qubits else range(mapped.num_qubits)
            barrier_copies = [
                copy for root in targets for copy in open_copies.get(root, ())
            ]
            operands = [*targets, *barrier_copies]
            host_hold_chains.advance(index, operands, (), 0)
            sync = max((ready[qubit] for qubit in operands), default=0)
            for qubit in operands:
                ready[qubit] = sync
            snapshot = (
                {qubit: (load[qubit], load_steps[qubit]) for qubit in targets}
                if block_release_loads or barrier_copies
                else {}
            )
            if snapshot and block_release_loads:
                synchronization_loads.append((index, snapshot))
            if isinstance(operation, Barrier):
                if phase_loads:
                    record_local_phase(index, targets)
                    track_local_phase = True
                whole_circuit = len(targets) == mapped.num_qubits
                if not whole_circuit:
                    if phase_qubits is None:
                        # Full-width barriers and zero delays need not make
                        # otherwise idle physical wires part of a phase.
                        phase_qubits = {
                            qubit
                            for item in mapped.data
                            if not _is_timing_noop(item.operation)
                            and not (
                                isinstance(item.operation, Barrier)
                                and is_directive(item.operation)
                                and len(item.qubits) == mapped.num_qubits
                            )
                            for qubit in item.qubits
                        }
                    whole_circuit = phase_qubits.issubset(instruction.qubits)
                if whole_circuit:
                    global_barriers.append(index)
                    phase_bounds.append((sync - prior_sync, steps - prior_steps))
                    prior_sync, prior_steps = sync, steps
                else:
                    scoped_barriers.append((index, qubits))
                    if barrier_copies:
                        for copy in barrier_copies:
                            previous = scoped_loads.get(copy)
                            scoped_loads[copy] = snapshot
                            if previous is None:
                                continue
                            # Only common wires must do their intervening work
                            # between the two barriers that synchronize this copy.
                            busy, busy_steps = max(
                                (ticks - previous[qubit][0], count - previous[qubit][1])
                                for qubit, (ticks, count) in snapshot.items()
                                if qubit in previous
                            )
                            ordinal = copy - mapped.num_qubits
                            prior, prior_steps_on_copy = block_scoped_holds[ordinal]
                            block_scoped_holds[ordinal] = (
                                prior + busy,
                                prior_steps_on_copy + busy_steps,
                            )
            continue
        qpus = {phys_to_qpu[qubit] for qubit in qubits}
        is_remote = len(qpus) > 1
        penalized = is_remote and (index not in host_of or index in failed)
        if is_remote:
            remote.append((index, qubits))
        if penalized:
            duration = _PENALTY_TICKS * clock.scale
        elif not qubits:
            duration = 0
        elif len(qubits) == 1:
            duration = oneq
        elif _is_native_swap(operation):
            duration = swap
        else:
            duration = twoq
        # Simply propagating a dependency contributes no elapsed time or
        # rounding allowance.
        steps += int(duration > 0)

        for root, copy, setup in copy_starts.get(index, ()):
            ordinal = copy - mapped.num_qubits
            block_starts[ordinal] = ready[root], steps
            if phase_loads:
                # Keep only local work after the last synchronization on the
                # root. Absolute readiness may include work before a cut.
                _, previous_load, previous_steps = phase_loads[root]
                block_preparation[ordinal] = (
                    load[root] - previous_load,
                    load_steps[root] - previous_steps,
                )
            steps += _SETUP_ROUNDING_STEPS * int(setup > 0)
            host_hold_chains.establish(index, root, copy, setup, block_times[ordinal])
            ready[root] += setup
            ready[copy] = ready[root]
            open_copies.setdefault(root, set()).add(copy)
        substitutions = copy_operands.get(index)
        operands = (
            [substitutions.get(qubit, qubit) for qubit in qubits]
            if substitutions is not None
            else qubits
        )
        if penalized and substitutions is not None:
            # Failure advances both the physical operands and their copies.
            operands.extend(substitutions)
        if is_remote and not penalized:
            physical_operands = tuple(
                qubit for qubit in operands if qubit < mapped.num_qubits
            )
            remote_host_work[index] = physical_operands, duration
            if host_of[index] in spanning_hosts:
                host_operands[index] = physical_operands
        if isinstance(operation, Delay):
            copies = open_copies.get(qubits[0], ())
            operands = [*operands, *copies]
            for copy in copies:
                block_delays[copy - mapped.num_qubits] += 1
        wires = _classical_wires(instruction)
        ending_blocks = copy_ends.get(index, ())
        host_hold_chains.advance(
            index,
            operands,
            wires,
            duration,
            ((copy, copy - mapped.num_qubits) for _, copy, _ in ending_blocks),
        )
        after = max((classical_ready.get(wire, 0) for wire in wires), default=0)
        after_qubits = max((ready[qubit] for qubit in operands), default=0)
        finish = max(after_qubits, after) + duration
        for qubit in operands:
            ready[qubit] = finish
        for wire in wires:
            classical_ready[wire] = finish
        if not is_remote:
            load_indices = qubits
            if wires and (block_release_loads or track_local_phase):
                load_indices = qubits.copy()
                for wire in wires:
                    position = classical_load_indices.get(wire)
                    if position is None:
                        position = len(load)
                        classical_load_indices[wire] = position
                        load.append(0)
                        load_steps.append(0)
                        if phase_loads:
                            phase_loads.append((-1, 0, 0))
                    load_indices.append(position)
            if len(load_indices) > 1 and block_release_loads:
                # Save the load before the local gate so its duration is
                # counted once along any continuation. A zero-time store
                # likewise carries dependencies between its classical wires.
                synchronization_loads.append(
                    (
                        index,
                        {wire: (load[wire], load_steps[wire]) for wire in load_indices},
                    )
                )
            for wire_index in load_indices:
                load[wire_index] += duration
                load_steps[wire_index] += int(duration > 0)
            if track_local_phase and len(load_indices) > 1:
                # All operands leave with the gate's finish time. Each path
                # enters on only one operand and includes this gate once.
                record_local_phase(index, load_indices)
            if qpus:
                qpu = qpus.pop()
                work[qpu] += duration
                counts[qpu] += int(duration > 0)
                if qpu in spanning_hosts and (duration or len(qubits) > 1):
                    host_operands[index] = tuple(qubits)
                    local_host_times[index] = qpu, duration
        for root, copy, return_time in ending_blocks:
            ordinal = copy - mapped.num_qubits
            block_release_loads.append((ordinal, (load[root], load_steps[root])))
            teleport = blocks[ordinal].protocol == "teleport"
            if teleport:
                block_returns[ordinal] = ready[copy], steps
            steps += _RETURN_ROUNDING_STEPS * int(return_time > 0)
            host_hold_chains.release(
                index,
                root,
                copy,
                return_time,
                block_times[ordinal] if teleport else None,
            )
            ready[root] = max(ready[root], ready[copy] + return_time)
            open_copies[root].remove(copy)
            scoped_loads.pop(copy, None)
    if scoped_barriers and phase_loads:
        record_local_phase(len(mapped.data), range(mapped.num_qubits))
    dependency_floor = max(ready, default=0)
    phase_bounds.append((dependency_floor - prior_sync, steps - prior_steps))
    block_local_tails = _local_work_after_release(
        blocks, block_release_loads, synchronization_loads, list(zip(load, load_steps))
    )
    port_overlaps, shared_port_work = host_hold_chains.port_overlap_bounds()
    return _GateWork(
        load[: mapped.num_qubits],
        work,
        counts,
        remote,
        remote_host_work,
        host_operands,
        local_host_times,
        dependency_floor,
        steps,
        block_delays,
        block_scoped_holds,
        host_hold_chains.bounds,
        host_hold_chains.link_bounds,
        host_hold_chains.source_port_bounds,
        host_hold_chains.receiver_port_bounds,
        shared_port_work,
        port_overlaps,
        block_starts,
        block_preparation,
        block_returns,
        block_local_tails,
        global_barriers,
        scoped_barriers,
        phase_bounds,
        local_phase_work,
    )


def _remote_gate_resources(
    blocks: Sequence[RemoteBlock],
    sp: QpuShortestPaths,
    link_capacity: int,
    clock: _EntanglementClock,
    overhead: int | float,
    previous_classical: float,
) -> tuple[dict[int, int], set[int], list[_AuditBlockTimes | None]]:
    """Find remote gate hosts, failures and the modeled times of each block."""
    host_of: dict[int, int] = {}
    failed: set[int] = set()
    block_times: list[_AuditBlockTimes | None] = []
    overhead_ticks = clock.ticks(overhead)
    for block in blocks:
        for index in block.gate_indices:
            host_of.setdefault(index, block.remote_qpu)
        hops = sp.dist[block.root_qpu][block.remote_qpu]
        if link_capacity == 0 or hops >= UNREACHABLE_DISTANCE:
            failed.update(block.gate_indices)
            block_times.append(None)
            continue
        distribution = clock.distribution(hops)
        setup = distribution + clock.classical + overhead_ticks
        teleport = block.protocol == "teleport"
        return_time = clock.classical + (distribution if teleport else 0)
        # Earlier clocks rounded protocol times before applying them.
        previous_distribution = clock.audit_time(distribution)
        previous_setup = previous_distribution + previous_classical + overhead
        previous_return = previous_classical + (
            previous_distribution if teleport else 0
        )
        block_times.append(
            _AuditBlockTimes(
                distribution=distribution,
                setup=setup,
                return_time=return_time,
                setup_floor=_legacy_phase_floor(clock, setup, previous_setup),
                return_floor=_legacy_phase_floor(clock, return_time, previous_return),
                edges=tuple(path_edges(sp, block.root_qpu, block.remote_qpu)),
                source_qpu=block.root_qpu,
                host_qpu=block.remote_qpu,
            )
        )
    return host_of, failed, block_times


def _legacy_phase_floor(clock: _EntanglementClock, exact: int, previous: float) -> int:
    return min(exact, clock.ticks(previous)) if math.isfinite(previous) else exact


def _below_makespan_floor(reported: float, floor: float, steps: int) -> bool:
    """Allow one clock ulp per addition in earlier floating-point summaries."""
    if not math.isfinite(floor) or math.ulp(floor) == math.ulp(0.0):
        return reported < floor
    return floor - reported > steps * math.ulp(floor)


def _budget_over(
    count: int, makespan: float, *, scale: int = 1, excluded_ticks: int = 0
) -> float:
    """Bound occupancy within the makespan bin after removing unavailable ticks."""
    makespan = float(makespan)
    ticks = _time_ticks(makespan)
    next_time = math.nextafter(makespan, math.inf)
    if math.isfinite(next_time):
        spacing = _time_ticks(next_time) - ticks
    else:
        spacing = ticks - _time_ticks(math.nextafter(makespan, 0.0))
    # True durations and timestamps are whole ticks. At the midpoint, only
    # an even significand can round down to the reported makespan.
    odd_significand = int(bool(ticks & spacing))
    upper = ticks * scale + (spacing * scale - odd_significand) // 2
    return _audit_time(int(count) * max(0, upper - excluded_ticks), scale=scale)


def audit_entanglement_schedule(
    summary: EntanglementScheduleSummary,
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
    *,
    plan: AggregationPlan | None = None,
    ports_per_qpu: int | Sequence[int] | None = None,
) -> tuple[str, ...]:
    """Check an entanglement schedule against the properties it must satisfy.

    :func:`estimate_entanglement_schedule` returns aggregates and no trace, so
    unlike :func:`audit_topology_schedule_plan` there is no event log to replay.
    What can still be checked from the outside is what the aggregates must
    satisfy whatever the timing:

    - a QPU cannot hold more ports at once than its budget or accrue more than
      its peak port count times the time available for its holds; a link with
      ``C`` channels cannot accrue more than ``C * makespan``. Each port hold
      and link transfer also requires one resource for its entire interval.
      Whole port holds must fit within the reported peak. Source holds for
      the same physical qubit cannot overlap. Host holds for the same root
      can overlap only while their instruction spans intersect. A timed
      operation on a host wire can pin overlapping holds, including the
      copies used by a remote gate. Holds along a serial chain of local
      operations require distinct busy time. Later-ready roots need
      enough time on their QPU's ports. When a
      barrier synchronises every root using a QPU's ports, only host holds
      that span it can stay active across it. Routes sharing a link are
      also constrained by its channel capacity. The first transfer on a link
      or in a conflicting group waits for the work on its root before setup.
      The last transfer still needs time for its remaining protocol and gate
      work. Transfers whose roots become ready later, and returns that wait
      for a remote gate, need their own time on the link and on the source
      QPU's ports. Outward source holds must also leave time for the gates and
      any return. Each phase separated by a global barrier needs time for gate
      dependencies, link transfers (including pairwise conflicting routes) and
      complete port holds within the phase. Live copies that span both phase boundaries use ports
      throughout the phase. The strongest bound in each phase contributes to
      the makespan. Local work and link transfers in successive intervals
      ordered by scoped barriers and local dependencies also lower-bound the
      makespan;
    - ``entanglement_time`` is the total link occupancy before individual
      link times round. The plan determines the total and every link's time;
    - gates, barriers, and classical accesses form dependency chains whose
      gate execution, penalties and protocol time lower-bound the makespan.
      The bound follows separately tracked remote copies and omits waits for
      network resources;
    - ``remote_gates`` is the number of operations in the circuit that span more
      than one QPU, counted as :func:`quport.distributed.split_into_qpus` counts
      them, and no more gates can be unschedulable than there are remote ones;
    - every unschedulable gate is charged :data:`UNSCHEDULABLE_PENALTY`, so a
      summary with any cannot finish sooner;
    - times and counts are finite and non-negative, links are links of the
      interconnect, listed once each. A QPU with positive busy time must hold
      a port at some instant, and a positive interval can round to zero;
    - the summary describes the plan: its blocks and EPR pairs, the gates it
      leaves unserved or routes through a block no link can serve, the traffic
      its blocks put on every link, the gate time on each QPU, and at least the
      port time its blocks hold. A host holds its port from the entangler,
      through the copy's gates and the root's timed delays, to the disentangler.
      A live copy also holds its port through all work required in any global
      barrier phase it spans from start to end.
      This hold and the work the plan serialises on any one qubit bound the
      makespan from below. A QPU that only supplies source
      ports cannot accrue more than its setup and return times. These exact
      bounds are rounded to the same public float format as the reported times,
      with a small tolerance for floating-point drift in summaries persisted
      by earlier versions.

    ``plan`` and ``ports_per_qpu`` must be whatever the schedule was produced
    with; the defaults rebuild the plan and read the architecture's own port
    budget, as the estimator does.

    A caller who wants monotonicity instead -- that widening a resource never
    lengthens a schedule -- can get it by scheduling one fixed ``plan`` twice and
    comparing, which is a property of the estimator rather than of one result.

    Returns
    -------
    tuple[str, ...]
        One description per violated property, in the order found. Empty means
        the summary is consistent and feasible.
    """
    if not isinstance(summary, EntanglementScheduleSummary):
        return ("summary must be an EntanglementScheduleSummary",)

    lat = _validate_schedule_inputs(arch, model, exact_gate_costs=True)
    clock = _EntanglementClock(arch.cfg, model, lat)
    # A summary rebuilt from entanglement_plan.json holds each edge as a list.
    if not _is_pair_sequence(summary.link_busy_time):
        return ("each link_busy_time entry must contain an edge and busy time",)
    links = tuple(
        (tuple(edge) if isinstance(edge, list) else edge, busy)
        for edge, busy in summary.link_busy_time
    )
    if links != tuple(summary.link_busy_time):
        summary = replace(summary, link_busy_time=links)
    n_qpus = arch.cfg.n_qpus
    ports = _normalized_port_budget(ports_per_qpu, arch)
    link_cap = _validated_nonnegative_int(
        getattr(arch.cfg, "link_capacity", 1), label="link_capacity"
    )
    makespan = summary.makespan
    problems = _entanglement_scalar_problems(summary)
    if problems:
        return tuple(problems)

    for label, values in (
        ("peak_ports_in_use", summary.peak_ports_in_use),
        ("port_busy_time", summary.port_busy_time),
        ("qpu_busy_time", summary.qpu_busy_time),
    ):
        if len(values) != n_qpus:
            problems.append(f"{label} has {len(values)} entries for {n_qpus} QPUs")

    for qpu, peak in enumerate(summary.peak_ports_in_use[:n_qpus]):
        if peak > ports[qpu]:
            problems.append(
                f"QPU {qpu} holds {peak} cat copies at once, budget is {ports[qpu]}"
            )
    for qpu, busy in enumerate(summary.port_busy_time[:n_qpus]):
        simultaneous = ports[qpu]
        if qpu < len(summary.peak_ports_in_use):
            simultaneous = min(simultaneous, summary.peak_ports_in_use[qpu])
        allowed = _budget_over(simultaneous, makespan, scale=clock.scale)
        if busy > allowed:
            problems.append(
                f"QPU {qpu} accrues {busy} port-busy time, but {simultaneous} "
                f"simultaneously occupied ports over a {makespan} makespan "
                f"allow at most {allowed}"
            )
    link_budget = _budget_over(link_cap, makespan, scale=clock.scale)
    for edge, busy in summary.link_busy_time:
        if busy > link_budget:
            problems.append(
                f"link {edge} accrues {busy} busy time, but {link_cap} channels "
                f"over a {makespan} makespan allow at most {link_budget}"
            )

    supplied = plan is not None
    if plan is None:
        plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=ports)
    else:
        try:
            _require_schedule_plan_for(plan, mapped, arch, ports)
        except ValueError as error:
            problems.append(str(error))
            return tuple(problems)

    sp = arch._validated_qpu_shortest_paths()
    blocks = _routable_schedule_blocks(plan.blocks, sp, link_cap)
    if supplied and (problem := _schedule_plan_port_problem(plan, blocks, ports)):
        return (*problems, problem)

    def audit_work(
        latencies: _ValidatedLatencyValues,
        timing: _EntanglementClock,
        plan_blocks: Sequence[RemoteBlock],
    ) -> list[str]:
        return _audit_entanglement_work(
            summary,
            mapped,
            arch,
            latencies,
            timing,
            plan,
            plan_blocks,
            sp,
            link_cap,
            ports,
        )

    work_problems = audit_work(lat, clock, blocks)
    if not work_problems:
        return tuple(problems)
    # Earlier schedules could retain traffic for reachable parts of an
    # unroutable gate and rounded remote coefficients to floats.
    previous_blocks = (
        plan.blocks
        if blocks is not plan.blocks
        and _schedule_plan_port_problem(plan, plan.blocks, ports) is None
        else blocks
    )
    if previous_blocks is not blocks and not audit_work(lat, clock, previous_blocks):
        return tuple(problems)
    rounded_lat = lat.with_rounded_remote_inputs()
    if rounded_lat != lat or clock._custom_distribution is not None:
        rounded_clock = _EntanglementClock(
            arch.cfg, model, rounded_lat, round_custom_distribution=True
        )
        if not audit_work(rounded_lat, rounded_clock, blocks) or (
            previous_blocks is not blocks
            and not audit_work(rounded_lat, rounded_clock, previous_blocks)
        ):
            return tuple(problems)
    return tuple(problems + work_problems)


def _audit_entanglement_work(
    summary: EntanglementScheduleSummary,
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    lat: _ValidatedLatencyValues,
    clock: _EntanglementClock,
    plan: AggregationPlan,
    blocks: Sequence[RemoteBlock],
    sp: QpuShortestPaths,
    link_cap: int,
    ports: Sequence[int],
) -> list[str]:
    """Check the gates and resources for a particular set of executed blocks."""
    problems: list[str] = []
    makespan = summary.makespan
    previous_classical = _effective_classical_rtt(arch.cfg, lat)
    host_of, failed, block_times = _remote_gate_resources(
        blocks,
        sp,
        link_cap,
        clock,
        lat.remote_gate_overhead,
        previous_classical,
    )
    gate_work = _gate_work(
        mapped,
        arch,
        lat,
        clock,
        blocks,
        block_times,
        host_of,
        failed,
        link_cap,
        ports,
        summary.peak_ports_in_use,
    )
    load_floor = max(gate_work.qubit_load, default=0)
    floor = clock.audit_time(load_floor)
    if _below_makespan_floor(makespan, floor, sum(gate_work.local_counts)):
        problems.append(
            f"makespan is {makespan}, below the {floor} of work serialised on the "
            f"busiest single qubit"
        )
    dependency_time = clock.audit_time(gate_work.dependency_floor)
    if not math.isfinite(dependency_time):
        problems.append(
            "work along a gate dependency chain exceeds finite makespan range"
        )
    elif gate_work.dependency_floor > load_floor and _below_makespan_floor(
        makespan, dependency_time, gate_work.rounding_steps
    ):
        problems.append(
            f"makespan is {makespan}, below the {dependency_time} of work "
            "along a gate dependency chain"
        )

    if summary.unschedulable_gates > summary.remote_gates:
        problems.append(
            f"{summary.unschedulable_gates} gates unschedulable, but only "
            f"{summary.remote_gates} are remote"
        )
    if summary.unschedulable_gates > 0 and makespan < UNSCHEDULABLE_PENALTY:
        problems.append(
            f"{summary.unschedulable_gates} gates unschedulable, each charged "
            f"{UNSCHEDULABLE_PENALTY}, but the makespan is {makespan}"
        )

    actual = len(gate_work.remote)
    if summary.remote_gates != actual:
        problems.append(
            f"accounts for {summary.remote_gates} remote gates, the circuit has "
            f"{actual} operations spanning more than one QPU"
        )

    may_round_busy_to_zero = (
        clock.distribute_per_hop == 0
        and lat.remote_gate_overhead == 0
        and 0 < clock.classical * 2 <= clock.scale
    )
    problems.extend(_entanglement_field_problems(summary, sp, may_round_busy_to_zero))

    if summary.blocks != len(plan.blocks):
        problems.append(
            f"reports {summary.blocks} blocks, the plan has {len(plan.blocks)}"
        )
    if summary.epr_pairs != plan.epr_pairs:
        problems.append(
            f"reports {summary.epr_pairs} EPR pairs, the plan spends "
            f"{plan.epr_pairs}"
        )
    problems.extend(
        _plan_derived_problems(
            summary,
            mapped,
            clock,
            lat,
            blocks,
            link_cap,
            gate_work,
            host_of=host_of,
            failed=failed,
            block_times=block_times,
            port_capacities=ports,
            classical_floor=_legacy_phase_floor(
                clock, clock.classical, previous_classical
            ),
        )
    )

    return problems


def _entanglement_scalar_problems(summary: EntanglementScheduleSummary) -> list[str]:
    """Check the numeric types and ranges before using them in calculations."""
    problems: list[str] = []
    counts = [
        ("blocks", summary.blocks),
        ("epr_pairs", summary.epr_pairs),
        ("remote_gates", summary.remote_gates),
        ("unschedulable_gates", summary.unschedulable_gates),
    ]
    if isinstance(summary.peak_ports_in_use, (tuple, list)):
        counts.extend(
            (f"peak_ports_in_use[{index}]", peak)
            for index, peak in enumerate(summary.peak_ports_in_use)
        )
    else:
        problems.append("peak_ports_in_use must contain a sequence of counts")
    durations = [
        ("makespan", summary.makespan),
        ("entanglement_time", summary.entanglement_time),
    ]
    for label, values in (
        ("port_busy_time", summary.port_busy_time),
        ("qpu_busy_time", summary.qpu_busy_time),
    ):
        if isinstance(values, (tuple, list)):
            durations.extend(
                (f"{label}[{index}]", value) for index, value in enumerate(values)
            )
        else:
            problems.append(f"{label} must contain a sequence of durations")
    for edge, busy in summary.link_busy_time:
        if (
            not isinstance(edge, tuple)
            or len(edge) != 2
            or any(not _is_integral_index(qpu) for qpu in edge)
        ):
            problems.append(f"link {edge!r} must contain two integer QPU indices")
        durations.append((f"link {edge}", busy))
    problems.extend(_audit_numeric_problems(counts, durations))
    return problems


def _entanglement_field_problems(
    summary: EntanglementScheduleSummary,
    sp: QpuShortestPaths,
    may_round_busy_to_zero: bool,
) -> list[str]:
    """Check that reported links match the scheduler's routing tables."""
    problems: list[str] = []
    distances = sp.dist
    seen: set[QpuEdge] = set()
    for edge, _busy in summary.link_busy_time:
        u, v = map(int, edge)
        if edge in seen:
            problems.append(f"link {edge} is listed more than once")
        elif not (0 <= u < v < len(distances) and distances[u][v] == 1):
            problems.append(f"link {edge} is not a link of the interconnect")
        seen.add(edge)

    for qpu, (peak, busy) in enumerate(
        zip(summary.peak_ports_in_use, summary.port_busy_time)
    ):
        # A positive peak implies an occupied interval. A positive interval
        # can report zero when the only work is a fraction of the least float.
        if (busy > 0 and peak == 0) or (
            peak > 0 and busy == 0 and not may_round_busy_to_zero
        ):
            problems.append(
                f"QPU {qpu} accrues {busy} port-busy time but holds at most "
                f"{peak} ports at once"
            )
    return problems


def _scoped_port_barriers(
    barriers: Sequence[tuple[int, list[int]]],
    port_roots: Sequence[set[int]],
) -> dict[int, list[int]]:
    """Find scoped barriers that order every root using a QPU's ports."""
    qpus_by_root: dict[int, list[int]] = {}
    for qpu, roots in enumerate(port_roots):
        for root in roots:
            qpus_by_root.setdefault(root, []).append(qpu)
    by_qpu: dict[int, list[int]] = {}
    for index, qubits in barriers:
        touched = Counter(
            qpu for qubit in qubits for qpu in qpus_by_root.get(qubit, ())
        )
        for qpu, count in touched.items():
            if count == len(port_roots[qpu]):
                by_qpu.setdefault(qpu, []).append(index)
    return by_qpu


def _barrier_port_peak_bounds(
    host_reservations: Sequence[tuple[RemoteBlock, _AuditBlockTimes]],
    global_barriers: Sequence[int],
    scoped_barriers: dict[int, list[int]],
    n_qpus: int,
) -> list[int]:
    """Bound port overlap using barriers that synchronise the relevant roots."""

    def phase_at(index: int, qpu: int) -> int:
        return bisect_left(global_barriers, index) + bisect_left(
            scoped_barriers.get(qpu, ()), index
        )

    host_changes: list[Counter[int]] = [Counter() for _ in range(n_qpus)]
    source_roots: list[dict[int, set[int]]] = [{} for _ in range(n_qpus)]
    for block, times in host_reservations:
        first = phase_at(block.start_index, block.remote_qpu)
        last = phase_at(block.end_index, block.remote_qpu)
        # The root clock advances through the host hold at release. It allows
        # the hold to cross a barrier only if the block is still open there.
        changes = host_changes[block.remote_qpu]
        changes[first] += 1
        changes[last + 1] -= 1
        # Setup and any teleport return belong to the same phase. Each
        # advances the root clock and so can occupy only one port at a time.
        if times.setup or (block.protocol == "teleport" and times.return_time):
            phase = phase_at(block.start_index, block.root_qpu)
            source_roots[block.root_qpu].setdefault(phase, set()).add(block.root_phys)

    peaks = [0] * n_qpus
    for qpu, (hosts, sources) in enumerate(zip(host_changes, source_roots)):
        active_hosts = 0
        for phase in sorted(hosts.keys() | sources.keys()):
            active_hosts += hosts[phase]
            peaks[qpu] = max(peaks[qpu], active_hosts + len(sources.get(phase, ())))
    return peaks


def _host_gate_hold_counts(
    blocks: Iterable[RemoteBlock], host_operands: dict[int, tuple[int, ...]]
) -> dict[int, int]:
    """Count host holds constrained by earlier and later uses on an operation's wires."""
    if not host_operands:
        return {}
    earlier: dict[int, set[int]] = {}
    later: dict[int, set[int]] = {}
    changes: dict[int, list[tuple[dict[int, set[int]], int, int, bool]]] = {}

    def record_span(
        uses: dict[int, set[int]], wire: int, ordinal: int, first: int, last: int
    ) -> None:
        changes.setdefault(first, []).append((uses, wire, ordinal, True))
        changes.setdefault(last + 1, []).append((uses, wire, ordinal, False))

    for ordinal, block in enumerate(blocks):
        spans: dict[int, tuple[int, int]] = {}
        for gate in block.gate_indices:
            for wire in host_operands.get(gate, ()):
                first, _ = spans.get(wire, (gate, gate))
                spans[wire] = first, gate
        for wire, (first, last) in spans.items():
            # Only blocks that can still be live need earlier or later uses.
            record_span(earlier, wire, ordinal, first, block.end_index)
            record_span(later, wire, ordinal, block.start_index, last)

    empty: set[int] = set()
    events = iter(sorted(changes.items()))
    pending = next(events, None)
    counts = {}
    # A gate waits for an earlier use on any operand and precedes a later use
    # on any operand. The two uses of a copy can be on different host wires.
    for gate, wires in host_operands.items():
        while pending is not None and pending[0] <= gate:
            for uses, wire, ordinal, begin in pending[1]:
                if begin:
                    uses.setdefault(wire, set()).add(ordinal)
                else:
                    uses[wire].remove(ordinal)
            pending = next(events, None)
        preceding_uses = empty.union(*(earlier.get(wire, empty) for wire in wires))
        following_uses = empty.union(*(later.get(wire, empty) for wire in wires))
        counts[gate] = len(preceding_uses & following_uses)
    return counts


def _scoped_port_hold_floor(
    holds: Sequence[tuple[int, int, int, int]],
    barriers: Sequence[int],
    capacity: int,
    clock: _EntanglementClock,
) -> tuple[int, int]:
    """Bound complete port holds in successive phases over their block roots."""
    phase_windows: dict[int, Counter[int]] = {}
    steps = 0
    for start, end, duration, hold_steps in holds:
        phase = bisect_left(barriers, start)
        if phase == bisect_left(barriers, end):
            phase_windows.setdefault(phase, Counter())[duration] += 1
            steps += hold_steps
    if len(phase_windows) < 2:
        return 0, 0

    floor = sum(
        _resource_window_floor(windows, capacity, clock)[0]
        for windows in phase_windows.values()
    )
    return floor, steps


@dataclass(frozen=True)
class _ScopedTransfer:
    index: int
    duration: int
    route: tuple[QpuEdge, ...]
    absolute_start: tuple[int, int]
    preparation: tuple[int, int]
    root_tail: tuple[int, int]
    host_cut: int
    host_tail: tuple[int, int]


def _scoped_phase_floors(
    gate_work: _GateWork,
    finish: int,
    blocks: Sequence[RemoteBlock],
    block_times: Sequence[_AuditBlockTimes | None],
    capacity: int,
    clock: _EntanglementClock,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Bound link work alone and along chains that also include local work."""
    barriers = gate_work.scoped_barriers
    global_barriers = gate_work.global_barriers
    barriers_on_wire: dict[int, list[int]] = {}
    for index, operands in barriers:
        for wire in operands:
            barriers_on_wire.setdefault(wire, []).append(index)

    host_cuts: dict[int, tuple[int, int]] = {}
    for index, (wires, duration) in gate_work.remote_host_work.items():
        for wire in wires:
            host_barriers = barriers_on_wire.get(wire, [])
            phase = bisect_left(host_barriers, index)
            if phase < len(host_barriers):
                host_cuts[index] = min(
                    host_cuts.get(index, (finish, 0)), (host_barriers[phase], duration)
                )

    by_root: dict[int, list[_ScopedTransfer]] = {}
    for block, times, preparation, setup_ready, return_ready in zip(
        blocks,
        block_times,
        gate_work.block_preparation,
        gate_work.block_starts,
        gate_work.block_returns,
    ):
        if times is None or not (times.distribution and times.edges):
            continue
        route = tuple(sorted(times.edges))
        duration = times.distribution
        width = _legacy_phase_floor(clock, duration, clock.audit_time(duration))
        # The transfer floor uses this width. The rest of the setup and the
        # served gate have to fit before a cut that waits for the gate.
        setup = max(0, times.setup_floor - width)
        steps = _SETUP_ROUNDING_STEPS * int(setup > 0)
        host_cut, host_gate = min(
            host_cuts.get(gate, (finish, 0)) for gate in block.gate_indices
        )
        _, first_gate = gate_work.remote_host_work.get(block.start_index, ((), 0))
        transfers = by_root.setdefault(block.root_phys, [])
        transfers.append(
            _ScopedTransfer(
                index=block.start_index,
                duration=duration,
                route=route,
                absolute_start=setup_ready,
                preparation=preparation,
                root_tail=(setup + first_gate, steps + int(first_gate > 0)),
                host_cut=host_cut,
                host_tail=(setup + host_gate, steps + int(host_gate > 0)),
            )
        )
        if block.protocol == "teleport":
            tail = max(0, times.return_floor - width)
            transfers.append(
                _ScopedTransfer(
                    index=block.end_index,
                    duration=duration,
                    route=route,
                    absolute_start=return_ready,
                    preparation=(0, 0),
                    root_tail=(tail, _RETURN_ROUNDING_STEPS * int(tail > 0)),
                    host_cut=finish,
                    host_tail=(0, 0),
                )
            )
    if not by_root:
        return (0, 0), (0, 0)

    scopes: dict[tuple[int, ...], list[int]] = {}
    for index, operands in barriers:
        roots = tuple(sorted(qubit for qubit in operands if qubit in by_root))
        if roots:
            scopes.setdefault(roots, []).append(index)
    if not (scopes or host_cuts):
        return (0, 0), (0, 0)

    # A global barrier orders every wire. Join each scoped cut to its adjacent
    # global boundaries without expanding all global cuts onto every wire.
    origin = -1
    global_bounds = (origin, *global_barriers, finish)
    segments: dict[int, dict[int, dict[tuple[QpuEdge, ...], Counter[int]]]] = {
        after: {before: {}} for before, after in pairwise(global_bounds)
    }
    host_segments: dict[int, dict[int, dict[tuple[QpuEdge, ...], Counter[int]]]] = {}
    interval_timing: dict[tuple[int, int], _ResourceTiming] = {}

    def record_timing(
        interval: tuple[int, int], transfer: _ScopedTransfer, tail: tuple[int, int]
    ) -> None:
        # The first transfer must leave time for preparation and the last
        # transfer for follow-up. Other preparation and tails can overlap.
        # From the origin we can use dependencies on any wire. A later cut
        # already accounts for some of those dependencies in its own time.
        preparation = (
            transfer.absolute_start if interval[0] == origin else transfer.preparation
        )
        timing = _ResourceTiming(*preparation, *tail)
        previous = interval_timing.get(interval, timing)
        interval_timing[interval] = previous.combined_with(timing)

    for index, _ in barriers:
        phase = bisect_left(global_barriers, index)
        before, after = global_bounds[phase : phase + 2]
        segments.setdefault(index, {}).setdefault(before, {})
        segments[after].setdefault(index, {})
    for cuts in barriers_on_wire.values():
        for before, after in pairwise(cuts):
            segments.setdefault(after, {}).setdefault(before, {})
    for wire, transfers in by_root.items():
        cuts = barriers_on_wire.get(wire, [])
        for transfer in transfers:
            index, route, duration = transfer.index, transfer.route, transfer.duration
            global_phase = bisect_left(global_barriers, index)
            before, global_end = global_bounds[global_phase : global_phase + 2]
            after = global_end
            phase = bisect_left(cuts, index)
            if phase:
                before = max(before, cuts[phase - 1])
            if phase < len(cuts):
                after = min(after, cuts[phase])
            windows = segments[after].setdefault(before, {})
            windows.setdefault(route, Counter())[duration] += 1
            if after < global_end:
                record_timing((before, after), transfer, transfer.root_tail)
            host_cut = transfer.host_cut
            if host_cut < global_end and host_cut != after:
                # A gate consumes the outward transfer before its physical
                # host operands can reach a barrier. Setup still waits only
                # for the root cut. Both intervals start at that same cut,
                # so a path can count at most one placement of this transfer.
                arrivals = host_segments.setdefault(host_cut, {}).setdefault(before, {})
                arrivals.setdefault(route, Counter())[duration] += 1
                record_timing((before, host_cut), transfer, transfer.host_tail)
    local_work = gate_work.local_phase_work

    def link_work(
        windows_by_route: dict[tuple[QpuEdge, ...], Counter[int]],
    ) -> tuple[int, int]:
        windows_by_edge: dict[QpuEdge, Counter[int]] = {}
        for route, windows in windows_by_route.items():
            for edge in route:
                windows_by_edge.setdefault(edge, Counter()).update(windows)
        single_link = max(
            (
                _resource_window_floor(windows, capacity, clock)
                for windows in windows_by_edge.values()
            ),
            default=(0, 0),
        )
        # Routes in the same interval can exclude one another on different
        # links. Use the same legacy per-transfer widths as for global phases.
        rounded_routes: dict[tuple[QpuEdge, ...], Counter[int]] = {}
        if len(windows_by_route) >= 3:
            for route, windows in windows_by_route.items():
                if len(route) < 2:
                    continue
                for duration, count in windows.items():
                    floor = _legacy_phase_floor(
                        clock, duration, clock.audit_time(duration)
                    )
                    if floor:
                        rounded_routes.setdefault(route, Counter())[floor] += count
        route_bound, _ = _conflicting_route_floors(rounded_routes, capacity, clock)
        return max(single_link, route_bound)

    def phase_work(before: int, after: int, work: int, steps: int) -> tuple[int, int]:
        timing = interval_timing.get((before, after))
        if timing is None:
            return work, steps
        return work + timing.start + timing.followup, (
            steps + timing.start_steps + timing.followup_steps
        )

    link_ready = {origin: (0, 0)}
    combined_ready = link_ready.copy()
    for after in sorted(segments.keys() | local_work.keys()):
        link_bound = combined_bound = (0, 0)
        for before, windows in segments.get(after, {}).items():
            work, steps = link_work(windows)
            prior, prior_steps = link_ready[before]
            link_bound = max(link_bound, (prior + work, prior_steps + steps))
            work, steps = phase_work(before, after, work, steps)
            prior, prior_steps = combined_ready[before]
            combined_bound = max(combined_bound, (prior + work, prior_steps + steps))
        for before, arrivals in host_segments.get(after, {}).items():
            windows = arrivals.copy()
            for route, counts in segments[after].get(before, {}).items():
                windows[route] = windows.get(route, Counter()) + counts
            work, steps = link_work(windows)
            work, steps = phase_work(before, after, work, steps)
            prior, prior_steps = combined_ready[before]
            combined_bound = max(combined_bound, (prior + work, prior_steps + steps))
        # Local operations can join wires between two cuts. A path chooses one
        # incoming bound at each node, so intervals that can overlap are never
        # added, even when link and local work share the same endpoints.
        for before, (work, steps) in local_work.get(after, {}).items():
            prior, prior_steps = combined_ready[before]
            combined_bound = max(combined_bound, (prior + work, prior_steps + steps))
        link_ready[after] = link_bound
        combined_ready[after] = combined_bound
    strongest = link_ready[finish]

    # Repeated equal scopes also bound the entire work between their cuts
    # when an intervening barrier touches only some of those roots.
    for roots, cuts in scopes.items():
        phases: dict[int, dict[tuple[QpuEdge, ...], Counter[int]]] = {}
        for root in roots:
            for transfer in by_root[root]:
                # Setup advances its root through distribution. A teleport
                # return also completes before its root can reach a barrier.
                phase = bisect_left(cuts, transfer.index) + bisect_left(
                    global_barriers, transfer.index
                )
                phase_windows = phases.setdefault(phase, {})
                route_counts = phase_windows.setdefault(transfer.route, Counter())
                route_counts[transfer.duration] += 1
        if len(phases) < 2:
            continue
        bounds = [link_work(windows_by_route) for windows_by_route in phases.values()]
        strongest = max(
            strongest,
            (sum(work for work, _ in bounds), sum(steps for _, steps in bounds)),
        )
    return strongest, combined_ready[finish]


def _phased_resource_makespan_problem(
    makespan: float,
    gate_bounds: Sequence[tuple[int, int]],
    link_bounds: dict[int, tuple[int, int]],
    resource_bounds: dict[int, tuple[int, int]],
    clock: _EntanglementClock,
) -> str | None:
    """Check the serial sum of independent lower bounds on each phase."""
    link_floor = sum(bound for bound, _ in link_bounds.values())
    if len(link_bounds) > 1:
        duration = clock.audit_time(link_floor)
        steps = sum(rounds for _, rounds in link_bounds.values())
        if _below_makespan_floor(makespan, duration, steps):
            return (
                f"makespan is {makespan}, but link transfers in phases separated by "
                f"global barriers need at least {duration}"
            )

    # Gate dependencies and link work within the same phase can overlap.
    # Pick the stronger bound before adding the successive phases.
    combined = [
        max(gate_bound, link_bounds.get(phase, (0, 0)))
        for phase, gate_bound in enumerate(gate_bounds)
    ]
    combined_floor = sum(bound for bound, _ in combined)
    if combined_floor > max(link_floor, sum(bound for bound, _ in gate_bounds)):
        duration = clock.audit_time(combined_floor)
        steps = sum(count for _, count in combined)
        if _below_makespan_floor(makespan, duration, steps):
            return (
                f"makespan is {makespan}, but gate dependencies and link transfers in "
                f"phases separated by global barriers need at least {duration}"
            )
    if resource_bounds:
        with_resources = [
            max(bound, resource_bounds.get(phase, (0, 0)))
            for phase, bound in enumerate(combined)
        ]
        resource_floor = sum(bound for bound, _ in with_resources)
        if resource_floor > combined_floor:
            duration = clock.audit_time(resource_floor)
            steps = sum(count for _, count in with_resources)
            if _below_makespan_floor(makespan, duration, steps):
                return (
                    f"makespan is {makespan}, but gate dependencies and resource "
                    f"holds in phases separated by global barriers need at least "
                    f"{duration}"
                )
    return None


def _phase_prefix(bounds: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Accumulate phase durations and their legacy rounding allowances."""
    prefix = [(0, 0)]
    for ticks, steps in bounds:
        previous_ticks, previous_steps = prefix[-1]
        prefix.append((previous_ticks + ticks, previous_steps + steps))
    return prefix


def _plan_derived_problems(
    summary: EntanglementScheduleSummary,
    mapped: QuantumCircuit,
    clock: _EntanglementClock,
    lat: _ValidatedLatencyValues,
    blocks: Sequence[RemoteBlock],
    link_cap: int,
    gate_work: _GateWork,
    *,
    host_of: dict[int, int],
    failed: set[int],
    block_times: Sequence[_AuditBlockTimes | None],
    port_capacities: Sequence[int],
    classical_floor: int,
) -> list[str]:
    """Check what the plan fixes whatever the timing: traffic, gate time, holds.

    A block runs when its two QPUs are connected and links have channels; it
    then puts one distribution on every link of its path (two for a teleport,
    whose return trip is a second pair). Its root's QPU holds a port for the
    entangler and any teleport return. Its host holds one from the entangler
    through every gate the copy serves and delay it observes, to the disentangler,
    so no schedule ends before that hold does. A gate is unschedulable if no
    block serves it or a block it needs cannot run, and is then charged the
    penalty on every operand. Otherwise it runs on its first block's host,
    where it occupies every operand but the roots whose cat copies stand in
    for them. A root waits for each of its blocks' entanglers and the complete
    round trip when its state is physically absent during a teleport.
    """
    load = gate_work.qubit_load
    n_qpus = len(gate_work.local_work)
    makespan = summary.makespan
    time_ulp = math.ulp(makespan)
    clock_ulp = clock.ticks(time_ulp)
    setup_rounding_slack = (
        _SETUP_ROUNDING_STEPS * clock_ulp if time_ulp > math.ulp(0.0) else 0
    )
    rounding_steps = sum(gate_work.local_counts)
    oneq, twoq, swap = (
        clock.ticks(lat.oneq),
        clock.ticks(lat.twoq),
        clock.ticks(lat.swap),
    )
    penalty = _PENALTY_TICKS * clock.scale
    overhead = clock.ticks(lat.remote_gate_overhead)

    def gate_duration(gate_index: int) -> int:
        operation = mapped.data[gate_index].operation
        return swap if _is_native_swap(operation) else twoq

    links: dict[QpuEdge, int] = {}
    link_windows: dict[QpuEdge, Counter[int]] = {}
    link_starts: dict[QpuEdge, tuple[int, int]] = {}
    late_link_transfers: dict[QpuEdge, list[_ReadyWindow]] = {}
    early_link_transfers: dict[QpuEdge, list[_ReadyWindow]] = {}
    link_followups: dict[QpuEdge, tuple[int, int]] = {}
    phase_link_windows: dict[int, dict[QpuEdge, Counter[int]]] = {}
    route_windows: dict[tuple[QpuEdge, ...], Counter[int]] = {}
    route_timings: dict[tuple[QpuEdge, ...], _ResourceTiming] = {}
    phase_route_windows: dict[int, dict[tuple[QpuEdge, ...], Counter[int]]] = {}
    port_windows: list[Counter[int]] = [Counter() for _ in range(n_qpus)]
    port_timings: dict[int, _ResourceTiming] = {}
    late_port_holds: dict[int, list[_ReadyWindow]] = {}
    early_port_holds: dict[int, list[_ReadyWindow]] = {}
    scoped_port_holds: dict[int, list[tuple[int, int, int, int]]] = {}
    port_steps = [0] * n_qpus
    phase_port_windows: dict[int, dict[int, tuple[Counter[int], int]]] = {}
    phase_host_changes: dict[int, Counter[int]] = {}
    phase_prefix = _phase_prefix(gate_work.phase_bounds)
    pinned_port_extensions = [(0, 0)] * n_qpus
    phase_port_extensions = [(0, 0)] * n_qpus
    dependency_port_extensions = [(0, 0)] * n_qpus
    link_port_extensions = [(0, 0)] * n_qpus
    source_port_extensions = [(0, 0)] * n_qpus
    receiver_port_extensions = [(0, 0)] * n_qpus
    shared_port_extensions = [(0, 0)] * n_qpus
    scoped_port_extensions: set[int] = set()
    port_floor = [0] * n_qpus
    source_acquisitions = [0] * n_qpus
    host_acquisitions = [0] * n_qpus
    host_reservations: list[tuple[RemoteBlock, _AuditBlockTimes]] = []
    host_gate_holds: dict[int, tuple[int, int]] = {}
    source_roots: list[set[int]] = [set() for _ in range(n_qpus)]
    host_spans: list[dict[int, list[tuple[int, int]]]] = [{} for _ in range(n_qpus)]
    root_work = [0] * len(load)
    longest_hold = (0, 0)
    longest_contended_hold = (0, 0)
    longest_contended_completion = (0, 0)
    contended_holds_by_root: dict[int, list[tuple[int, int, _ReadyWindow]]] = {}

    def record_port_timing(
        qpu: int, ready_at: tuple[int, int], local_tail: tuple[int, int]
    ) -> None:
        timing = _ResourceTiming(*ready_at, *local_tail)
        previous = port_timings.get(qpu)
        port_timings[qpu] = (
            timing if previous is None else previous.combined_with(timing)
        )

    def record_port_hold(
        qpu: int,
        duration: int,
        steps: int,
        phase: int | None,
        ready_at: tuple[int, int],
        *,
        span: tuple[int, int],
        followup: tuple[int, int] = (0, 0),
    ) -> None:
        if not duration:
            return
        port_windows[qpu][duration] += 1
        port_steps[qpu] += steps
        if gate_work.scoped_barriers:
            scoped_port_holds.setdefault(qpu, []).append((*span, duration, steps))
        start, start_steps = ready_at
        tail, tail_steps = followup
        if start or tail:
            window = _legacy_phase_floor(clock, duration, clock.audit_time(duration))
            if window and start:
                late_port_holds.setdefault(qpu, []).append(
                    _ReadyWindow(start, start_steps, window, steps, 1, *followup)
                )
            if window and tail:
                # Reverse these windows so the readiness sweep can check
                # how much work must fit before their required follow-up.
                early_port_holds.setdefault(qpu, []).append(
                    _ReadyWindow(
                        tail,
                        tail_steps,
                        window,
                        steps,
                        1,
                        start,
                        start_steps if start else 0,
                    )
                )
        if phase is not None:
            phase_ports = phase_port_windows.setdefault(phase, {})
            windows, previous_steps = phase_ports.get(qpu, (Counter(), 0))
            windows[duration] += 1
            phase_ports[qpu] = windows, previous_steps + steps

    for (
        block,
        times,
        delays,
        (scoped_hold, scoped_steps),
        (dependency_hold, dependency_steps),
        (link_hold, link_steps),
        (source_window_hold, source_window_steps),
        (receiver_window_hold, receiver_window_steps),
        (shared_window_hold, shared_window_steps),
        ready_at,
        return_ready_at,
        local_tail,
    ) in zip(
        blocks,
        block_times,
        gate_work.block_delays,
        gate_work.block_scoped_holds,
        gate_work.block_dependency_holds,
        gate_work.block_link_holds,
        gate_work.block_source_port_holds,
        gate_work.block_receiver_port_holds,
        gate_work.block_shared_port_work,
        gate_work.block_starts,
        gate_work.block_returns,
        gate_work.block_local_tails,
    ):
        if times is None:
            continue
        start, start_steps = ready_at
        distribute = times.distribution
        teleport = block.protocol == "teleport"
        trips = 2 if teleport else 1
        served = delays * oneq
        served_steps = delays if oneq else 0
        # A positive setup places the hold before its gate even if the gate
        # takes no time. Earlier clocks could lose a short protocol interval.
        setup_has_width = times.setup_floor > setup_rounding_slack
        for gate in block.gate_indices:
            if gate in failed:
                served_ticks = penalty
            else:
                served_ticks = gate_duration(gate)
                if _needs_host_port_reservation(block, times.setup, served_ticks):
                    during, before = host_gate_holds.get(gate, (0, 0))
                    host_gate_holds[gate] = during + 1, before + int(setup_has_width)
            served += served_ticks
            served_steps += int(served_ticks > 0)
        # Both trips must finish before the block releases the root for its
        # dependent local work. A teleport's last trip has only a final message
        # left, which is also a conservative bound for its outward trip.
        tail, tail_steps = local_tail
        followup = classical_floor + tail
        followup_steps = _RETURN_ROUNDING_STEPS * int(classical_floor > 0) + tail_steps
        if not teleport:
            followup += classical_floor + overhead + served
            followup_steps += served_steps + _SETUP_ROUNDING_STEPS * int(
                classical_floor > 0 or overhead > 0
            )
        edges = times.edges
        window = (
            _legacy_phase_floor(clock, distribute, clock.audit_time(distribute))
            if distribute and (start or return_ready_at[0] or tail or len(edges) > 1)
            else 0
        )
        transfer_starts = (ready_at, return_ready_at) if teleport else (ready_at,)
        late_transfers = [
            _ReadyWindow(at, steps, window, 1, 1, followup, followup_steps)
            for at, steps in transfer_starts
            if at and window
        ]
        early_transfers = (
            [
                _ReadyWindow(followup, followup_steps, window, 1, 1, at, steps)
                for at, steps in transfer_starts
            ]
            if tail and window
            else []
        )
        phase = (
            bisect_left(gate_work.global_barriers, block.start_index)
            if gate_work.global_barriers
            else None
        )
        phase_windows = None
        if distribute and edges and phase is not None:
            # Setup advances the root clock through the transfer. A teleport
            # returns at the same instruction, before any later barrier.
            phase_windows = phase_link_windows.setdefault(phase, {})
        for edge in edges:
            links[edge] = links.get(edge, 0) + distribute * trips
            if distribute:
                link_windows.setdefault(edge, Counter())[distribute] += trips
                first, most_steps = link_starts.get(edge, (start, start_steps))
                link_starts[edge] = min(first, start), max(most_steps, start_steps)
                if late_transfers:
                    late_link_transfers.setdefault(edge, []).extend(late_transfers)
                if early_transfers:
                    early_link_transfers.setdefault(edge, []).extend(early_transfers)
                shortest, most_steps = link_followups.get(
                    edge, (followup, followup_steps)
                )
                link_followups[edge] = min(shortest, followup), max(
                    most_steps, followup_steps
                )
                if phase_windows is not None:
                    phase_windows.setdefault(edge, Counter())[distribute] += trips
        # A one-edge path can only form a conflict group whose traffic is
        # already included in that link's occupancy.
        if window and len(edges) > 1:
            route = tuple(sorted(edges))
            route_windows.setdefault(route, Counter())[window] += trips
            timing = _ResourceTiming(start, start_steps, followup, followup_steps)
            if route in route_timings:
                timing = route_timings[route].combined_with(timing)
            route_timings[route] = timing
            if phase is not None:
                phase_routes = phase_route_windows.setdefault(phase, {})
                phase_routes.setdefault(route, Counter())[window] += trips
        if not _needs_host_port_reservation(block, times.setup, served):
            # Instantaneous protocols retain their routed links without a port hold.
            continue
        host_reservations.append((block, times))
        entangler = times.setup
        return_time = times.return_time
        hold = entangler + served + return_time
        source_hold = entangler + (return_time if teleport else 0)
        # Every hold ends by release, which advances the root's clock.
        # Local work depending on that release follows the hold.
        if entangler:
            record_port_timing(block.root_qpu, ready_at, local_tail)
        if teleport and return_time:
            record_port_timing(block.root_qpu, return_ready_at, local_tail)
        # Even a host with zero intrinsic work could wait for its gate.
        record_port_timing(block.remote_qpu, ready_at, local_tail)
        setup_steps = _SETUP_ROUNDING_STEPS * int(times.setup_floor > 0)
        return_steps = _RETURN_ROUNDING_STEPS * int(times.return_floor > 0)
        # The setup hold ends before the gates and disentangler or return.
        # Dependent local work must also follow release.
        source_followup = (
            served + times.return_floor + local_tail[0],
            served_steps + return_steps + local_tail[1],
        )
        record_port_hold(
            block.root_qpu,
            times.setup_floor,
            setup_steps,
            phase,
            ready_at,
            span=(block.start_index, block.start_index),
            followup=source_followup,
        )
        if teleport:
            record_port_hold(
                block.root_qpu,
                times.return_floor,
                return_steps,
                phase,
                return_ready_at,
                span=(block.end_index, block.end_index),
                followup=local_tail,
            )
        host_floor = times.setup_floor + served + times.return_floor
        if dependency_hold > served:
            previous, previous_steps = dependency_port_extensions[block.remote_qpu]
            dependency_port_extensions[block.remote_qpu] = (
                previous + dependency_hold - served,
                previous_steps + dependency_steps,
            )
        if link_hold > served:
            previous, previous_steps = link_port_extensions[block.remote_qpu]
            link_port_extensions[block.remote_qpu] = (
                previous + link_hold - served,
                previous_steps + link_steps,
            )
        if source_window_hold > served:
            previous, previous_steps = source_port_extensions[block.remote_qpu]
            source_port_extensions[block.remote_qpu] = (
                previous + source_window_hold - served,
                previous_steps + source_window_steps,
            )
        if shared_window_hold:
            for gate in (block.start_index, block.end_index):
                boundary = gate_duration(gate)
                shared_window_hold += boundary
                shared_window_steps += int(boundary > 0)
        for window_hold, window_steps, extensions in (
            (receiver_window_hold, receiver_window_steps, receiver_port_extensions),
            (shared_window_hold, shared_window_steps, shared_port_extensions),
        ):
            if window_hold <= served:
                continue
            previous, previous_steps = extensions[block.remote_qpu]
            extensions[block.remote_qpu] = (
                previous + window_hold - served,
                previous_steps + window_steps,
            )
            longest_contended_hold = max(
                longest_contended_hold,
                (
                    times.setup_floor + window_hold + times.return_floor,
                    setup_steps + window_steps + return_steps,
                ),
            )
        window_hold, window_steps = max(
            (link_hold, link_steps),
            (source_window_hold, source_window_steps),
            (receiver_window_hold, receiver_window_steps),
            (shared_window_hold, shared_window_steps),
        )
        if window_hold > served:
            # Setup waits for its root, and the root's dependent local work
            # follows release. Neither interval overlaps the proved hold.
            occupancy = times.setup_floor + window_hold + times.return_floor
            occupancy_steps = setup_steps + window_steps + return_steps
            longest_contended_completion = max(
                longest_contended_completion,
                (
                    start + occupancy + tail,
                    start_steps + occupancy_steps + tail_steps,
                ),
            )
            contended_holds_by_root.setdefault(block.root_phys, []).append(
                (
                    block.start_index,
                    block.end_index,
                    _ReadyWindow(
                        start,
                        start_steps,
                        occupancy,
                        occupancy_steps,
                        1,
                        tail,
                        tail_steps,
                    ),
                )
            )
        # A live copy can carry its hold across a barrier. Count complete holds
        # in their own phase and reserve their ports throughout interior phases.
        host_phase = None
        spans_full_phases = False
        interior, interior_steps = 0, 0
        if phase is not None:
            end_phase = bisect_left(gate_work.global_barriers, block.end_index)
            if phase == end_phase:
                host_phase = phase
            elif phase + 1 < end_phase:
                spans_full_phases = True
                phase_host_changes.setdefault(phase + 1, Counter())[
                    block.remote_qpu
                ] += 1
                phase_host_changes.setdefault(end_phase, Counter())[
                    block.remote_qpu
                ] -= 1
                before, before_steps = phase_prefix[phase + 1]
                after, after_steps = phase_prefix[end_phase]
                interior, interior_steps = after - before, after_steps - before_steps
        # Scoped intervals can overlap global phases. Take the stronger
        # interior bound before counting the setup, first gate, last gate
        # and release, which occur outside the interior intervals.
        uses_scoped = scoped_hold > interior
        if uses_scoped:
            interior, interior_steps = scoped_hold, scoped_steps
        if interior or spans_full_phases:
            boundary_gates = [
                penalty if gate in failed else gate_duration(gate)
                for gate in (block.start_index, block.end_index)
            ]
            boundary = times.setup_floor + sum(boundary_gates) + times.return_floor
            if spans_full_phases:
                prior, prior_steps = phase_port_extensions[block.remote_qpu]
                # Replace the baseline host hold with its boundary work and
                # the resource-limited duration of its complete phases.
                phase_port_extensions[block.remote_qpu] = (
                    prior + boundary - host_floor,
                    prior_steps + 2 * (host_floor == 0),
                )
            extension = interior + boundary - host_floor
            if extension > 0:
                prior, prior_steps = pinned_port_extensions[block.remote_qpu]
                pinned_port_extensions[block.remote_qpu] = (
                    prior + extension,
                    prior_steps + interior_steps + 2 * (host_floor == 0),
                )
                if uses_scoped:
                    scoped_port_extensions.add(block.remote_qpu)
        record_port_hold(
            block.remote_qpu,
            host_floor,
            setup_steps + served_steps + return_steps,
            host_phase,
            ready_at,
            span=(block.start_index, block.end_index),
            followup=local_tail,
        )
        source_acquisitions[block.root_qpu] += int(entangler > 0) + int(
            teleport and return_time > 0
        )
        host_acquisitions[block.remote_qpu] += 1
        host_spans[block.remote_qpu].setdefault(block.root_phys, []).append(
            (block.start_index, block.end_index + 1)
        )
        if source_hold:
            source_roots[block.root_qpu].add(block.root_phys)
        port_floor[block.root_qpu] += source_hold
        root_work[block.root_phys] += source_hold
        port_floor[block.remote_qpu] += hold
        # Earlier clocks rounded the protocol durations as well as their sums.
        # A side with no protocol time has no such rounding to allow for.
        rounding_steps += 8 * int(source_hold > 0)
        host_steps = served_steps + 6 * int(entangler > 0 or return_time > 0)
        longest_hold = max(longest_hold, (hold, host_steps))

    problems: list[str] = []
    expected = len(gate_work.remote) - len(host_of) + len(failed)
    if summary.unschedulable_gates != expected:
        problems.append(
            f"reports {summary.unschedulable_gates} unschedulable gates, the plan "
            f"leaves {expected} unserved"
        )

    def matches_work(reported: float, expected: float, terms: int) -> bool:
        # Earlier versions rounded each distribution before accumulating link
        # usage. A small error per modeled term covers that and older sums.
        return reported == expected or (
            terms > 1
            and reported > 0
            and expected > 0
            and math.isfinite(expected)
            and abs(reported - expected) <= terms * math.ulp(expected)
        )

    reported = dict(summary.link_busy_time)
    link_terms = {edge: sum(windows.values()) for edge, windows in link_windows.items()}
    for edge in sorted(links.keys() | reported.keys()):
        busy = clock.audit_time(links.get(edge, 0))
        if (
            edge not in links
            or edge not in reported
            or not matches_work(reported[edge], busy, link_terms.get(edge, 0))
        ):
            problems.append(
                f"link {edge} accrues {reported.get(edge, 0.0)} busy time, the "
                f"plan's blocks put {busy} on it"
            )

    total_link = clock.audit_time(sum(links.values()))
    if not matches_work(
        summary.entanglement_time,
        total_link,
        sum(link_terms.values()) + max(0, len(link_terms) - 1),
    ):
        problems.append(
            f"entanglement_time is {summary.entanglement_time}, but the plan's "
            f"per-link busy times sum to {total_link}"
        )

    link_window_problems: list[str] = []
    for edge, windows in sorted(link_windows.items()):
        if link_terms[edge] <= link_cap:
            continue
        floor, rounds = _resource_window_floor(windows, link_cap, clock)
        duration = clock.audit_time(floor)
        if rounds > 1 and _below_makespan_floor(makespan, duration, rounds):
            problems.append(
                f"makespan is {makespan}, but link {edge} needs at least {duration} "
                f"for its indivisible transfers on {link_cap} channels"
            )
            continue
        followup, steps = link_followups[edge]
        completion = clock.audit_time(floor + followup)
        if followup and _below_makespan_floor(makespan, completion, rounds + steps):
            link_window_problems.append(
                f"makespan is {makespan}, but link {edge} needs at least {completion} "
                "including the work after its last transfer"
            )
            continue
        first, first_steps = link_starts[edge]
        if first:
            completion = clock.audit_time(first + floor + followup)
            if _below_makespan_floor(
                makespan, completion, first_steps + rounds + steps
            ):
                link_window_problems.append(
                    f"makespan is {makespan}, but link {edge} needs at least {completion} "
                    "including the work needed before its first transfer"
                )
                continue
        if edge in late_link_transfers:
            interval = _late_resource_work_interval(
                late_link_transfers[edge], link_cap, makespan, clock
            )
            if interval is not None:
                start_time, end_time = interval
                link_window_problems.append(
                    f"makespan is {makespan}, but link {edge} needs until at least "
                    f"{end_time} for transfers starting no earlier than {start_time}"
                )
                continue
        if edge in early_link_transfers:
            interval = _late_resource_work_interval(
                early_link_transfers[edge], link_cap, makespan, clock
            )
            if interval is not None:
                followup_time, end_time = interval
                link_window_problems.append(
                    f"makespan is {makespan}, but link {edge} needs at least {end_time} "
                    f"for transfers followed by {followup_time} or more of work"
                )

    occupied_ports = [
        (
            min(capacity, int(summary.peak_ports_in_use[qpu]))
            if qpu < len(summary.peak_ports_in_use)
            else capacity
        )
        for qpu, capacity in enumerate(port_capacities)
    ]
    phase_problem = None
    peak_conflicts: set[int] = set()
    if phase_link_windows or phase_port_windows:
        link_bounds = {
            phase: max(
                _resource_window_floor(windows, link_cap, clock)
                for windows in edges.values()
            )
            for phase, edges in phase_link_windows.items()
        }
        resource_bounds = {}
        pinned_hosts: Counter[int] = Counter()
        for phase in sorted(phase_port_windows.keys() | phase_host_changes):
            pinned_hosts.update(phase_host_changes.get(phase, {}))
            best = (0, 0)
            for qpu, (windows, steps) in phase_port_windows.get(phase, {}).items():
                pinned = pinned_hosts[qpu]
                capacity = occupied_ports[qpu] - pinned
                if (
                    pinned
                    and capacity <= 0
                    and qpu < len(summary.peak_ports_in_use)
                    and (peak := summary.peak_ports_in_use[qpu]) <= pinned
                    and max(windows) > steps * clock_ulp
                ):
                    # Earlier float clocks could round away a short hold far
                    # into the schedule. Require an interval that survives.
                    peak_conflicts.add(qpu)
                    problems.append(
                        f"QPU {qpu} reports a port peak of {peak}, but a global "
                        f"barrier phase needs at least {pinned + 1} to overlap"
                    )
                if capacity > 0 and windows.total() > capacity:
                    floor, _ = _resource_window_floor(windows, capacity, clock)
                    best = max(best, (floor, steps))
            if best[0]:
                resource_bounds[phase] = best
        for phase, routes in phase_route_windows.items():
            bound, _ = _conflicting_route_floors(routes, link_cap, clock)
            if bound[0]:
                resource_bounds[phase] = max(resource_bounds.get(phase, (0, 0)), bound)
        phase_problem = _phased_resource_makespan_problem(
            makespan,
            gate_work.phase_bounds,
            link_bounds,
            resource_bounds,
            clock,
        )
        if phase_host_changes:
            resource_prefix = _phase_prefix(
                max(
                    gate_bound,
                    link_bounds.get(phase, (0, 0)),
                    resource_bounds.get(phase, (0, 0)),
                )
                for phase, gate_bound in enumerate(gate_work.phase_bounds)
            )
            for phase, changes in phase_host_changes.items():
                ticks, steps = resource_prefix[phase]
                for qpu, count in changes.items():
                    previous, previous_steps = phase_port_extensions[qpu]
                    # Each pinned host contributes end prefix minus start prefix.
                    phase_port_extensions[qpu] = (
                        previous - count * ticks,
                        previous_steps - count * steps,
                    )
    # A phase violation already explains why transfers cannot start and
    # finish that early. Use the link-specific explanation otherwise.
    if phase_problem is None:
        problems.extend(link_window_problems)
    else:
        problems.append(phase_problem)

    if (
        len(route_windows) >= 3
        and sum(windows.total() for windows in route_windows.values()) > link_cap
    ):
        (floor, transfers), (complete, steps) = _conflicting_route_floors(
            route_windows, link_cap, clock, route_timings
        )
        duration = clock.audit_time(floor)
        if _below_makespan_floor(makespan, duration, transfers):
            problems.append(
                f"makespan is {makespan}, but pairwise conflicting routes "
                f"need at least {duration} for their transfers"
            )
        elif phase_problem is None and complete > floor:
            duration = clock.audit_time(complete)
            if _below_makespan_floor(makespan, duration, steps):
                problems.append(
                    f"makespan is {makespan}, but pairwise conflicting routes need at least "
                    f"{duration} including work before and after their transfers"
                )

    for qpu, (windows, capacity) in enumerate(zip(port_windows, occupied_ports)):
        if capacity == 0 or sum(windows.values()) <= capacity:
            continue
        floor, rounds = _resource_window_floor(windows, capacity, clock)
        duration = clock.audit_time(floor)
        if rounds > 1 and _below_makespan_floor(makespan, duration, port_steps[qpu]):
            problems.append(
                f"makespan is {makespan}, but QPU {qpu} needs at least {duration} "
                f"for its port holds on {capacity} ports"
            )
            continue
        if phase_problem is not None:
            continue
        if qpu in late_port_holds:
            interval = _late_resource_work_interval(
                late_port_holds[qpu], capacity, makespan, clock
            )
            if interval is not None:
                start_time, end_time = interval
                problems.append(
                    f"makespan is {makespan}, but QPU {qpu} needs until at least "
                    f"{end_time} for port holds starting no earlier than {start_time}"
                )
                continue
        if qpu in early_port_holds:
            interval = _late_resource_work_interval(
                early_port_holds[qpu], capacity, makespan, clock
            )
            if interval is not None:
                followup_time, end_time = interval
                problems.append(
                    f"makespan is {makespan}, but QPU {qpu} needs at least "
                    f"{end_time} for port holds followed by {followup_time} or more of work"
                )

    gate_time = gate_work.local_work.copy()
    work_counts = gate_work.local_counts.copy()
    for gate_index, host in host_of.items():
        if gate_index not in failed:
            gate_ticks = gate_duration(gate_index)
            gate_time[host] += gate_ticks
            work_counts[host] += int(gate_ticks > 0)
    for qpu, (busy, work) in enumerate(zip(summary.qpu_busy_time, gate_time)):
        duration = clock.audit_time(work)
        if not matches_work(busy, duration, work_counts[qpu]):
            problems.append(
                f"QPU {qpu} accrues {busy} gate time, its gates take {duration}"
            )

    scoped_barriers = (
        _scoped_port_barriers(
            gate_work.scoped_barriers,
            [roots | spans.keys() for roots, spans in zip(source_roots, host_spans)],
        )
        if gate_work.scoped_barriers
        else {}
    )
    if phase_problem is None:
        for qpu, scopes in sorted(scoped_barriers.items()):
            capacity = occupied_ports[qpu]
            if not capacity or qpu not in scoped_port_holds:
                continue
            boundaries = sorted([*gate_work.global_barriers, *scopes])
            floor, steps = _scoped_port_hold_floor(
                scoped_port_holds[qpu], boundaries, capacity, clock
            )
            duration = clock.audit_time(floor)
            if _below_makespan_floor(makespan, duration, steps):
                problems.append(
                    f"makespan is {makespan}, but QPU {qpu} needs at least {duration} "
                    "for port holds between barriers over all its block roots"
                )
    barrier_limits = (
        _barrier_port_peak_bounds(
            host_reservations, gate_work.global_barriers, scoped_barriers, n_qpus
        )
        if gate_work.global_barriers or scoped_barriers
        else None
    )
    host_gate_peaks = [(0, 0)] * n_qpus
    local_host_busy = [(0, 0, 0, 0)] * n_qpus
    local_busy_by_wire: dict[int, tuple[int, int, int]] = {}
    held_on_host_wires = _host_gate_hold_counts(
        (block for block, _ in host_reservations), gate_work.host_operands
    )
    for gate in chain(host_gate_holds, gate_work.local_host_times):
        during, before = host_gate_holds.get(gate, (0, 0))
        during = max(during, held_on_host_wires.get(gate, 0))
        local_time = gate_work.local_host_times.get(gate)
        if during < 2 and local_time is None:
            continue
        if local_time is not None:
            host, duration = local_time
        else:
            host, duration = host_of[gate], gate_duration(gate)
        floor = _legacy_phase_floor(clock, duration, clock.audit_time(duration))
        if local_time is not None:
            wires = gate_work.host_operands[gate]
            previous, covered_holds, anchors = max(
                local_busy_by_wire.get(wire, (0, 0, 0)) for wire in wires
            )
            volume = during * floor
            # An operation follows each operand's earlier work. Continue
            # only the strongest serial chain so parallel holds are not
            # double-counted. A zero-time operation can still join wires.
            current = (
                previous + volume,
                covered_holds + (during if volume else 0),
                anchors + int(volume > 0),
            )
            for wire in wires:
                local_busy_by_wire[wire] = current
            if volume and current[0] > local_host_busy[host][0]:
                local_host_busy[host] = (*current, gate)
        # Operand copies and any holds spanning this operation on a common
        # wire coexist. A remote gate that can round away only proves the
        # overlap from setup intervals with demonstrably positive width.
        required = during if 2 * floor > clock_ulp else before
        if during >= 2 and required > host_gate_peaks[host][0]:
            host_gate_peaks[host] = required, gate
    dependent_port_peaks = [0] * n_qpus
    for qpu, duration, simultaneous in gate_work.port_overlap_windows:
        # An earlier float clock could erase a short reservation. Require
        # enough time to survive rounding its setup and served gate.
        if duration > (_SETUP_ROUNDING_STEPS + 1) * clock_ulp:
            dependent_port_peaks[qpu] = max(dependent_port_peaks[qpu], simultaneous)
    for qpu, peak in enumerate(summary.peak_ports_in_use[:n_qpus]):
        required, gate = host_gate_peaks[qpu]
        if required > peak:
            peak_conflicts.add(qpu)
            reason = (
                f"local instruction {gate} overlaps at least {required} host holds"
                if gate in gate_work.local_host_times
                else f"remote gate {gate} needs at least {required} host ports at once"
            )
            problems.append(f"QPU {qpu} reports a port peak of {peak}, but {reason}")
            continue
        required = dependent_port_peaks[qpu]
        if required > peak and qpu not in peak_conflicts:
            peak_conflicts.add(qpu)
            problems.append(
                f"QPU {qpu} reports a port peak of {peak}, but dependent reservations "
                f"need at least {required} ports at once"
            )
            continue
        acquisitions = source_acquisitions[qpu] + host_acquisitions[qpu]
        if peak > acquisitions:
            label = "acquisition" if acquisitions == 1 else "acquisitions"
            problems.append(
                f"QPU {qpu} reports a peak of {peak} ports, but its plan has "
                f"only {acquisitions} port {label}"
            )
            continue
        # The setup advances the root's clock, so its source holds are serial.
        # Releasing a block advances that clock through its host hold. A later
        # block on the same root can overlap it only if setup was encountered
        # before that release. Both endpoints of the instruction span are live
        # because setups precede releases at a shared instruction.
        source_peak = len(source_roots[qpu])
        spans_by_root = host_spans[qpu]
        if peak > source_peak + len(spans_by_root):
            host_peak = sum(_peak_overlap(spans) for spans in spans_by_root.values())
            simultaneous = source_peak + host_peak
            if peak > simultaneous:
                problems.append(
                    f"QPU {qpu} reports a peak of {peak} ports, but only {simultaneous} "
                    f"can overlap given its host holds and distinct source qubits"
                )
                continue
        if barrier_limits is not None and peak > barrier_limits[qpu]:
            barriers = (
                "barriers over its block roots"
                if qpu in scoped_barriers
                else "its global barriers"
            )
            problems.append(
                f"QPU {qpu} reports a peak of {peak} ports, but {barriers} "
                f"allow at most {barrier_limits[qpu]} to overlap"
            )

    def hold_extension_problem(
        qpu: int, busy: float, bound: tuple[int, int], reason: str
    ) -> str | None:
        extension, extension_steps = bound
        if not extension:
            return None
        windows = port_windows[qpu]
        required = sum(ticks * count for ticks, count in windows.items()) + extension
        # Earlier clocks rounded additions, interval subtraction and port-busy
        # sums at the scale of the schedule.
        steps = port_steps[qpu] + extension_steps + 2 * windows.total()
        clock_ulp = clock.ticks(math.ulp(max(makespan, busy)))
        minimum_busy = clock.audit_time(max(0, required - steps * clock_ulp))
        if busy >= minimum_busy:
            return None
        return (
            f"QPU {qpu} accrues {busy} port-busy time, the plan needs at least "
            f"{clock.audit_time(required)} including holds through {reason}"
        )

    for qpu, (busy, held) in enumerate(zip(summary.port_busy_time, port_floor)):
        duration = clock.audit_time(held)
        if (
            held > 0
            and duration == 0
            and qpu < len(summary.peak_ports_in_use)
            and summary.peak_ports_in_use[qpu] == 0
        ):
            problems.append(
                f"QPU {qpu} reports no occupied ports, but its blocks hold ports "
                "for a positive time that rounds to zero"
            )
        # Historical summaries subtracted rounded absolute times to measure a
        # hold. Allow slight drift at the hold's scale, including far into a
        # schedule, where a tolerance tied to makespan could hide a missing hold.
        differs = math.ulp(duration) == math.ulp(0.0) or not math.isclose(
            busy, duration, rel_tol=1e-9
        )
        if busy < duration and differs:
            problems.append(
                f"QPU {qpu} accrues {busy} port-busy time, its blocks hold ports "
                f"for at least {duration}"
            )
        elif host_acquisitions[qpu] == 0 and busy > duration and differs:
            # Only host ports can remain occupied while a gate waits.
            problems.append(
                f"QPU {qpu} accrues {busy} port-busy time, its source ports "
                f"are occupied for {duration}"
            )
        else:
            port_timing = port_timings.get(qpu)
            if (
                phase_problem is None
                and qpu not in peak_conflicts
                and host_acquisitions[qpu]
                and port_timing is not None
                and (port_timing.start or port_timing.followup)
                and busy
                and occupied_ports[qpu]
            ):
                # Earlier clocks could round timestamps and the differences
                # and sums used to publish busy time.
                time_ulp = math.ulp(makespan)
                step = clock.ticks(time_ulp) if time_ulp > math.ulp(0.0) else 0
                start = max(0, port_timing.start - port_timing.start_steps * step)
                tail = max(0, port_timing.followup - port_timing.followup_steps * step)
                available = _budget_over(
                    occupied_ports[qpu],
                    makespan,
                    scale=clock.scale,
                    excluded_ticks=start + tail,
                )
                busy_ulp = math.ulp(max(makespan, busy))
                acquisitions = source_acquisitions[qpu] + host_acquisitions[qpu]
                tally_slack = (
                    2 * acquisitions * busy_ulp if busy_ulp > math.ulp(0.0) else 0.0
                )
                if busy - available > tally_slack:
                    bounds = []
                    if port_timing.start:
                        earliest = clock.audit_time(port_timing.start)
                        bounds.append(f"its first hold cannot start before {earliest}")
                    if port_timing.followup:
                        later_work = clock.audit_time(port_timing.followup)
                        bounds.append(
                            f"its last hold must leave at least {later_work} "
                            "for subsequent work depending on its root"
                        )
                    problems.append(
                        f"QPU {qpu} accrues {busy} port-busy time, but "
                        f"{' and '.join(bounds)} in a {makespan} makespan"
                    )
            barriers = (
                "scoped barriers"
                if qpu in scoped_port_extensions
                else "global barriers"
            )
            extension_problem = hold_extension_problem(
                qpu, busy, pinned_port_extensions[qpu], barriers
            )
            if extension_problem is not None:
                problems.append(extension_problem)
                continue
            volume, covered_holds, anchors, gate = local_host_busy[qpu]
            if volume:
                # Compare this chain independently of other bounds. Allow
                # for legacy rounding at each operation, subtraction of
                # hold endpoints, and the sum of busy times.
                busy_ulp = math.ulp(max(makespan, busy))
                acquisitions = source_acquisitions[qpu] + host_acquisitions[qpu]
                slack = (
                    clock.ticks(busy_ulp) * (2 * covered_holds + acquisitions)
                    if busy_ulp > math.ulp(0.0)
                    else 0
                )
                if busy < clock.audit_time(max(0, volume - slack)):
                    where = (
                        f"local instruction {gate}"
                        if anchors == 1
                        else f"serial local instructions ending at {gate}"
                    )
                    problems.append(
                        f"QPU {qpu} accrues {busy} port-busy time, but its holds "
                        f"through {where} need at least "
                        f"{clock.audit_time(volume)}"
                    )
                    continue
            extension_problem = hold_extension_problem(
                qpu, busy, dependency_port_extensions[qpu], "gate dependencies"
            )
            if (
                extension_problem is None
                and phase_problem is None
                and phase_port_extensions[qpu][0] > pinned_port_extensions[qpu][0]
            ):
                extension_problem = hold_extension_problem(
                    qpu,
                    busy,
                    phase_port_extensions[qpu],
                    "serialized resources in global barrier phases",
                )
            if extension_problem is None and phase_problem is None:
                extension_problem = hold_extension_problem(
                    qpu, busy, link_port_extensions[qpu], "dependent link transfers"
                )
            if extension_problem is None and phase_problem is None:
                extension_problem = hold_extension_problem(
                    qpu,
                    busy,
                    source_port_extensions[qpu],
                    "dependent source-port reservations",
                )
            if extension_problem is None and phase_problem is None:
                extension_problem = hold_extension_problem(
                    qpu,
                    busy,
                    receiver_port_extensions[qpu],
                    "dependent receiver-port reservations",
                )
            if extension_problem is None and phase_problem is None:
                extension_problem = hold_extension_problem(
                    qpu,
                    busy,
                    shared_port_extensions[qpu],
                    "reservations within multiple host holds",
                )
            if extension_problem is not None:
                problems.append(extension_problem)
    if phase_problem is None:
        longest_hold = max(longest_hold, longest_contended_hold)
    hold, hold_steps = longest_hold
    hold_duration = clock.audit_time(hold)
    if _below_makespan_floor(makespan, hold_duration, hold_steps):
        problems.append(
            f"makespan is {makespan}, shorter than the {hold_duration} one block "
            "holds its host's port for"
        )

    cat_roots_of: dict[int, set[int]] = {}
    for block in blocks:
        if block.protocol == "cat":
            for gate_index in block.gate_indices:
                cat_roots_of.setdefault(gate_index, set()).add(block.root_phys)
    qubit_chain = [work + held for work, held in zip(load, root_work)]
    for gate_index, qubits in gate_work.remote:
        if gate_index not in host_of or gate_index in failed:
            rounding_steps += 1
            for qubit in qubits:
                qubit_chain[qubit] += penalty
            continue
        gate_ticks = gate_duration(gate_index)
        rounding_steps += int(gate_ticks > 0)
        cat_roots = cat_roots_of.get(gate_index, ())
        for qubit in qubits:
            if qubit not in cat_roots:
                qubit_chain[qubit] += gate_ticks
    busiest = clock.audit_time(max(qubit_chain, default=0))
    if _below_makespan_floor(makespan, busiest, rounding_steps):
        problems.append(
            f"makespan is {makespan}, below the {busiest} of gates, entanglers, "
            "teleport returns and penalties the plan serialises on one qubit"
        )
    # Keep the existing resource diagnostic when it already proves a violation.
    scoped_combined = (0, 0)
    if not problems and gate_work.scoped_barriers:
        (floor, steps), scoped_combined = _scoped_phase_floors(
            gate_work,
            len(mapped.data),
            blocks,
            block_times,
            link_cap,
            clock,
        )
        duration = clock.audit_time(floor)
        if _below_makespan_floor(makespan, duration, steps):
            problems.append(
                f"makespan is {makespan}, but link transfers in phases separated by "
                f"barriers over their roots need at least {duration}"
            )
    if not problems:
        completion, steps = longest_contended_completion
        duration = clock.audit_time(completion)
        if _below_makespan_floor(makespan, duration, steps):
            problems.append(
                f"makespan is {makespan}, but a contended host hold and its root "
                f"dependencies need at least {duration}"
            )
        else:
            completion, steps = max(
                (
                    _serial_contended_completion(root_holds)
                    for root_holds in contended_holds_by_root.values()
                    if len(root_holds) > 1
                ),
                default=(0, 0),
            )
            duration = clock.audit_time(completion)
            if _below_makespan_floor(makespan, duration, steps):
                problems.append(
                    f"makespan is {makespan}, but serial contended host holds on "
                    f"the same root need at least {duration}"
                )
    if not problems:
        floor, steps = scoped_combined
        duration = clock.audit_time(floor)
        if _below_makespan_floor(makespan, duration, steps):
            problems.append(
                f"makespan is {makespan}, but local work and link transfers ordered "
                f"by barriers need at least {duration}"
            )
    return problems


def _resource_window_floor(
    windows: Counter[int], capacity: int, clock: _EntanglementClock
) -> tuple[int, int]:
    """Bound how long one channel or port must hold whole intervals."""
    counts = [0]
    workloads = [0]
    durations: list[int] = []
    for duration, count in sorted(windows.items(), reverse=True):
        duration = _legacy_phase_floor(clock, duration, clock.audit_time(duration))
        durations.append(duration)
        counts.append(counts[-1] + count)
        workloads.append(workloads[-1] + count * duration)

    def prefix_duration(count: int) -> int:
        if count == 0:
            return 0
        group = bisect_left(counts, count)
        return workloads[group] - (counts[group] - count) * durations[group - 1]

    floor = (0, 0)
    for seen in counts[1:]:
        rounds = (seen + capacity - 1) // capacity
        # This many of the longest windows already force one resource to
        # hold `rounds` of them. Sum the shortest `rounds` of that group.
        selected = (rounds - 1) * capacity + 1
        work = prefix_duration(selected) - prefix_duration(selected - rounds)
        floor = max(floor, (work, rounds))
    return floor


@dataclass(frozen=True)
class _ReadyWindow:
    """Readiness, occupancy and follow-up work for identical resource windows."""

    start: int
    start_steps: int
    duration: int
    duration_steps: int
    count: int
    followup: int
    followup_steps: int


def _serial_contended_completion(
    holds: Sequence[tuple[int, int, _ReadyWindow]],
) -> tuple[int, int]:
    """Use completed host holds as readiness bounds for their root's next setup."""
    ordered = sorted(holds, key=lambda hold: hold[1])
    ends = [end for _, end, _ in ordered]
    releases = [(0, 0)]
    completion = (0, 0)
    for start, _, hold in ordered:
        # Setups precede releases at a shared instruction. Only strictly
        # earlier endings can force this root to wait for another host.
        prior_release = releases[bisect_left(ends, start)]
        start_ticks, start_steps = max(prior_release, (hold.start, hold.start_steps))
        finish = start_ticks + hold.duration, start_steps + hold.duration_steps
        releases.append(max(releases[-1], finish))
        completion = max(
            completion, (finish[0] + hold.followup, finish[1] + hold.followup_steps)
        )
    return completion


def _late_resource_work_interval(
    windows: Sequence[_ReadyWindow],
    capacity: int,
    makespan: float,
    clock: _EntanglementClock,
) -> tuple[float, float] | None:
    """Find late windows whose required duration exceeds the deadline."""
    if sum(window.count for window in windows) <= capacity:
        return None

    by_start = sorted(windows, key=lambda window: window.start, reverse=True)
    short_window = by_start[0].duration
    short_followup = by_start[0].followup
    count = work = start_steps = duration_steps = followup_steps = 0
    strongest = begin = 0
    for start, group in groupby(by_start, key=lambda window: window.start):
        # Every window seen so far must fit after this readiness threshold.
        for window in group:
            count += window.count
            work += window.duration * window.count
            short_window = min(short_window, window.duration)
            short_followup = min(short_followup, window.followup)
            start_steps = max(start_steps, window.start_steps)
            duration_steps += window.duration_steps
            followup_steps = max(followup_steps, window.followup_steps)
        if count <= capacity:
            continue
        rounds = (count + capacity - 1) // capacity
        average = (work + capacity - 1) // capacity
        end = start + max(average, rounds * short_window) + short_followup
        if end > strongest and _below_makespan_floor(
            makespan,
            clock.audit_time(end),
            start_steps + duration_steps + followup_steps,
        ):
            strongest, begin = end, start
    if strongest:
        return clock.audit_time(begin), clock.audit_time(strongest)
    return None


@dataclass(frozen=True)
class _ResourceTiming:
    """Minimum surrounding work and maximum rounding steps for resource intervals."""

    start: int
    start_steps: int
    followup: int
    followup_steps: int

    def combined_with(self, other: _ResourceTiming) -> _ResourceTiming:
        return _ResourceTiming(
            min(self.start, other.start),
            max(self.start_steps, other.start_steps),
            min(self.followup, other.followup),
            max(self.followup_steps, other.followup_steps),
        )


def _conflicting_route_floors(
    route_windows: dict[tuple[QpuEdge, ...], Counter[int]],
    link_capacity: int,
    clock: _EntanglementClock,
    route_timings: dict[tuple[QpuEdge, ...], _ResourceTiming] | None = None,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Bound transfer duration and completion for routes with pairwise shared links.

    Group heavier routes first. Link masks keep the remaining candidates
    adjacent to every chosen route, without enumerating all route subsets.
    """
    if len(route_windows) < 3:
        return (0, 0), (0, 0)

    route_work = {
        route: sum(duration * count for duration, count in windows.items())
        for route, windows in route_windows.items()
    }
    routes = sorted(
        route_windows, key=lambda route: (route_work[route], route), reverse=True
    )
    link_routes: dict[QpuEdge, int] = {}
    for index, route in enumerate(routes):
        bit = 1 << index
        for edge in route:
            link_routes[edge] = link_routes.get(edge, 0) | bit

    best = best_complete = (0, 0)
    remaining = (1 << len(routes)) - 1
    while remaining:
        candidates = remaining
        shared_links: set[QpuEdge] | None = None
        windows: Counter[int] = Counter()
        timing = None
        total = count = 0
        while candidates:
            bit = candidates & -candidates
            route = routes[bit.bit_length() - 1]
            total += route_work[route]
            windows.update(route_windows[route])
            if route_timings is not None:
                route_timing = route_timings[route]
                timing = (
                    route_timing
                    if timing is None
                    else timing.combined_with(route_timing)
                )
            count += 1
            if shared_links is None:
                shared_links = set(route)
            else:
                shared_links.intersection_update(route)
            conflicting = 0
            for edge in route:
                conflicting |= link_routes[edge]
            remaining ^= bit
            candidates &= conflicting & remaining
        if count >= 3 and not shared_links:
            # For each pair, the sum of their active transfers is at most
            # link_capacity. At most one route can use more than half the
            # channels. Each extra channel on that route leaves one fewer
            # channel for every other route in the group.
            parallel = count * (link_capacity // 2) + (link_capacity % 2)
            transfers = windows.total()
            if transfers <= parallel:
                continue
            average_floor = (total + parallel - 1) // parallel
            whole_floor, rounds = _resource_window_floor(windows, parallel, clock)
            work, negative_steps = max(
                (average_floor, -transfers), (whole_floor, -rounds)
            )
            best = max(best, (work, negative_steps))
            if timing is not None:
                best_complete = max(
                    best_complete,
                    (
                        timing.start + work + timing.followup,
                        negative_steps
                        - (timing.start_steps if timing.start else 0)
                        - (timing.followup_steps if timing.followup else 0),
                    ),
                )
    duration, negative_steps = best
    completion, negative_complete_steps = best_complete
    return (duration, -negative_steps), (completion, -negative_complete_steps)


def _normalized_port_budget(
    ports_per_qpu: int | Sequence[int] | None, arch: MultiQPUArchitecture
) -> list[int]:
    """Resolve the comm-port budget to one non-negative integer per QPU."""
    n_qpus = arch.cfg.n_qpus
    if ports_per_qpu is None:
        return arch._communication_port_counts()
    if _is_integral_index(ports_per_qpu):
        return [
            _validated_nonnegative_int(ports_per_qpu, label="ports_per_qpu")
        ] * n_qpus
    if isinstance(ports_per_qpu, str | bytes | bytearray) or not isinstance(
        ports_per_qpu, Sequence
    ):
        raise ValueError("ports_per_qpu must be an integer or a sequence of integers")
    if _physical_count(ports_per_qpu) != n_qpus:
        raise ValueError("ports_per_qpu length must match n_qpus")
    return [
        _validated_nonnegative_int(value, label=f"ports_per_qpu[{index}]")
        for index, value in enumerate(ports_per_qpu)
    ]


def _require_schedule_plan_for(
    plan: AggregationPlan,
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    ports: Sequence[int],
) -> None:
    """Validate a supplied plan before resolving its routes and port holds."""
    if not isinstance(plan, AggregationPlan):
        raise ValueError("plan must be an AggregationPlan")
    _require_plan_for(plan, mapped, arch)
    _require_cat_copy_semantics(plan, mapped)
    if not isinstance(plan.peak_cat_copies, Sequence) or len(
        plan.peak_cat_copies
    ) != len(ports):
        raise ValueError("plan.peak_cat_copies must contain one count per QPU")
    for qpu, peak in enumerate(plan.peak_cat_copies):
        _validated_nonnegative_int(peak, label=f"plan.peak_cat_copies[{qpu}]")


def _schedule_plan_port_problem(
    plan: AggregationPlan, blocks: Sequence[RemoteBlock], ports: Sequence[int]
) -> str | None:
    """Check the reservations for the chosen execution of a plan."""
    shortfall = None
    if blocks is plan.blocks:
        # The requested plan's peak includes any blocks removed by routing.
        for qpu, peak in enumerate(plan.peak_cat_copies):
            if int(peak) > ports[qpu]:
                shortfall = f"QPU {qpu} holds {peak} cat copies, budget is {ports[qpu]}"
                break
    if shortfall is None:
        shortfall = _plan_port_shortfall(blocks, ports)
    if shortfall is not None:
        return (
            "aggregation plan exceeds the schedule's comm-port budget "
            f"({shortfall}); build the plan with the same ports_per_qpu"
        )
    return None


def _peak_overlap(intervals: Sequence[tuple[int, int]]) -> int:
    """Return the largest number of intervals that overlap at one instant.

    A half-open convention is used: an interval that ends exactly when another
    begins does not count as concurrent, which matches a port being handed
    straight from one block to the next.
    """
    if not intervals:
        return 0
    events: list[tuple[int, int]] = []
    for start, end in intervals:
        if end <= start:
            continue
        events.append((start, 1))
        events.append((end, -1))
    if not events:
        return 0
    # Releases at a shared timestamp are applied before acquisitions.
    events.sort(key=lambda event: (event[0], event[1]))
    live = 0
    peak = 0
    for _time, delta in events:
        live += delta
        if live > peak:
            peak = live
    return peak
