# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
)
from fractions import Fraction
from numbers import Integral, Real
from operator import index
from typing import SupportsFloat, SupportsIndex, TypeGuard, cast

import numpy as np


def _decimal_work_context(precision: int) -> Context:
    """Create a numerical work context independent of application settings."""
    return Context(
        prec=precision,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        capitals=1,
        clamp=0,
        flags=[],
        traps=[InvalidOperation, DivisionByZero, Overflow],
    )


def is_boolean(value: object) -> bool:
    """True for a Python or NumPy boolean.

    ``type(value) is bool`` misses ``numpy.bool_``, which ``float()`` then
    accepts as 0.0 or 1.0, so a validator that promises to reject booleans has
    to check for both before converting.
    """
    return isinstance(value, bool | np.bool_)


def _is_integral_index(value: object) -> TypeGuard[Integral]:
    """Require an integer index, excluding booleans and unit-bearing durations."""
    # NumPy registers timedelta64 as Integral, but durations cannot be indices.
    return type(value) is int or (
        type(value) is not bool
        and isinstance(value, Integral)
        and isinstance(value, SupportsIndex)
    )


def validate_nonnegative_integral(value: object, *, label: str) -> int:
    """Return a non-negative integer index with no units."""
    if not _is_integral_index(value):
        raise ValueError(f"{label} must be a non-negative integer")
    out = int(value)
    if out < 0:
        raise ValueError(f"{label} must be non-negative")
    return out


def _unwrap_numeric_array(value: np.ndarray) -> object:
    """Read a zero-dimensional numeric array without implicit float conversion."""
    scalar: object = value
    visited: set[int] = set()
    while isinstance(scalar, np.ndarray):
        if scalar.ndim != 0 or scalar.dtype.kind in "bcmM":
            raise TypeError("expected a real, unitless scalar")
        if id(scalar) in visited:
            raise TypeError("a recursive NumPy array cannot be converted to a number")
        visited.add(id(scalar))
        scalar = scalar[()]
    return scalar


def _coerce_unitless_float(value: object) -> float:
    """Convert real scalars without dropping units or imaginary components."""
    if type(value) is float:
        return value
    if isinstance(value, np.ndarray):
        value = _unwrap_numeric_array(value)
    if is_boolean(value) or isinstance(
        value, complex | np.complexfloating | np.datetime64 | np.timedelta64
    ):
        raise TypeError("expected a real, unitless scalar")
    return float(cast(SupportsFloat | SupportsIndex | str, value))


def _unwrapped_numeric_scalar(value: object) -> object:
    if isinstance(value, np.ndarray):
        value = _unwrap_numeric_array(value)
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value).decode("ascii")
    return value


def _ordered_scalar(value: object, rounded: float) -> float | Decimal:
    """Recover an ordered real scalar after successful float coercion."""
    try:
        value = _unwrapped_numeric_scalar(value)
        if isinstance(value, str):
            parsed = Decimal(value)
            return parsed if parsed.is_finite() else rounded
    except (InvalidOperation, UnicodeDecodeError):
        return rounded
    if isinstance(value, Real | Decimal):
        return cast(float | Decimal, value)
    return rounded


def _precise_unit_endpoint(value: object, rounded: float) -> float | Decimal:
    """Recover the input value when rounding placed it at 0 or 1."""
    if type(value) is float or rounded not in (0.0, 1.0):
        return rounded
    return _ordered_scalar(value, rounded)


def _is_negative_number(value: object, rounded: int | float) -> bool:
    """Distinguish negative underflow from a supplied signed zero."""
    if rounded != 0 or math.copysign(1.0, rounded) > 0:
        return rounded < 0
    if _precise_unit_endpoint(value, rounded) < 0:
        return True
    # float() can underflow exponents outside Decimal's supported range.
    # In a successfully parsed decimal the significand still gives its sign.
    try:
        scalar = _unwrapped_numeric_scalar(value)
        if isinstance(scalar, str):
            return Decimal(scalar.lower().partition("e")[0]) < 0
    except (InvalidOperation, UnicodeDecodeError):
        pass
    return False


def _validate_nonnegative_number[Number: int | float](
    value: object, *, label: str, coerce: Callable[[object], Number]
) -> Number:
    if is_boolean(value):
        raise ValueError(f"{label} must be numeric, not boolean")
    try:
        out = coerce(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be numeric") from None
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite")
    if _is_negative_number(value, out):
        raise ValueError(f"{label} must be non-negative")
    return out


def validate_nonnegative_finite_float(value: object, *, label: str) -> float:
    """Return a finite non-negative float, rejecting booleans."""
    return _validate_nonnegative_number(
        value, label=label, coerce=_coerce_unitless_float
    )


def _coerce_binary_weight(value: object, *, allow_text: bool = True) -> int | float:
    """Use a float unless it would round a supplied integer."""
    if type(value) is float:
        return value
    scalar = _unwrap_numeric_array(value) if isinstance(value, np.ndarray) else value
    if not allow_text and isinstance(scalar, str | bytes | bytearray | memoryview):
        raise TypeError("expected a numeric scalar")
    if _is_integral_index(scalar):
        integer = int(scalar)
    elif isinstance(scalar, SupportsIndex) and not isinstance(scalar, SupportsFloat):
        integer = index(scalar)
    else:
        rounded = _coerce_unitless_float(scalar)
        if math.isfinite(rounded) and abs(rounded) >= 2**53:
            if isinstance(scalar, SupportsIndex):
                # A wrapper can supply both a rounded float and an exact index.
                # Keep the index when both describe the same floating value.
                try:
                    indexed = index(scalar)
                    if indexed != rounded and float(indexed) == rounded:
                        return indexed
                except (TypeError, ValueError, OverflowError):
                    pass
            original = _ordered_scalar(scalar, rounded)
            if isinstance(original, Decimal | Fraction | np.floating):
                numerator, denominator = original.as_integer_ratio()
                if denominator == 1 and numerator != rounded:
                    return int(numerator)
        return rounded
    rounded = float(integer)
    return integer if integer != rounded else rounded


def _validate_interaction_weight(value: object) -> int | float:
    """Validate an edge weight, keeping integer precision beyond binary64."""
    if is_boolean(value):
        raise ValueError("weights must be numeric values, not booleans")
    try:
        weight = _coerce_binary_weight(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("weights must be numeric") from None
    if not math.isfinite(weight):
        raise ValueError("weights must be finite")
    if _is_negative_number(value, weight):
        raise ValueError("weights must be non-negative")
    return weight


def float_count(value: int, *, label: str) -> float:
    """Return a validated count as a float, refusing one beyond float range.

    A count is any non-negative integer, but the cost formulas multiply it by a
    float, and an integer above about 1.8e308 cannot be converted at all.
    """
    try:
        return float(value)
    except OverflowError:
        raise ValueError(f"{label} is too large to compute with") from None


def validate_finite_result(value: float, *, label: str) -> float:
    """Return a computed result only if it remains finite."""
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _sum_finite_floats(terms: Sequence[float]) -> float:
    """Sum finite floats, recovering from overflow in a rounded partial sum."""
    try:
        return math.fsum(terms)
    except OverflowError:
        # A partial can round up to the overflow threshold even when its
        # low-order correction would keep the final rounded sum finite.
        return float(sum((Fraction(float(term)) for term in terms), Fraction()))


def _sum_finite_weights(terms: Sequence[int | float]) -> float:
    """Round an interaction-weight sum once, even for large integer terms."""
    if any(
        type(term) is not float
        and isinstance(term, Integral)
        and int(term) != float(term)
        for term in terms
    ):
        exact = (
            Fraction(int(term) if isinstance(term, Integral) else float(term))
            for term in terms
        )
        return float(sum(exact, Fraction()))
    return _sum_finite_floats(terms)
