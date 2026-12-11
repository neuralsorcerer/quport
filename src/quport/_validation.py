# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from numbers import Integral
from typing import SupportsFloat, SupportsIndex, TypeGuard, cast

import numpy as np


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
    """Return a non-negative integer, rejecting booleans and non-integral values."""
    if type(value) is bool or not isinstance(value, Integral):
        raise ValueError(f"{label} must be a non-negative integer")
    out = int(value)
    if out < 0:
        raise ValueError(f"{label} must be non-negative")
    return out


def validate_nonnegative_finite_float(value: object, *, label: str) -> float:
    """Return a finite non-negative float, rejecting booleans."""
    if is_boolean(value):
        raise ValueError(f"{label} must be numeric, not boolean")
    try:
        out = float(cast(SupportsFloat | SupportsIndex | str, value))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be numeric") from None
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite")
    if out < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return out


def _coerce_binary_weight(value: SupportsFloat | SupportsIndex | str) -> int | float:
    """Use a float unless it would round a supplied integer."""
    if type(value) is float:
        return value
    if isinstance(value, Integral):
        integer = int(value)
        rounded = float(integer)
        return integer if integer != rounded else rounded
    return float(value)


def _validate_interaction_weight(value: object) -> int | float:
    """Validate an edge weight, keeping integer precision beyond binary64."""
    if is_boolean(value):
        raise ValueError("weights must be numeric values, not booleans")
    try:
        weight = _coerce_binary_weight(cast(SupportsFloat | SupportsIndex | str, value))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("weights must be numeric") from None
    if not math.isfinite(weight):
        raise ValueError("weights must be finite")
    if weight < 0.0:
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
