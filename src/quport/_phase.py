# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exact arithmetic for numeric quantum phases."""

from fractions import Fraction
from math import isfinite, tau
from sys import float_info
from typing import Literal, TypeAlias

_MAX_FINITE = Fraction(float_info.max)
_TAU = Fraction(tau)

_PhaseBinding: TypeAlias = Literal["header", "gate", "wrapped-gate"]
_QASM_PHASE_BINDING_COMMENTS: dict[_PhaseBinding, str] = {
    "header": "// quport: phase binding header",
    "gate": "// quport: phase binding gate",
    "wrapped-gate": "// quport: phase binding wrapped gate",
}


def finite_phase_angle(value: object) -> float | None:
    """Return the angle used by Qiskit's numeric phase gate."""
    if not isinstance(value, (int, float)):
        return None
    try:
        angle = float(value)
    except OverflowError:
        return None
    return angle if isfinite(angle) else None


def split_raw_phase(total: Fraction) -> tuple[float, ...]:
    """Represent an exact sum of binary64 angles without wrapping it."""
    terms = []
    while total:
        term = float(min(_MAX_FINITE, max(-_MAX_FINITE, total)))
        if not term:
            raise ValueError("numeric phase correction cannot be represented")
        terms.append(term)
        total -= Fraction(term)
    return tuple(terms)


def split_numeric_phase(total: Fraction) -> tuple[float, tuple[float, ...]]:
    """Split a sum of finite binary angles into a global phase and corrections."""
    wrapped = total % _TAU
    phase = float(wrapped)
    if phase == tau:
        # Qiskit wraps a full turn to zero. Take the correction against that
        # full turn so an angle just below it remains a tiny negative phase.
        wrapped -= _TAU
        phase = 0.0
    return phase, split_raw_phase(wrapped - Fraction(phase))
