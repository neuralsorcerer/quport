# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exact arithmetic for numeric quantum phases."""

from fractions import Fraction
from math import tau

_TAU = Fraction(tau)


def split_numeric_phase(total: Fraction) -> tuple[float, tuple[float, ...]]:
    """Split a sum of finite binary angles into a global phase and corrections."""
    wrapped = total % _TAU
    phase = float(wrapped)
    if phase == tau:
        # Qiskit wraps a full turn to zero. Take the correction against that
        # full turn so an angle just below it remains a tiny negative phase.
        wrapped -= _TAU
        phase = 0.0
    missing = wrapped - Fraction(phase)
    corrections = []
    while missing:
        correction = float(missing)
        if not correction:
            raise ValueError("numeric phase correction cannot be represented")
        corrections.append(correction)
        missing -= Fraction(correction)
    return phase, tuple(corrections)
