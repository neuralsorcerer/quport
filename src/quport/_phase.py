# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exact arithmetic for numeric quantum phases."""

from fractions import Fraction
from math import isfinite, pi, prod, sqrt, tau, ulp
from sys import float_info
from typing import Literal, TypeAlias

from qiskit import QuantumCircuit
from qiskit.circuit import Gate, ParameterExpression
from qiskit.circuit.library import GlobalPhaseGate

_MAX_FINITE = Fraction(float_info.max)
_TAU = Fraction(tau)

_PhaseBinding: TypeAlias = Literal["header", "gate", "wrapped-gate", "deferred"]
_QASM_PHASE_BINDING_COMMENTS: dict[_PhaseBinding, str] = {
    "header": "// quport: phase binding header",
    "gate": "// quport: phase binding gate",
    "wrapped-gate": "// quport: phase binding wrapped gate",
    "deferred": "// quport: phase binding deferred",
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


def _principal_raw_phase(
    angle: Fraction, amplification: Fraction = Fraction(1)
) -> Fraction:
    if -pi <= angle <= pi:
        return angle

    from quport.pipeline import _decimal_full_turn, _principal_phase_precision

    size = max(Fraction(8), abs(angle)) * amplification
    turn = Fraction(_decimal_full_turn(_principal_phase_precision(size)))
    half = turn / 2
    return (angle + half) % turn - half


class _DeferredScalarPhaseGate(Gate):
    """Apply an exact integer scale after Qiskit binds a scalar angle."""

    def __init__(
        self,
        angle: float | ParameterExpression,
        factors: tuple[int, ...],
        *,
        sqrt_divisor: int | float | None = None,
    ) -> None:
        super().__init__("quport_deferred_scalar_phase", 0, [angle])
        self.factors = factors
        self.sqrt_divisor = sqrt_divisor
        self._scale = prod(factors)

    @property
    def scale(self) -> int:
        return self._scale

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _DeferredScalarPhaseGate)
            and self.factors == other.factors
            and self.sqrt_divisor == other.sqrt_divisor
            and super().__eq__(other)
        )

    def inverse(self, annotated: bool = False) -> "_DeferredScalarPhaseGate":
        return _DeferredScalarPhaseGate(
            self.params[0], (*self.factors, -1), sqrt_divisor=self.sqrt_divisor
        )

    def _define(self) -> None:
        if self.is_parameterized():
            return
        angle = finite_phase_angle(self.params[0])
        if angle is None:
            raise ValueError("a deferred scalar phase requires a finite angle")
        if self.sqrt_divisor is not None:
            # Round the division before taking the root. Legacy symbolic
            # simplification can instead distribute the root over a quotient.
            angle = sqrt(angle / self.sqrt_divisor)
        product = Fraction(angle) * self._scale
        if abs(product) > _TAU:
            # The compiler can turn the scalar gates in this definition into
            # a circuit phase. Reduce first so that SDK wrapping with its
            # binary64 full turn cannot corrupt a large angle.
            quantum = Fraction(ulp(0.0))
            product = round(_principal_raw_phase(product) / quantum) * quantum
        definition = QuantumCircuit()
        for term in split_raw_phase(product):
            definition.append(GlobalPhaseGate(term), [])
        self.definition = definition
