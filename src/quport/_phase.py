# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exact arithmetic for numeric quantum phases."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import isfinite, pi, prod, tau, ulp
from sys import float_info
from typing import Literal, TypeAlias

from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter, ParameterExpression
from qiskit.circuit.library import GlobalPhaseGate

_MAX_FINITE = Fraction(float_info.max)
_TAU = Fraction(tau)

_PhaseBinding: TypeAlias = Literal[
    "header",
    "gate",
    "wrapped-gate",
    "deferred",
    "deferred-quotient",
    "deferred-product",
    "deferred-chain",
]
_QASM_PHASE_BINDING_COMMENTS: dict[_PhaseBinding, str] = {
    "header": "// quport: phase binding header",
    "gate": "// quport: phase binding gate",
    "wrapped-gate": "// quport: phase binding wrapped gate",
    "deferred": "// quport: phase binding deferred",
    "deferred-quotient": "// quport: phase binding deferred quotient",
    "deferred-product": "// quport: phase binding deferred product",
    "deferred-chain": "// quport: phase binding deferred chain",
}
_PHASE_FUNCTION_ALIASES = {
    "Abs": "abs",
    "acos": "arccos",
    "asin": "arcsin",
    "atan": "arctan",
    "conj": "conjugate",
}
_ORDERED_PHASE_FUNCTIONS: dict[str, Callable[[float], float]] = {
    "arccos": math.acos,
    "arcsin": math.asin,
    "arctan": math.atan,
    "cos": math.cos,
    "exp": math.exp,
    "log": math.log,
    "sin": math.sin,
    "sqrt": math.sqrt,
    "tan": math.tan,
}


@cache
def _symbolic_phase_scale_loses_small_inputs() -> bool:
    """Detect SDK binding that drops a scale applied to a tiny input."""
    angle = Parameter("quport_phase_probe")
    value = 2.0**-54
    return float((2 * angle).bind({angle: value})) != 2 * value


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


@dataclass(frozen=True)
class _DeferredPhaseDivision:
    divisor: int | float
    function: str | None = None


@dataclass(frozen=True)
class _DeferredPhaseProduct:
    multiplier: float


_DeferredPhaseOperation: TypeAlias = _DeferredPhaseDivision | _DeferredPhaseProduct


def _symbolic_binary_divisor(step: _DeferredPhaseOperation) -> int | None:
    """Recognize a signed power-of-two divisor accepted by Qiskit."""
    if isinstance(step, _DeferredPhaseDivision):
        if step.function is not None or (
            isinstance(step.divisor, float) and not isfinite(step.divisor)
        ):
            return None
        divisor = Fraction(step.divisor)
    elif step.multiplier and isfinite(step.multiplier):
        divisor = 1 / Fraction(step.multiplier)
    else:
        return None
    magnitude = abs(divisor.numerator)
    if (
        divisor.denominator != 1
        or not 0 < magnitude < 1 << 63
        or magnitude & (magnitude - 1)
    ):
        return None
    return divisor.numerator


class _DeferredPhaseGate(Gate):
    """Apply an exact integer scale after Qiskit binds an angle."""

    def __init__(
        self,
        name: str,
        width: int,
        angle: float | ParameterExpression,
        factors: tuple[int, ...],
        *,
        division: _DeferredPhaseDivision | None = None,
        multiplication: _DeferredPhaseProduct | None = None,
        operations: tuple[_DeferredPhaseOperation, ...] = (),
    ) -> None:
        single = tuple(step for step in (division, multiplication) if step is not None)
        if len(single) > 1 or (operations and single):
            raise ValueError("specify one form of deferred phase arithmetic")
        super().__init__(name, width, [angle])
        self.factors = factors
        self.operations = operations or single
        self._scale = prod(factors)

    @property
    def division(self) -> _DeferredPhaseDivision | None:
        if len(self.operations) == 1 and isinstance(
            step := self.operations[0], _DeferredPhaseDivision
        ):
            return step
        return None

    @property
    def multiplication(self) -> _DeferredPhaseProduct | None:
        if len(self.operations) == 1 and isinstance(
            step := self.operations[0], _DeferredPhaseProduct
        ):
            return step
        return None

    @property
    def scale(self) -> int:
        return self._scale

    @property
    def phase_binding(self) -> _PhaseBinding:
        if len(self.operations) > 1:
            return "deferred-chain"
        if self.multiplication is not None:
            return "deferred-product"
        if self.division is not None and self.division.function != "sqrt":
            return "deferred-quotient"
        return "deferred"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _DeferredPhaseGate)
            and self.factors == other.factors
            and self.operations == other.operations
            and super().__eq__(other)
        )

    def _symbolic_attenuation(self) -> tuple[ParameterExpression, int] | None:
        """Return an input and an SDK-safe binary denominator for synthesis."""
        angle = self.params[0]
        if (
            not isinstance(angle, Parameter)
            or abs(self.scale) != 1
            or len(self.operations) != 1
        ):
            return None
        divisor = _symbolic_binary_divisor(self.operations[0])
        if divisor is None:
            return None
        if self.scale * divisor < 0:
            angle = -angle
        return angle, abs(divisor)

    def _symbolic_doubled_attenuation(self) -> ParameterExpression | None:
        """Return the rounded first stage of a phase that applies it twice."""
        angle = self.params[0]
        if not isinstance(angle, Parameter):
            return None
        scale = self.scale
        if len(self.operations) == 2 and abs(scale) == 1:
            step = self.operations[1]
            if isinstance(step, _DeferredPhaseProduct) and abs(step.multiplier) == 2:
                scale *= 2 if step.multiplier > 0 else -2
            elif (
                isinstance(step, _DeferredPhaseDivision)
                and step.function is None
                and abs(step.divisor) == 0.5
            ):
                scale *= 2 if step.divisor > 0 else -2
            else:
                return None
        elif len(self.operations) != 1 or abs(scale) != 2:
            return None
        divisor = _symbolic_binary_divisor(self.operations[0])
        # Dividing by at least two guarantees that the later doubling is
        # finite and exact. Keep the rounding of the first division visible.
        if divisor is None or abs(divisor) < 2:
            return None
        if scale * divisor < 0:
            angle = -angle
        return angle / abs(divisor)

    def _symbolic_two_halvings(self) -> ParameterExpression | None:
        """Combine two signed halvings when binary64 rounding permits it."""
        angle = self.params[0]
        if (
            not isinstance(angle, Parameter)
            or len(self.operations) != 2
            or abs(self.scale) != 1
        ):
            return None
        first, second = map(_symbolic_binary_divisor, self.operations)
        if first is None or second is None or abs(first) != 2 or abs(second) != 2:
            return None
        # An inexact first halving rounds a subnormal midpoint to an even
        # quantum. The second halving then lands exactly on a quantum, at
        # most one quarter quantum from the exact quotient of the input.
        signed: ParameterExpression = (
            -angle if self.scale * first * second < 0 else angle
        )
        return signed / 4

    def _phase_terms(self) -> tuple[float, ...]:
        angle = finite_phase_angle(self.params[0])
        if angle is None:
            raise ValueError("a deferred phase requires a finite angle")
        for step in self.operations:
            # Round each authored operation before applying integer powers.
            if isinstance(step, _DeferredPhaseDivision):
                angle /= step.divisor
                if step.function is not None:
                    angle = _ORDERED_PHASE_FUNCTIONS[step.function](angle)
            else:
                angle *= step.multiplier
            if not isfinite(angle):
                raise ValueError("the evaluated deferred phase angle must be finite")
        product = Fraction(angle) * self._scale
        if abs(product) > _TAU:
            # The compiler can turn the scalar gates in this definition into
            # a circuit phase. Reduce first so that SDK wrapping with its
            # binary64 full turn cannot corrupt a large angle.
            quantum = Fraction(ulp(0.0))
            product = round(_principal_raw_phase(product) / quantum) * quantum
        return split_raw_phase(product)


class _DeferredScalarPhaseGate(_DeferredPhaseGate):
    """Apply a deferred angle as a zero-wire phase."""

    def __init__(
        self,
        angle: float | ParameterExpression,
        factors: tuple[int, ...],
        *,
        division: _DeferredPhaseDivision | None = None,
        multiplication: _DeferredPhaseProduct | None = None,
        operations: tuple[_DeferredPhaseOperation, ...] = (),
    ) -> None:
        super().__init__(
            "quport_deferred_scalar_phase",
            0,
            angle,
            factors,
            division=division,
            multiplication=multiplication,
            operations=operations,
        )

    def inverse(self, annotated: bool = False) -> "_DeferredScalarPhaseGate":
        return _DeferredScalarPhaseGate(
            self.params[0],
            (*self.factors, -1),
            operations=self.operations,
        )

    def _define(self) -> None:
        if self.is_parameterized():
            return
        definition = QuantumCircuit()
        for term in self._phase_terms():
            definition.append(GlobalPhaseGate(term), [])
        self.definition = definition


def _flip_with_borrowed_bit(
    body: QuantumCircuit, controls: list[int], target: int, borrowed: int
) -> None:
    """Use reversible permutations to flip a target and restore a borrowed bit."""
    if len(controls) == 1:
        body.cx(controls[0], target)
    elif len(controls) == 2:
        body.ccx(*controls, target)
    else:
        middle = (len(controls) + 1) // 2
        first, second = controls[:middle], controls[middle:]
        # Two passes cancel the borrowed bit's initial value at the target.
        for _ in range(2):
            _flip_with_borrowed_bit(body, first, borrowed, second[0])
            _flip_with_borrowed_bit(body, [*second, borrowed], target, first[0])


def _small_controlled_phase(
    body: QuantumCircuit, wires: list[int], angle: float
) -> None:
    """Condition a small angle without introducing unrelated phases."""
    while len(wires) > 2:
        control, *others, target = wires
        # The two conditional phases contribute the difference of the target
        # bit before and after toggling it. The smaller phase on the remaining
        # controls cancels that difference when the target was zero.
        angle /= 2
        body.cp(angle, control, target)
        _flip_with_borrowed_bit(body, others, target, control)
        body.cp(-angle, control, target)
        _flip_with_borrowed_bit(body, others, target, control)
        wires = wires[:-1]
    body.cp(angle, *wires)


def _supports_small_controlled_phase(width: int, angle: float) -> bool:
    """Check whether all of the small-angle decomposition is representable."""
    if width < 3 or not 0 < abs(angle) < 8 * ulp(1.0):
        return False
    halvings = width - 2
    return math.ldexp(math.ldexp(angle, -halvings), halvings) == angle


class _DeferredControlledPhaseGate(_DeferredPhaseGate):
    """Apply a deferred angle to one computational basis state."""

    def __init__(
        self,
        angle: float | ParameterExpression,
        factors: tuple[int, ...],
        controls: int,
        ctrl_state: int,
        *,
        division: _DeferredPhaseDivision | None = None,
        multiplication: _DeferredPhaseProduct | None = None,
        operations: tuple[_DeferredPhaseOperation, ...] = (),
    ) -> None:
        super().__init__(
            "quport_deferred_controlled_phase",
            controls,
            angle,
            factors,
            division=division,
            multiplication=multiplication,
            operations=operations,
        )
        self.ctrl_state = ctrl_state

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _DeferredControlledPhaseGate)
            and self.ctrl_state == other.ctrl_state
            and super().__eq__(other)
        )

    def inverse(self, annotated: bool = False) -> "_DeferredControlledPhaseGate":
        return _DeferredControlledPhaseGate(
            self.params[0],
            (*self.factors, -1),
            self.num_qubits,
            self.ctrl_state,
            operations=self.operations,
        )

    def _define(self) -> None:
        if self.is_parameterized():
            return
        terms = self._phase_terms()
        if self.num_qubits > 2 and len(terms) > 1:
            # Synthesize the wide controlled phase once. Repeating its
            # decomposition for sub-ULP corrections adds numerical error.
            terms = (math.fsum(terms),)
        self.definition = self._control_definition(terms)

    def _symbolic_repetition_definition(self) -> QuantumCircuit | None:
        """Lower a bare input as one or two separate phase rotations."""
        angle = self.params[0]
        repetitions = abs(self.scale)
        if (
            repetitions not in (1, 2)
            or self.operations
            or not isinstance(angle, Parameter)
        ):
            return None
        if self.scale < 0:
            angle = -angle
        width = self.num_qubits
        if not 3 <= width <= 6:
            return self._control_definition((angle,) * repetitions)
        return self._parity_definition((angle,) * repetitions)

    def _parity_definition(
        self,
        terms: tuple[float | ParameterExpression, ...],
        *,
        use_rz: bool = False,
    ) -> QuantumCircuit:
        """Synthesize a state phase as diagonal parity rotations."""
        width = self.num_qubits
        definition = QuantumCircuit(width)
        rotation = definition.rz if use_rz else definition.p
        for angle in terms:
            phase = angle / (1 << (width - 1))
            if use_rz:
                definition.append(GlobalPhaseGate(angle / (1 << width)), [])
            elif not self.ctrl_state:
                definition.append(GlobalPhaseGate(angle), [])
            for mask in range(1, 1 << width):
                *controls, target = [
                    wire for wire in range(width) if mask & (1 << wire)
                ]
                for control in controls:
                    definition.cx(control, target)
                odd = (mask & self.ctrl_state).bit_count() % 2
                rotation(phase if odd else -phase, target)
                for control in reversed(controls):
                    definition.cx(control, target)
        return definition

    def _control_definition(
        self, terms: tuple[float | ParameterExpression, ...]
    ) -> QuantumCircuit:
        definition = QuantumCircuit(self.num_qubits)
        if self.num_qubits == 1 and self.ctrl_state == 0:
            for term in terms:
                definition.append(GlobalPhaseGate(term), [])
                definition.p(-term, 0)
        elif terms:
            wires = list(range(self.num_qubits))
            open_controls = [
                wire for wire in wires if not self.ctrl_state & (1 << wire)
            ]
            if open_controls:
                definition.x(open_controls)
            for term in terms:
                if self.num_qubits == 1:
                    definition.p(term, 0)
                elif self.num_qubits == 2:
                    definition.cp(term, 0, 1)
                elif isinstance(term, float) and _supports_small_controlled_phase(
                    self.num_qubits, term
                ):
                    # The SDK's general synthesis can lose part of a small
                    # phase when decomposing a multi-controlled gate.
                    _small_controlled_phase(definition, wires, term)
                else:
                    definition.mcp(term, wires[:-1], wires[-1])
            if open_controls:
                definition.x(open_controls)
        return definition
