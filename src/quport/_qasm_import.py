# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility for the optional OpenQASM importer."""

from __future__ import annotations

import ast as python_ast
import cmath
import math
import operator
import re
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from functools import cache, partial
from itertools import accumulate, pairwise
from math import isfinite, pi, remainder, tau, ulp
from sys import float_info
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

import openqasm3
from openqasm3 import ast
from openqasm3.parser import QASM3ParsingError
from openqasm3.visitor import QASMVisitor
from qiskit import QuantumCircuit
from qiskit.circuit import (
    CircuitError,
    CircuitInstruction,
    ClassicalRegister,
    Clbit,
    ControlFlowOp,
    Duration,
    ForLoopOp,
    Gate,
    Parameter,
    ParameterExpression,
    QuantumRegister,
    Qubit,
)
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import GlobalPhaseGate, MCPhaseGate, PhaseGate
from qiskit.qasm3.exceptions import QASM3ImporterError
from qiskit_qasm3_import import ConversionError
from qiskit_qasm3_import import types as import_types
from qiskit_qasm3_import.converter import ConvertVisitor, GateBuilder
from qiskit_qasm3_import.data import Scope, Symbol
from qiskit_qasm3_import.exceptions import raise_from_node
from qiskit_qasm3_import.expression import ValueResolver
from qiskit_qasm3_import.state import LocalScope, State

from quport._classical import (
    _WORD_BITS,
    _constant_index_value,
    _shifted_index_value,
    _UnusedUintDeclaration,
)
from quport._phase import (
    _ORDERED_PHASE_FUNCTIONS,
    _PHASE_FUNCTION_ALIASES,
    _QASM_PHASE_BINDING_COMMENTS,
    _DeferredControlledPhaseGate,
    _DeferredPhaseDivision,
    _DeferredPhaseOperation,
    _DeferredPhaseProduct,
    _DeferredScalarPhaseGate,
    _PhaseBinding,
    _principal_raw_phase,
    _supports_small_controlled_phase,
    _symbolic_phase_scale_loses_small_inputs,
    finite_phase_angle,
    split_numeric_phase,
    split_raw_phase,
)
from quport._qiskit_compat import (
    _assign_parameters_copy,
    _is_wide_si_integer,
    _legacy_mcx_synthesis,
    _restore_imported_unused_uint_declarations,
    _wide_si_duration,
)
from quport.distributed import (
    _QASM_CLASSICAL_BACKING_COMMENT,
    _QASM_GATE_MATH_COMMENT,
    _remember_qasm_gate_template,
    _repair_qasm_duration_divisors,
)

if TYPE_CHECKING:
    from quport.distributed import _QasmPhaseDivisorSource

_COMPARISONS = {
    "==": expr.equal,
    "!=": expr.not_equal,
    "<": expr.less,
    "<=": expr.less_equal,
    ">": expr.greater,
    ">=": expr.greater_equal,
}
_LOGICAL_BINARIES = {"&&": expr.logic_and, "||": expr.logic_or}
_BITWISE_BINARIES = {
    "&": expr.bit_and,
    "|": expr.bit_or,
    "^": expr.bit_xor,
}
_VALUE_BINARIES = _BITWISE_BINARIES | {
    "<<": expr.shift_left,
    ">>": expr.shift_right,
    "+": expr.add,
    "-": expr.sub,
    "*": expr.mul,
    "/": expr.div,
}
_UNSIGNED_ARITHMETIC = ("+", "-", "*", "/")
_SIGNED_CONSTANT_ARITHMETIC: dict[str, Callable[[int, int], int]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
}
# Wire selectors can use wider temporary integers than Qiskit stores in one
# literal. Bound the import proof independently of the authored type width.
_WIRE_INDEX_PROOF_BITS = 1024
_COMPOUND_ASSIGNMENTS = {
    ast.AssignmentOperator[operator + "="]: operator
    for operator in (*_BITWISE_BINARIES, "<<", ">>", *_UNSIGNED_ARITHMETIC)
}
_DURATION_BINARIES = _VALUE_BINARIES | _COMPARISONS | _LOGICAL_BINARIES
_DURATION_INTEGER_BINARIES: dict[str, Callable[[int, int], int]] = (
    _SIGNED_CONSTANT_ARITHMETIC
    | {
        "&": operator.and_,
        "|": operator.or_,
        "^": operator.xor,
        "<<": operator.lshift,
        ">>": operator.rshift,
    }
)
_DURATION_UNITS = {
    "dt": Duration.dt,
    "ns": Duration.ns,
    "us": Duration.us,
    "ms": Duration.ms,
    "s": Duration.s,
}
_TIMING_LITERAL = re.compile(
    r"((?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9][0-9_]*)"
    r"(?:[Ee][+-]?[0-9][0-9_]*)?)[ \t]*(dt|ns|us|µs|ms|s)\b"
)
_LOCAL_BINDING_PREFIX = "quport_local"
_PREDICATE_BINARY_OPERATORS = (
    _COMPARISONS.keys() | _LOGICAL_BINARIES.keys() | _VALUE_BINARIES.keys()
)
_PHASE_VALUE_TYPES = (
    import_types.Int,
    import_types.Uint,
    import_types.Float,
    import_types.Angle,
)
_TURN_CONSTANT_NAMES = {"pi", "π", "tau", "τ"}
_PHASE_FUNCTIONS: dict[str, Callable[[float], float]] = {
    **_ORDERED_PHASE_FUNCTIONS,
    "abs": abs,
    "conjugate": float,
    "sign": lambda value: math.copysign(1.0, value) if value else 0.0,
}
_ODD_DEFERRED_PHASE_FUNCTIONS = {"arcsin", "arctan", "sin", "tan"}
_DEFERRED_PHASE_BINDINGS = {
    "deferred",
    "deferred-quotient",
    "deferred-product",
    "deferred-chain",
}


@dataclass(frozen=True)
class _PhaseMarker:
    binding: _PhaseBinding
    operation_count: int = 0


def _signed_phase_literal(expression: ast.Expression) -> int | float | None:
    sign = 1
    if isinstance(expression, ast.UnaryExpression) and expression.op.name == "-":
        sign = -1
        expression = expression.expression
    if isinstance(expression, (ast.IntegerLiteral, ast.FloatLiteral)):
        value: int | float = expression.value
        return sign * value
    return None


def _is_literal_phase_arithmetic(expression: ast.Expression) -> bool:
    if _signed_phase_literal(expression) is not None:
        return True
    if isinstance(expression, ast.UnaryExpression) and expression.op.name == "-":
        return _is_literal_phase_arithmetic(expression.expression)
    return (
        isinstance(expression, ast.BinaryExpression)
        and expression.op.name in {"+", "-", "*", "/"}
        and _is_literal_phase_arithmetic(expression.lhs)
        and _is_literal_phase_arithmetic(expression.rhs)
    )


def _phase_binary_divisor(node: ast.Expression) -> tuple[ast.Expression, int] | None:
    """Recognize exact attenuation by a signed literal power of two."""
    if not isinstance(node, ast.BinaryExpression) or node.op.name not in {"/", "*"}:
        return None

    operand = node.lhs
    factor = _signed_phase_literal(node.rhs)
    if factor is None and node.op.name == "*":
        operand, factor = node.rhs, _signed_phase_literal(node.lhs)
    if not factor or (isinstance(factor, float) and not isfinite(factor)):
        return None
    denominator = Fraction(factor)
    if node.op.name == "*":
        denominator = 1 / denominator
    divisor = denominator.numerator
    magnitude = abs(divisor)
    if (
        denominator.denominator != 1
        or magnitude >= 1 << 63
        or magnitude & (magnitude - 1)
    ):
        return None
    return operand, divisor


def _literal_phase_quotient(
    node: ast.Expression,
) -> tuple[ast.Expression, int | float] | None:
    """Read a literal divisor evaluated as binary64 after binding."""
    if not isinstance(node, ast.BinaryExpression) or node.op.name != "/":
        return None
    literal = _signed_phase_literal(node.rhs)
    value = finite_phase_angle(literal)
    if value is None or not value or value != literal:
        return None
    divisor = int(value) if abs(value) < 1 << 63 and value.is_integer() else value
    return node.lhs, divisor


def _literal_phase_product(
    node: ast.Expression,
) -> tuple[ast.Expression, float] | None:
    if not isinstance(node, ast.BinaryExpression) or node.op.name != "*":
        return None
    for operand, factor in ((node.lhs, node.rhs), (node.rhs, node.lhs)):
        literal = _signed_phase_literal(factor)
        multiplier = finite_phase_angle(literal)
        if multiplier is not None and multiplier == literal:
            return operand, multiplier
    return None


def _literal_phase_operation(
    node: ast.Expression,
) -> tuple[ast.Expression, _DeferredPhaseOperation] | None:
    if (quotient := _literal_phase_quotient(node)) is not None:
        operand, divisor = quotient
        return operand, _DeferredPhaseDivision(divisor)
    if (product := _literal_phase_product(node)) is not None:
        operand, multiplier = product
        return operand, _DeferredPhaseProduct(multiplier)
    return None


def _deferred_phase_quotient(
    node: ast.Expression, *, allow_sqrt: bool = False
) -> tuple[ast.Expression, _DeferredPhaseDivision] | None:
    function = None
    if isinstance(node, ast.FunctionCall):
        function = _PHASE_FUNCTION_ALIASES.get(node.name.name, node.name.name)
        if (
            (function == "sqrt" and not allow_sqrt)
            or function not in _ORDERED_PHASE_FUNCTIONS
            or len(node.arguments) != 1
        ):
            return None
        node = node.arguments[0]
    quotient = _literal_phase_quotient(node)
    if quotient is None:
        return None
    operand, divisor = quotient
    return operand, _DeferredPhaseDivision(divisor, function)


def _deferred_binding_input(
    argument: ast.Expression, marker: _PhaseMarker | None
) -> tuple[ast.Expression, tuple[_DeferredPhaseOperation, ...]]:
    binding = marker.binding if marker is not None else None
    if (
        binding == "deferred"
        and isinstance(argument, ast.FunctionCall)
        and argument.name.name == "sqrt"
        and (root := _deferred_phase_quotient(argument, allow_sqrt=True)) is not None
    ):
        operand, division = root
        return operand, (division,)
    if binding == "deferred-quotient":
        quotient = _deferred_phase_quotient(argument)
        if quotient is None:
            raise QASM3ImporterError(
                "a deferred quotient requires a supported expression "
                "with a finite nonzero literal divisor"
            )
        operand, division = quotient
        return operand, (division,)
    if binding == "deferred-product":
        product = _literal_phase_product(argument)
        if product is None:
            raise QASM3ImporterError(
                "a deferred product requires a finite literal multiplier"
            )
        operand, multiplier = product
        return operand, (_DeferredPhaseProduct(multiplier),)
    if marker is not None and marker.binding == "deferred-chain":
        if marker.operation_count < 2:
            raise QASM3ImporterError(
                "a deferred chain requires at least two operations"
            )
        operations: list[_DeferredPhaseOperation] = []
        for _ in range(marker.operation_count):
            link = (
                _deferred_phase_quotient(argument, allow_sqrt=True)
                if isinstance(argument, ast.FunctionCall)
                else _literal_phase_operation(argument)
            )
            if link is None:
                raise QASM3ImporterError(
                    "a deferred phase chain link requires a finite literal operand"
                )
            argument, operation = link
            operations.append(operation)
        return argument, tuple(reversed(operations))
    return argument, ()


class _ScalarAngleResolver(ValueResolver):
    """Identify subexpressions that contribute no named turn."""

    def __init__(
        self,
        context: State,
        ignored_turn_nodes: set[int] | None,
        loop_angle: Callable[[expr.Var], expr.Var | Parameter] | None = None,
    ):
        super().__init__(context, strict=False)
        self._ignored_turn_nodes = ignored_turn_nodes
        self._loop_angle = loop_angle

    def visit(
        self, node: ast.QASMNode, context: None = None
    ) -> tuple[Any, import_types.Type]:
        value, value_type = super().visit(node, context)
        if (
            self._ignored_turn_nodes is not None
            and isinstance(value, (int, float))
            and value == 0
        ):
            # A canceled term such as tau - 2*pi contributes no named turn.
            self._ignored_turn_nodes.add(id(node))
        return value, value_type

    def visit_Identifier(self, node: ast.Identifier) -> tuple[Any, import_types.Type]:
        value, value_type = super().visit_Identifier(node)
        if self._loop_angle is not None and isinstance(value, expr.Var):
            value = self._loop_angle(value)
        if self._ignored_turn_nodes is not None and node.name in _TURN_CONSTANT_NAMES:
            symbol = self._context.symbol_table.get(node.name, node)
            if symbol is not None and symbol.scope is not Scope.BUILTIN:
                self._ignored_turn_nodes.add(id(node))
        return value, value_type

    def angle(self, node: ast.Expression) -> float | ParameterExpression:
        value, value_type = self.resolve(node)
        if not isinstance(value_type, _PHASE_VALUE_TYPES):
            raise_from_node(node, "required an angle-like value")
        if isinstance(value, float) and not isfinite(value):
            raise QASM3ImporterError("an OpenQASM angle must be finite")
        angle: float | ParameterExpression = value
        return angle


class _MaterializeTypedLoop(Exception):
    """Request a second conversion with one incompatible SDK input lowered."""

    def __init__(self, loop_id: int):
        super().__init__(loop_id)
        self.loop_id = loop_id


class _ScalarPhaseResolver(_ScalarAngleResolver):
    """Resolve symbolic phase arithmetic written by the circuit exporter."""

    def visit_Identifier(
        self, node: ast.Identifier
    ) -> tuple[object, import_types.Type]:
        value, value_type = super().visit_Identifier(node)
        if (
            self._context.scope is Scope.GATE
            and isinstance(value, ParameterExpression)
            and isinstance(value_type, import_types.Angle)
        ):
            # Qiskit exports ordinary real parameter expressions using gate
            # formals, whose OpenQASM Angle type limits arithmetic.
            value_type = import_types.Float(
                const=value_type.const, size=value_type.size
            )
        return value, value_type

    def visit_FunctionCall(
        self, node: ast.FunctionCall
    ) -> tuple[float | ParameterExpression, import_types.Type]:
        name = _PHASE_FUNCTION_ALIASES.get(node.name.name, node.name.name)
        function = _PHASE_FUNCTIONS.get(name)
        if function is None or len(node.arguments) != 1:
            raise ConversionError(
                "a supported scalar phase function takes one argument", node
            )
        argument, argument_type = self.visit(node.arguments[0])
        if not isinstance(argument_type, _PHASE_VALUE_TYPES):
            raise_from_node(
                node, "a scalar phase function requires a real numeric operand"
            )
        try:
            if isinstance(argument, ParameterExpression):
                value = argument**0.5 if name == "sqrt" else getattr(argument, name)()
            else:
                value = function(argument)
        except (ArithmeticError, CircuitError, TypeError, ValueError) as exc:
            raise_from_node(node, f"invalid scalar phase function: {exc}")
        return value, import_types.Float(const=argument_type.const)

    def visit_BinaryExpression(
        self, node: ast.BinaryExpression
    ) -> tuple[float | int | ParameterExpression, import_types.Type]:
        if node.op.name != "**":
            value, value_type = super().visit_BinaryExpression(node)
            return value, value_type
        base, base_type = self.visit(node.lhs)
        exponent, exponent_type = self.visit(node.rhs)
        if not isinstance(base_type, _PHASE_VALUE_TYPES) or not isinstance(
            exponent_type, _PHASE_VALUE_TYPES
        ):
            raise_from_node(node, "a scalar phase power requires real numeric operands")
        if (
            isinstance(base, int)
            and isinstance(exponent, int)
            and exponent > 0
            and (base.bit_length() - 1) * exponent >= float_info.max_exp
        ):
            raise_from_node(node, "a scalar phase power exceeds the supported range")
        try:
            value = base**exponent
        except (OverflowError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise_from_node(node, f"invalid scalar phase power: {exc}")
        if not isinstance(value, (int, float, ParameterExpression)):
            raise_from_node(node, "a scalar phase power must have a real result")
        const = base_type.const and exponent_type.const
        return value, (
            import_types.Int(const=const)
            if isinstance(value, int)
            else import_types.Float(const=const)
        )


def _is_scalar_phase(node: ast.QuantumPhase) -> bool:
    return not node.qubits


class _PhaseQuotientUsage(QASMVisitor):
    def __init__(self) -> None:
        self.possible_quotient = False

    def visit_BinaryExpression(self, node: ast.BinaryExpression) -> None:
        if node.op.name == "/" or (
            node.op.name == "**" and not isinstance(node.rhs, ast.IntegerLiteral)
        ):
            self.possible_quotient = True
        else:
            self.generic_visit(node)


_PHASE_SOURCE_OPERATORS = {
    "+": python_ast.Add,
    "-": python_ast.Sub,
    "*": python_ast.Mult,
    "/": python_ast.Div,
    "**": python_ast.Pow,
}


def _has_turn_constant(
    node: ast.Expression, ignored_turn_nodes: set[int] | None = None
) -> bool:
    if ignored_turn_nodes is not None and id(node) in ignored_turn_nodes:
        return False
    if isinstance(node, ast.Identifier):
        return node.name in _TURN_CONSTANT_NAMES
    if isinstance(node, ast.UnaryExpression):
        return _has_turn_constant(node.expression, ignored_turn_nodes)
    if isinstance(node, ast.BinaryExpression):
        return _has_turn_constant(node.lhs, ignored_turn_nodes) or _has_turn_constant(
            node.rhs, ignored_turn_nodes
        )
    if isinstance(node, ast.FunctionCall) and len(node.arguments) == 1:
        name = _PHASE_FUNCTION_ALIASES.get(node.name.name, node.name.name)
        if name in {"abs", "conjugate"}:
            # For real angles these preserve the magnitude without rounding.
            return _has_turn_constant(node.arguments[0], ignored_turn_nodes)
    return False


def _phase_turn_fraction(
    node: ast.Expression,
    ignored_turn_nodes: set[int] | None,
    resolve_angle: Callable[[ast.Expression], float | ParameterExpression],
) -> tuple[Fraction, bool] | None:
    """Recover exact named turns while preserving numeric coefficient arithmetic."""
    if not _has_turn_constant(node, ignored_turn_nodes):
        value = resolve_angle(node)
        if isinstance(value, int) or (isinstance(value, float) and isfinite(value)):
            return Fraction(value), False
        return None
    if isinstance(node, ast.Identifier):
        return Fraction(1 if node.name in {"pi", "π"} else 2), True
    if isinstance(node, ast.UnaryExpression) and node.op.name == "-":
        term = _phase_turn_fraction(node.expression, ignored_turn_nodes, resolve_angle)
        return (-term[0], term[1]) if term is not None else None
    if isinstance(node, ast.FunctionCall) and len(node.arguments) == 1:
        name = _PHASE_FUNCTION_ALIASES.get(node.name.name, node.name.name)
        if name in {"abs", "conjugate"}:
            term = _phase_turn_fraction(
                node.arguments[0], ignored_turn_nodes, resolve_angle
            )
            if term is not None and term[1]:
                return (abs(term[0]), True) if name == "abs" else term
    if isinstance(node, ast.BinaryExpression):
        left = _phase_turn_fraction(node.lhs, ignored_turn_nodes, resolve_angle)
        right = _phase_turn_fraction(node.rhs, ignored_turn_nodes, resolve_angle)
        if left is None or right is None:
            return None
        lhs, lhs_turn = left
        rhs, rhs_turn = right
        if lhs_turn == rhs_turn or not lhs or not rhs:
            if node.op.name == "+":
                return lhs + rhs, lhs_turn or rhs_turn
            if node.op.name == "-":
                return lhs - rhs, lhs_turn or rhs_turn
        if node.op.name == "*" and not (lhs_turn and rhs_turn):
            return lhs * rhs, lhs_turn or rhs_turn
        if node.op.name == "/" and lhs_turn and not rhs_turn and rhs:
            return lhs / rhs, True
    return None


def _reduce_named_turn(multiple: Fraction) -> float:
    """Remove exact turns before rounding a rational multiple of pi."""
    multiple %= 2
    if multiple > 1:
        multiple -= 2
    return float(multiple * Fraction(pi))


def _without_additive_full_turns(
    node: ast.Expression,
    ignored_turn_nodes: set[int] | None,
    resolve_angle: Callable[[ast.Expression], float | ParameterExpression],
) -> ast.Expression:
    """Drop exact full turns only where they are added to a scalar angle."""
    if not isinstance(node, ast.BinaryExpression) or node.op.name not in {"+", "-"}:
        return node

    def without_turn(term: ast.Expression) -> ast.Expression | None:
        if not _has_turn_constant(term, ignored_turn_nodes):
            return term
        multiple = _phase_turn_fraction(term, ignored_turn_nodes, resolve_angle)
        if multiple is not None and multiple[1] and multiple[0] % 2 == 0:
            return None
        return _without_additive_full_turns(term, ignored_turn_nodes, resolve_angle)

    left = without_turn(node.lhs)
    right = without_turn(node.rhs)
    if left is node.lhs and right is node.rhs:
        return node
    rounded = resolve_angle(node)
    if isinstance(rounded, (int, float)) and rounded % tau != 0:
        # Keep the existing binary64 result if it already contains a phase
        # after wrapping the named turn.
        return node
    if left is None:
        if right is None:
            return ast.FloatLiteral(0.0)
        return (
            right
            if node.op.name == "+"
            else ast.UnaryExpression(ast.UnaryOperator["-"], right)
        )
    if right is None:
        return left
    return replace(node, lhs=left, rhs=right)


def _has_raw_phase(
    node: ast.QuantumPhase,
    addends: Iterable[float | ParameterExpression],
    *,
    has_turn: bool,
) -> bool:
    # An authored expression such as 2*pi + eps means a full turn plus eps.
    # A large decimal literal can instead represent a raw phase gate angle.
    if has_turn:
        return False
    argument = node.argument
    signed_literal = (
        not node.modifiers
        and isinstance(argument, ast.UnaryExpression)
        and isinstance(argument.expression, (ast.IntegerLiteral, ast.FloatLiteral))
    )
    return any(
        isinstance(term, (int, float))
        and (abs(term) >= tau or (term < 0 and signed_literal))
        for term in addends
    )


def _principal_scalar_phase(
    angle: Fraction, *, has_turn: bool, amplification: Fraction = Fraction(1)
) -> Fraction:
    """Reduce an angle with enough precision for later numeric powers."""
    if has_turn:
        wrapped = angle % Fraction(tau)
        return wrapped - Fraction(tau) if wrapped > pi else wrapped
    return _principal_raw_phase(angle, amplification)


def _represent_exact_phase(angle: Fraction, *, has_turn: bool) -> tuple[float, ...]:
    try:
        float(angle)
    except OverflowError:
        # Larger products still define a scalar unitary. Reduce before
        # rounding, since an authored angle need not use a named turn.
        angle = _principal_scalar_phase(angle, has_turn=has_turn)
    # A high-precision principal angle can be nondyadic. Round only amounts
    # below the smallest representable binary64 correction.
    quantum = Fraction(ulp(0.0))
    representable = round(angle / quantum) * quantum
    return split_raw_phase(representable) or (0.0,)


def _phase_positions(
    program: ast.Program, source: str
) -> tuple[set[int], dict[int, int], dict[int, _PhaseMarker]]:
    """Identify ordered phases and group entry phases in each lexical scope."""
    ordered: set[int] = set()
    groups: dict[int, int] = {}
    bindings: dict[int, _PhaseMarker] = {}
    comments = {
        comment: _PhaseMarker(binding)
        for binding, comment in _QASM_PHASE_BINDING_COMMENTS.items()
    }
    chain_comment = _QASM_PHASE_BINDING_COMMENTS["deferred-chain"] + " "
    lines = source.split("\n")
    switch_type = getattr(ast, "SwitchStatement", ())
    compound_type = getattr(ast, "CompoundStatement", ())

    def scan(statements: list[ast.Statement]) -> bool:
        may_exit = False
        entry = []
        for statement in statements:
            if isinstance(statement, (ast.BreakStatement, ast.ContinueStatement)):
                may_exit = True
            elif isinstance(statement, ast.QuantumPhase):
                span = statement.span
                comment = (
                    lines[span.start_line - 2].strip()
                    if (
                        span is not None
                        and span.start_line >= 2
                        and not lines[span.start_line - 1][: span.start_column].strip()
                    )
                    else ""
                )
                binding = comments.get(comment)
                if comment.startswith(chain_comment):
                    try:
                        operation_count = int(comment[len(chain_comment) :])
                    except ValueError:
                        operation_count = 0
                    binding = _PhaseMarker("deferred-chain", operation_count)
                if binding is not None:
                    bindings[id(statement)] = binding
                if _is_scalar_phase(statement):
                    if may_exit:
                        ordered.add(id(statement))
                    elif binding is None:
                        entry.append(id(statement))
            elif isinstance(statement, ast.QuantumGateDefinition):
                scan(statement.body)
            elif isinstance(statement, (ast.ForInLoop, ast.WhileLoop)):
                # Break and continue stop at their own loop. Its body still
                # needs a separate scan for phases in that loop's scope.
                scan(statement.block)
            elif isinstance(statement, ast.BranchingStatement):
                exits_if = scan(statement.if_block)
                exits_else = scan(statement.else_block)
                may_exit = may_exit or exits_if or exits_else
            elif isinstance(statement, ast.Box):
                may_exit = scan(statement.body) or may_exit
            elif isinstance(statement, switch_type):
                for _, branch in statement.cases:
                    may_exit = scan(branch.statements) or may_exit
                if statement.default is not None:
                    may_exit = scan(statement.default.statements) or may_exit
            elif isinstance(statement, compound_type):
                may_exit = scan(statement.statements) or may_exit
        if len(entry) > 1:
            groups.update(dict.fromkeys(entry, entry[-1]))
        return may_exit

    scan(program.statements)
    return ordered, groups, bindings


def _single_index_operand(node: ast.IndexExpression) -> ast.Expression | None:
    if isinstance(node.index, list) and len(node.index) == 1:
        (index,) = node.index
        if isinstance(index, ast.Expression):
            return index
    return None


def _assignment_index_target(node: ast.IndexedIdentifier) -> ast.IndexExpression | None:
    target: ast.Expression = node.name
    for index in node.indices:
        target = ast.IndexExpression(target, index)
    if isinstance(target, ast.IndexExpression) and (
        _single_index_operand(target) is not None
        or len(node.indices) == 1
        and _is_bit_view(target)
    ):
        return target
    return None


def _is_range_index(index: ast.IndexElement) -> bool:
    return (
        isinstance(index, list)
        and len(index) == 1
        and isinstance(index[0], ast.RangeDefinition)
    )


def _has_explicit_cast(node: ast.Expression | ast.RangeDefinition | None) -> bool:
    if isinstance(node, ast.Cast):
        return True
    if isinstance(node, ast.UnaryExpression):
        return _has_explicit_cast(node.expression)
    if isinstance(node, ast.BinaryExpression):
        return _has_explicit_cast(node.lhs) or _has_explicit_cast(node.rhs)
    return False


def _needs_integer_proof(node: ast.Expression | ast.RangeDefinition | None) -> bool:
    if isinstance(node, ast.Cast):
        return True
    if isinstance(node, ast.UnaryExpression):
        return _needs_integer_proof(node.expression)
    if isinstance(node, ast.BinaryExpression):
        return (
            node.op.name in ("/", "%", "**")
            or _needs_integer_proof(node.lhs)
            or _needs_integer_proof(node.rhs)
        )
    return False


def _integer_collection_operands_to_prove(
    node: ast.RangeDefinition | ast.DiscreteSet,
) -> Iterable[ast.Expression]:
    operands: Iterable[ast.Expression | None] = (
        node.values
        if isinstance(node, ast.DiscreteSet)
        else (node.start, node.step, node.end)
    )
    return (
        operand
        for operand in operands
        if operand is not None and _needs_integer_proof(operand)
    )


def _modifier_needs_proof(modifier: ast.QuantumGateModifier) -> bool:
    if modifier.modifier in (ast.GateModifierName.ctrl, ast.GateModifierName.negctrl):
        return _needs_integer_proof(modifier.argument)
    return _has_explicit_cast(modifier.argument)


def _unsigned_binary_result_fits(value: expr.Expr, width: int) -> bool:
    if not isinstance(value, expr.Binary) or value.op not in (
        expr.Binary.Op.DIV,
        expr.Binary.Op.SHIFT_RIGHT,
    ):
        return False
    source = value.left
    # Neither operation can increase the unsigned left operand. Follow only
    # width-preserving casts so the operation still uses its authored width.
    while (
        isinstance(source, expr.Cast)
        and isinstance(source.type, types.Uint)
        and isinstance(source.operand.type, types.Uint)
        and source.operand.type.width <= source.type.width
    ):
        source = source.operand
    if not isinstance(source.type, types.Uint):
        return False
    excess = source.type.width - width
    if excess <= 0:
        return True
    if value.op is not expr.Binary.Op.SHIFT_RIGHT:
        return False
    distance = _constant_index_value(value.right, excess.bit_length())
    return distance is not None and distance >= excess


def _unsigned_literal(value: int, width: int) -> expr.Expr:
    dtype = types.Uint(width)
    bits = value.bit_length()
    if bits <= _WORD_BITS:
        return expr.Value(value, dtype)
    # Some Qiskit versions store integers wider than a word as binary64.
    # Assemble the exact value from integer words in the final width.
    mask = (1 << _WORD_BITS) - 1
    terms: deque[expr.Expr] = deque()
    for offset in range(0, bits, _WORD_BITS):
        word = (value >> offset) & mask
        if word:
            term = expr.Value(word, dtype)
            terms.append(expr.shift_left(term, offset) if offset else term)
    while len(terms) > 1:
        terms.append(expr.bit_or(terms.popleft(), terms.popleft()))
    return terms[0]


def _is_boolean_operand(value: object) -> bool:
    return isinstance(value, (Clbit, bool)) or (
        isinstance(value, expr.Expr) and value.type.kind is types.Bool
    )


def _classical_value_binary(operator: str, left: object, right: object) -> expr.Expr:
    shift = operator in ("<<", ">>")
    scalar_bit = shift and _is_boolean_operand(left)
    if scalar_bit:
        # Qiskit shifts unsigned integers. A scalar bit uses one bit of
        # storage, and its shifted result is still a scalar bit.
        left = expr.cast(left, types.Uint(1))
    operands = [left, right]
    for position, value in enumerate(operands):
        if type(value) is not int or value < 0:
            continue
        other = operands[1 - position]
        if (
            operator in _BITWISE_BINARIES
            and value in (0, 1)
            and _is_boolean_operand(other)
        ):
            # Scalar bit literals use the same Bool type as the other operand.
            operands[position] = bool(value)
            continue
        if value.bit_length() <= _WORD_BITS:
            continue
        if shift:
            if position == 0:
                continue
            width = value.bit_length()
        elif isinstance(other, ClassicalRegister):
            width = other.size
        elif isinstance(other, expr.Expr) and isinstance(other.type, types.Uint):
            width = other.type.width
        else:
            continue
        # Match Qiskit's literal-width inference, including its fit checks.
        # Only replace the storage of the integer payload.
        if _fits_uint(value, width):
            operands[position] = _unsigned_literal(value, width)
    result = _VALUE_BINARIES[operator](*operands)
    return expr.cast(result, types.Bool()) if scalar_bit else result


def _is_bit_view(node: ast.IndexExpression) -> bool:
    return isinstance(node.index, ast.DiscreteSet) or _is_range_index(node.index)


def _sized_signed_cast(node: ast.Expression) -> ast.Cast | None:
    if (
        isinstance(node, ast.Cast)
        and isinstance(node.type, ast.IntType)
        and node.type.size is not None
    ):
        return node
    return None


def _is_integer_collection(node: ast.Expression, context: State) -> bool:
    """Distinguish integer expressions from bit arrays in the source."""
    if isinstance(node, ast.Identifier):
        symbol = context.symbol_table.get(node.name, node)
        return symbol is not None and isinstance(
            symbol.type, (import_types.Int, import_types.Uint)
        )
    if isinstance(node, ast.Cast):
        return isinstance(node.type, (ast.IntType, ast.UintType)) and (
            node.type.size is not None
        )
    if isinstance(node, ast.IntegerLiteral):
        return True
    if isinstance(node, ast.UnaryExpression):
        return node.op.name in ("~", "-") and _is_integer_collection(
            node.expression, context
        )
    if isinstance(node, ast.BinaryExpression) and (
        node.op.name in _VALUE_BINARIES or node.op.name in ("%", "**")
    ):
        # Shifts retain the left operand's type. For other operators require
        # integer sources on both sides to keep mixed bit arrays distinct.
        return _is_integer_collection(node.lhs, context) and (
            node.op.name in ("<<", ">>") or _is_integer_collection(node.rhs, context)
        )
    return False


def _is_boolean_source(node: ast.Expression, context: State) -> bool:
    """Distinguish OpenQASM Boolean values from scalar bits."""
    if isinstance(node, ast.Identifier):
        symbol = context.symbol_table.get(node.name, node)
        return symbol is not None and isinstance(symbol.type, import_types.Bool)
    if isinstance(node, ast.BooleanLiteral):
        return True
    if isinstance(node, ast.Cast):
        return isinstance(node.type, ast.BoolType)
    if isinstance(node, ast.UnaryExpression):
        return bool(node.op.name == "!")
    return isinstance(node, ast.BinaryExpression) and (
        node.op.name in _COMPARISONS or node.op.name in _LOGICAL_BINARIES
    )


def _is_bit_source(node: ast.Expression, context: State, *, array: bool) -> bool:
    """Recover scalar bit or bit-array types carried by SDK Bool and Uint values."""
    if isinstance(node, ast.Identifier):
        symbol = context.symbol_table.get(node.name, node)
        source_type = import_types.BitArray if array else import_types.Bit
        return symbol is not None and isinstance(symbol.type, source_type)
    if isinstance(node, ast.BitstringLiteral):
        return array
    if isinstance(node, ast.Cast):
        return (
            isinstance(node.type, ast.BitType) and (node.type.size is not None) == array
        )
    if isinstance(node, ast.IndexExpression):
        if _is_bit_view(node):
            return array
        return (
            _single_index_operand(node) is not None
            and _is_integer_collection(node.collection, context) == array
        )
    if isinstance(node, ast.UnaryExpression) and node.op.name == "~":
        return _is_bit_source(node.expression, context, array=array)
    if isinstance(node, ast.BinaryExpression):
        operator = node.op.name
        if operator in ("<<", ">>"):
            return _is_bit_source(node.lhs, context, array=array)
        if operator in _BITWISE_BINARIES:
            left = _is_bit_source(node.lhs, context, array=array)
            right = _is_bit_source(node.rhs, context, array=array)
            if left and right:
                return True
            literal = node.rhs if left else node.lhs
            return (
                (left or right)
                and isinstance(literal, ast.IntegerLiteral)
                and literal.value in (0, 1)
            )
    return False


def _align_one_bit_arrays(
    node: ast.BinaryExpression, context: State, left: object, right: object
) -> tuple[object, object]:
    """Give two bit[1] operands the same SDK type before computing with them."""
    if (
        _is_boolean_operand(left) != _is_boolean_operand(right)
        and _is_bit_source(node.lhs, context, array=True)
        and _is_bit_source(node.rhs, context, array=True)
    ):
        bit_type = types.Uint(1)
        if expr.lift(left).type == bit_type:
            right = expr.cast(right, bit_type)
        elif expr.lift(right).type == bit_type:
            left = expr.cast(left, bit_type)
    return left, right


def _classical_identifiers(node: ast.Expression) -> Iterator[str]:
    """Find names in classical expressions the converter can resolve."""
    if isinstance(node, ast.Identifier):
        yield node.name
    elif isinstance(node, ast.Cast) and (
        isinstance(node.type, (ast.BitType, ast.BoolType, ast.FloatType))
        or (
            isinstance(node.type, (ast.IntType, ast.UintType))
            and node.type.size is not None
        )
    ):
        yield from _classical_identifiers(node.argument)
    elif isinstance(node, ast.UnaryExpression) and node.op.name in ("!", "~", "-"):
        yield from _classical_identifiers(node.expression)
    elif isinstance(node, ast.BinaryExpression) and (
        node.op.name in _PREDICATE_BINARY_OPERATORS
    ):
        yield from _classical_identifiers(node.lhs)
        yield from _classical_identifiers(node.rhs)
    elif isinstance(node, ast.IndexExpression):
        if (index := _single_index_operand(node)) is not None:
            yield from _classical_identifiers(node.collection)
            yield from _classical_identifiers(index)
        elif _is_bit_view(node):
            yield from _classical_identifiers(node.collection)


def _contains_condition_extension(node: ast.Expression) -> bool:
    """Recognize supported syntax that can need a typed expression."""
    if isinstance(node, ast.BooleanLiteral):
        return True
    if isinstance(node, ast.Cast):
        return isinstance(node.type, (ast.BitType, ast.BoolType)) or (
            isinstance(node.type, ast.UintType) and node.type.size is not None
        )
    if isinstance(node, ast.UnaryExpression):
        return bool(node.op.name in ("!", "~", "-"))
    if isinstance(node, ast.BinaryExpression):
        return node.op.name in _PREDICATE_BINARY_OPERATORS
    if isinstance(node, ast.IndexExpression):
        return _single_index_operand(node) is not None or _is_bit_view(node)
    return False


def _uses_gate_math(node: ast.Expression) -> bool:
    if isinstance(node, ast.FunctionCall):
        return True
    if isinstance(node, ast.BinaryExpression):
        return (
            node.op.name == "**"
            or _uses_gate_math(node.lhs)
            or _uses_gate_math(node.rhs)
        )
    if isinstance(node, ast.UnaryExpression):
        return _uses_gate_math(node.expression)
    return False


class _ControlFlowUsage(QASMVisitor):
    """Find runtime inputs and loop binders used by classical expressions."""

    def __init__(
        self, switch_selectors: dict[int, _SwitchSelector], source: str
    ) -> None:
        self.explicit_uint: set[int] = set()
        self.referenced: set[int] = set()
        self.typed_loop_uses: set[int] = set()
        self.capturing: set[int] = set()
        self.conditions: set[int] = set()
        self.compound_conditions: set[int] = set()
        self.runtime_float_inputs: set[int] = set()
        self.register_view_operands: set[int] = set()
        self.sized_integer_loops = False
        self.direct_switches: dict[int, _SwitchSelector] = {}
        self.duration_repaired = False
        self.compound_durations = False
        self.exact_box_durations: set[int] = set()
        self.gate_math_arguments: set[int] = set()
        self.gate_powers = False
        self.typed_gate_modifiers = False
        self.classical_storage = False
        self.measurements = False
        self._lines = source.split("\n")
        self._switch_selectors = switch_selectors
        self._binders: dict[str, ast.ForInLoop | ast.IODeclaration | None] = {}
        self._loops: list[ast.ForInLoop] = []
        self._binding_shadows: list[dict[str, ast.ForInLoop | ast.IODeclaration]] = []

    def _visit_local(self, statements: Iterable[ast.Statement]) -> None:
        shadowed: dict[str, ast.ForInLoop | ast.IODeclaration] = {}
        self._binding_shadows.append(shadowed)
        try:
            for statement in statements:
                self.visit(statement)
        finally:
            self._binding_shadows.pop()
            self._binders.update(shadowed)

    def visit_ForInLoop(self, node: ast.ForInLoop) -> None:
        self.visit(node.type)
        self.visit(node.set_declaration)
        if isinstance(
            node.set_declaration, (ast.RangeDefinition, ast.DiscreteSet)
        ) and any(_integer_collection_operands_to_prove(node.set_declaration)):
            # Loop sets and array views share the exact constant resolver.
            self.register_view_operands.add(id(node.set_declaration))
        name = node.identifier.name
        previous = self._binders.get(name)
        if (
            isinstance(node.type, (ast.IntType, ast.UintType))
            and node.type.size is not None
        ):
            self.sized_integer_loops = True
        if isinstance(node.type, ast.UintType) and node.type.size is not None:
            self.explicit_uint.add(id(node))
            self._binders[name] = node
        else:
            self._binders[name] = None
        self._loops.append(node)
        try:
            self._visit_local(node.block)
        finally:
            self._loops.pop()
            self._binders[name] = previous

    def visit_AliasStatement(self, node: ast.AliasStatement) -> None:
        # The right-hand side still sees the outer binding. The name only
        # shadows it in the remaining statements of this local scope.
        if isinstance(
            node.value, (ast.Identifier, ast.IndexExpression, ast.Concatenation)
        ):
            self.register_view_operands.add(id(node.value))
        self.visit(node.value)
        self._shadow_binding(node.target.name)

    def _shadow_binding(self, name: str) -> None:
        if (binder := self._binders.get(name)) is not None:
            if self._binding_shadows:
                self._binding_shadows[-1][name] = binder
            self._binders[name] = None

    def visit_Identifier(self, node: ast.Identifier) -> None:
        binder = self._binders.get(node.name)
        if isinstance(binder, ast.ForInLoop):
            self.referenced.add(id(binder))

    def visit_IndexedIdentifier(self, node: ast.IndexedIdentifier) -> None:
        for index in node.indices:
            operands = index.values if isinstance(index, ast.DiscreteSet) else index
            if _is_range_index(index) or any(map(_needs_integer_proof, operands)):
                self.register_view_operands.add(id(node))
                break
        self.generic_visit(node)

    def visit_QuantumMeasurementStatement(
        self, node: ast.QuantumMeasurementStatement
    ) -> None:
        if isinstance(node.target, ast.IndexedIdentifier):
            self.register_view_operands.add(id(node.target))
        self.generic_visit(node)

    def visit_QuantumMeasurement(self, node: ast.QuantumMeasurement) -> None:
        self.measurements = True
        self.generic_visit(node)

    def visit_ClassicalDeclaration(self, node: ast.ClassicalDeclaration) -> None:
        initialized_bit = isinstance(node.type, ast.BitType) and isinstance(
            node.init_expression, ast.Expression
        )
        if (
            initialized_bit
            or isinstance(node.type, (ast.BoolType, ast.FloatType, ast.StretchType))
            or (isinstance(node.type, ast.UintType) and node.type.size is not None)
        ):
            self.classical_storage = True
            if isinstance(node.init_expression, ast.Expression):
                self._select_bindings(node.init_expression)
        self.generic_visit(node)
        self._shadow_binding(node.identifier.name)

    def visit_IODeclaration(self, node: ast.IODeclaration) -> None:
        if node.io_identifier is ast.IOKeyword.input and isinstance(
            node.type, ast.FloatType
        ):
            self._binders[node.identifier.name] = node
        if node.io_identifier is ast.IOKeyword.input and (
            isinstance(node.type, ast.BoolType)
            or isinstance(node.type, ast.UintType)
            and node.type.size is not None
        ):
            self.classical_storage = True
        self.generic_visit(node)

    def visit_ClassicalAssignment(self, node: ast.ClassicalAssignment) -> None:
        if node.op is ast.AssignmentOperator["="] or node.op in _COMPOUND_ASSIGNMENTS:
            self.classical_storage = True
            self._select_bindings(node.rvalue)
            target = (
                node.lvalue
                if isinstance(node.lvalue, ast.Identifier)
                else _assignment_index_target(node.lvalue)
            )
            if target is not None:
                self._select_bindings(target)
        self.generic_visit(node)

    def visit_QuantumGate(self, node: ast.QuantumGate) -> None:
        self.gate_powers |= any(
            modifier.modifier is ast.GateModifierName.pow for modifier in node.modifiers
        )
        self.typed_gate_modifiers |= any(map(_modifier_needs_proof, node.modifiers))
        span = node.span
        if (
            span is not None
            and span.start_line >= 2
            and not self._lines[span.start_line - 1][: span.start_column].strip()
            and self._lines[span.start_line - 2].strip() == _QASM_GATE_MATH_COMMENT
        ):
            self.gate_math_arguments.update(
                id(argument) for argument in node.arguments if _uses_gate_math(argument)
            )
        self.generic_visit(node)

    def visit_BranchingStatement(self, node: ast.BranchingStatement) -> None:
        self._select(node.condition)
        self.visit(node.condition)
        self._visit_local(node.if_block)
        self._visit_local(node.else_block)

    def visit_WhileLoop(self, node: ast.WhileLoop) -> None:
        self._select(node.while_condition)
        self.visit(node.while_condition)
        self._visit_local(node.block)

    def visit_Box(self, node: ast.Box) -> None:
        if isinstance(node.duration, ast.DurationLiteral):
            rounded = node.duration.value
            self._restore_duration_literal(node.duration, allow_fractional_ticks=True)
            if node.duration.unit.name == "dt" and node.duration.value != rounded:
                self.exact_box_durations.add(id(node.duration))
        elif node.duration is not None:
            if isinstance(node.duration, ast.BinaryExpression | ast.UnaryExpression):
                self.compound_durations = True
            self.visit(node.duration)
        self._visit_local(node.body)

    def visit_DelayInstruction(self, node: ast.DelayInstruction) -> None:
        if isinstance(node.duration, ast.BinaryExpression | ast.UnaryExpression):
            self.compound_durations = True
        self.generic_visit(node)

    def visit_DurationLiteral(self, node: ast.DurationLiteral) -> None:
        self._restore_duration_literal(node, allow_fractional_ticks=False)

    def _restore_duration_literal(
        self, node: ast.DurationLiteral, *, allow_fractional_ticks: bool
    ) -> None:
        span = node.span
        ticks = node.unit.name == "dt"
        if (
            span is None
            or not isfinite(node.value)
            or node.value != int(node.value)
            or (not ticks and node.value < 2**53)
        ):
            return
        # The parser stores duration literals as floats. Recover exact integer
        # counts from the decimal spelling before building Qiskit durations.
        # A literal inside an expression can have a span covering only the
        # first character of its token. A whole duration can include brackets.
        match = _TIMING_LITERAL.match(
            self._lines[span.start_line - 1][span.start_column :]
        )
        if match is None:
            lines = self._lines[span.start_line - 1 : span.end_line]
            lines[-1] = lines[-1][: span.end_column + 1]
            lines[0] = lines[0][span.start_column :]
            spelling = re.sub(r"/\*.*?\*/|//[^\r\n]*", "", "\n".join(lines), flags=re.S)
            match = _TIMING_LITERAL.fullmatch(spelling.strip("[]() \t\r\n"))
        if match is None:
            return
        spelling = match[1]
        if node.value:
            exact = Decimal(spelling)
            if exact == exact.to_integral_value():
                value = int(exact)
                if value != node.value and (ticks or _is_wide_si_integer(value)):
                    node.value = value
                    self.duration_repaired = True
                return
        elif not spelling.lower().partition("e")[0].strip("0_."):
            # A zero significand stays zero regardless of exponent size.
            return
        if ticks and not allow_fractional_ticks:
            raise QASM3ImporterError("Integer duration is expected for 'dt' unit.")

    def visit_CompoundStatement(self, node: ast.CompoundStatement) -> None:
        self._visit_local(node.statements)

    def visit_SwitchStatement(self, node: ast.SwitchStatement) -> None:
        selector = self._switch_selectors.get(id(node))
        if selector is None:
            selector = _SwitchSelector(node.target, temporary=False)
            self.direct_switches[id(node)] = selector
        signed_cast = selector.signed_cast
        self._select(
            selector.expression if signed_cast is None else signed_cast.argument
        )
        self.visit(node.target)
        for labels, branch in node.cases:
            for label in labels:
                self.visit(label)
            self.visit(branch)
        if node.default is not None:
            self.visit(node.default)

    def _select(self, condition: ast.Expression) -> None:
        if isinstance(condition, ast.BinaryExpression) and condition.op.name in (
            "==",
            "!=",
        ):
            self.register_view_operands.update(
                id(operand)
                for operand in (condition.lhs, condition.rhs)
                if isinstance(operand, ast.IndexExpression) and _is_bit_view(operand)
            )
        if isinstance(condition, ast.Identifier) or _contains_condition_extension(
            condition
        ):
            self.compound_conditions.add(id(condition))
        if self._select_bindings(condition):
            self.conditions.add(id(condition))

    def _select_bindings(self, expression: ast.Expression) -> bool:
        found_loop = False
        for name in _classical_identifiers(expression):
            binder = self._binders.get(name)
            if isinstance(binder, ast.IODeclaration):
                self.runtime_float_inputs.add(id(binder))
                continue
            if not isinstance(binder, ast.ForInLoop):
                continue
            found_loop = True
            identity = id(binder)
            self.typed_loop_uses.add(identity)
            self.referenced.add(identity)
            for loop in reversed(self._loops):
                if loop is binder:
                    break
                self.capturing.add(id(loop))
        return found_loop


@dataclass(frozen=True)
class _SwitchSelector:
    expression: ast.Expression
    unsigned_width: int | None = None
    temporary: bool = True

    @property
    def signed_cast(self) -> ast.Cast | None:
        return None if self.temporary else _sized_signed_cast(self.expression)


@dataclass(frozen=True)
class _ExportedSwitches:
    ignored: set[int]
    selectors: dict[int, _SwitchSelector]


def _classical_backing_declaration(
    program: ast.Program, source: str
) -> ast.ClassicalDeclaration | None:
    """Recognize a generated storage array whose registers are defined by aliases."""
    if _QASM_CLASSICAL_BACKING_COMMENT not in source:
        return None
    lines = source.splitlines()
    candidates = [
        node
        for node in program.statements
        if isinstance(node, ast.ClassicalDeclaration)
        and isinstance(node.type, ast.BitType)
        and isinstance(node.type.size, ast.IntegerLiteral)
        and node.type.size.value > 0
        and node.init_expression is None
        and not node.annotations
        and re.fullmatch(r"quport_classical_bits(?:_[0-9]+)?", node.identifier.name)
        and (span := node.span) is not None
        and span.start_line >= 2
        and lines[span.start_line - 2].strip() == _QASM_CLASSICAL_BACKING_COMMENT
        and not lines[span.start_line - 1][: span.start_column].strip()
    ]
    if len(candidates) != 1:
        return None
    (declaration,) = candidates
    backing = declaration.identifier

    def indexed_uses_only(node: object) -> bool:
        if isinstance(node, ast.Identifier):
            return node is backing or node.name != backing.name
        if (
            isinstance(node, ast.IndexExpression)
            and isinstance(node.collection, ast.Identifier)
            and node.collection.name == backing.name
        ):
            return indexed_uses_only(node.index)
        if isinstance(node, ast.IndexedIdentifier) and node.name.name == backing.name:
            return indexed_uses_only(node.indices)
        if isinstance(node, ast.QASMNode):
            return all(map(indexed_uses_only, vars(node).values()))
        if isinstance(node, (list, tuple)):
            return all(map(indexed_uses_only, node))
        return True

    for node in program.statements:
        if (
            isinstance(node, ast.AliasStatement)
            and isinstance(selection := node.value, ast.IndexExpression)
            and isinstance(selection.collection, ast.Identifier)
            and selection.collection.name == backing.name
            and isinstance(selection.index, ast.DiscreteSet)
            and selection.index.values
        ):
            # The writer accesses individual backing bits via indices. Whole
            # array operands must retain their ordinary storage semantics.
            return declaration if indexed_uses_only(program) else None
    return None


def _exported_switches(program: ast.Program) -> _ExportedSwitches:
    """Recognize the single-use selector temporaries emitted by Qiskit and QuPort."""
    switch_type = getattr(ast, "SwitchStatement", None)
    declarations = {
        node.identifier.name: node
        for node in program.statements
        if isinstance(node, ast.ClassicalDeclaration)
        and (
            (isinstance(node.type, ast.IntType) and node.type.size is None)
            or (
                isinstance(node.type, ast.UintType)
                and isinstance(node.type.size, ast.IntegerLiteral)
                and node.type.size.value > 0
            )
        )
        and node.init_expression is None
        and not node.annotations
        and re.fullmatch(r"switch_dummy(?:_[0-9]+)?", node.identifier.name)
    }
    result = _ExportedSwitches(set(), {})
    if switch_type is None or not declarations:
        return result

    occurrences: Counter[str] = Counter()
    pairs: dict[str, tuple[ast.ClassicalAssignment, ast.SwitchStatement]] = {}

    def visit(value: object) -> None:
        if isinstance(value, ast.Identifier):
            if value.name in declarations:
                occurrences[value.name] += 1
        elif isinstance(value, ast.QASMNode):
            for child in vars(value).values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for assignment, switch in pairwise(value):
                if (
                    isinstance(assignment, ast.ClassicalAssignment)
                    and isinstance(assignment.lvalue, ast.Identifier)
                    and assignment.op.name == "="
                    and not assignment.annotations
                    and isinstance(switch, switch_type)
                    and isinstance(switch.target, ast.Identifier)
                    and switch.target.name == assignment.lvalue.name
                    and switch.target.name in declarations
                ):
                    pairs[switch.target.name] = assignment, switch
            # The AST stores switch cases in tuples of labels and bodies.
            for child in value:
                visit(child)

    visit(program)
    for name, (assignment, switch) in pairs.items():
        declaration = declarations[name]
        declared_at, assigned_at = declaration.span, assignment.span
        if (
            occurrences[name] == 3
            and declared_at is not None
            and assigned_at is not None
            and (declared_at.end_line, declared_at.end_column)
            < (assigned_at.start_line, assigned_at.start_column)
        ):
            selector = _SwitchSelector(assignment.rvalue)
            if isinstance(declaration.type, ast.UintType):
                cast, size = assignment.rvalue, declaration.type.size
                if not (
                    isinstance(size, ast.IntegerLiteral)
                    and isinstance(cast, ast.Cast)
                    and isinstance(cast.type, ast.UintType)
                    and isinstance(cast.type.size, ast.IntegerLiteral)
                    and cast.type.size.value == size.value
                    and (
                        size.value >= 32
                        or isinstance(cast.argument, ast.IntegerLiteral)
                    )
                ):
                    continue
                # The converter verifies this outer cast is a width-preserving
                # adapter before dropping it. Any inner casts remain intact.
                selector = _SwitchSelector(cast.argument, size.value)
            result.ignored.update((id(declaration), id(assignment)))
            result.selectors[id(switch)] = selector
    return result


def _fits_uint(value: int, width: int) -> bool:
    return value >= 0 and value.bit_length() <= width


def _fits_int(value: int, width: int) -> bool:
    magnitude = value if value >= 0 else -value - 1
    return magnitude.bit_length() < width


def _signed_bits(value: int, width: int) -> int:
    return value if value >= 0 else value + (1 << width)


def _widen_signed_bits(
    source: ClassicalRegister | expr.Expr, source_width: int, width: int
) -> ClassicalRegister | expr.Expr:
    if source_width == width:
        return source
    unsigned = types.Uint(width)
    encoded = (
        expr.cast(source, types.Uint(source_width))
        if isinstance(source, ClassicalRegister)
        else source
    )
    sign = expr.cast(expr.index(encoded, source_width - 1), unsigned)
    # Subtract the old signed modulus for negative values.
    return expr.sub(expr.cast(encoded, unsigned), expr.shift_left(sign, source_width))


@dataclass(frozen=True)
class _LegacyGatePhases:
    """Remember symbolic phases grouped in a custom gate definition."""

    header: ParameterExpression | None
    instructions: tuple[tuple[int, ParameterExpression | _LegacyGatePhases], ...]

    @classmethod
    def collect(
        cls, circuit: QuantumCircuit, phase_gates: set[str]
    ) -> _LegacyGatePhases | None:
        header = cls._phase(circuit.global_phase)
        instructions: list[tuple[int, ParameterExpression | _LegacyGatePhases]] = []
        for index, item in enumerate(circuit.data):
            operation = item.operation
            if type(operation) is GlobalPhaseGate:
                if (angle := cls._phase(operation.params[0])) is not None:
                    instructions.append((index, angle))
            elif type(operation) is Gate and (
                not operation.num_qubits or operation.name in phase_gates
            ):
                if (
                    child := cls.collect(operation.definition, phase_gates)
                ) is not None:
                    instructions.append((index, child))
        return (
            cls(header, tuple(instructions))
            if header is not None or instructions
            else None
        )

    @staticmethod
    def _phase(value: object) -> ParameterExpression | None:
        if (
            isinstance(value, ParameterExpression)
            and not isinstance(value, Parameter)
            and hasattr(value, "_symbol_expr")
        ):
            return value
        return None

    @staticmethod
    def _same_phase(left: float | ParameterExpression, right: object) -> bool:
        if isinstance(left, ParameterExpression) and isinstance(
            right, ParameterExpression
        ):
            # Legacy ParameterExpression equality can expand grouped terms.
            return bool(
                left.parameters == right.parameters
                and left.sympify() == right.sympify()
            )
        return bool(left == right)

    @staticmethod
    def _rebind(
        phase: ParameterExpression,
        bindings: dict[Parameter, float | ParameterExpression],
    ) -> float | ParameterExpression:
        from quport.distributed import (
            _legacy_phase_exponent,
            _legacy_phase_snapshot,
            _phase_positive_power_base,
            _phase_replay_expression,
        )

        expression = _phase_replay_expression(phase, legacy=True)
        if expression is None:
            expression = _legacy_phase_snapshot(phase)
        names = {key.name: bindings.get(key, key) for key in phase.parameters}
        arithmetic = {
            python_ast.Add: operator.add,
            python_ast.Sub: operator.sub,
            python_ast.Mult: operator.mul,
            python_ast.Div: operator.truediv,
            python_ast.Pow: operator.pow,
        }

        def evaluate(node: python_ast.expr) -> float | int | ParameterExpression:
            if isinstance(node, python_ast.Name):
                return names[node.id]
            if isinstance(node, python_ast.Constant) and type(node.value) in (
                float,
                int,
            ):
                return node.value
            if isinstance(node, python_ast.UnaryOp):
                value = evaluate(node.operand)
                return -value if isinstance(node.op, python_ast.USub) else value
            if isinstance(node, python_ast.BinOp):
                left, right = evaluate(node.left), evaluate(node.right)
                if isinstance(node.op, python_ast.Pow) and not (
                    _legacy_phase_exponent(right)
                    or isinstance(right, ParameterExpression)
                    and right.sympify().free_symbols
                    and (
                        _phase_positive_power_base(left)
                        or isinstance(left, ParameterExpression)
                        and left.sympify().free_symbols
                    )
                ):
                    raise ValueError("unsupported legacy replay power")
                if (
                    isinstance(node.op, python_ast.Div)
                    and type(left) is int
                    and type(right) is int
                ):
                    raise ValueError("division of numeric angle literals")
                return arithmetic[type(node.op)](left, right)
            if isinstance(node, python_ast.Call) and isinstance(
                node.func, python_ast.Name
            ):
                name = _PHASE_FUNCTION_ALIASES.get(node.func.id, node.func.id)
                argument = evaluate(node.args[0])
                if isinstance(argument, ParameterExpression):
                    return getattr(argument, name)()
                return _PHASE_FUNCTIONS[name](argument)
            raise ValueError("unsupported legacy phase expression")

        if expression is not None:
            try:
                restored = evaluate(expression)
                return restored
            except (
                ArithmeticError,
                AttributeError,
                CircuitError,
                KeyError,
                RecursionError,
                TypeError,
                ValueError,
            ):
                pass
        # The legacy substitution API also expects expressions for literals.
        return phase.subs(
            {
                key: (
                    value
                    if isinstance(value, ParameterExpression)
                    else key.assign(key, value)
                )
                for key, value in bindings.items()
            }
        )

    def restore(
        self,
        circuit: QuantumCircuit,
        bindings: dict[Parameter, float | ParameterExpression],
    ) -> QuantumCircuit | None:
        """Apply one simultaneous binding to the legacy phases that need it."""

        def rebound(phase: ParameterExpression) -> float | ParameterExpression | None:
            relevant = {
                key: bindings[key] for key in phase.parameters & bindings.keys()
            }
            if not relevant:
                return None
            replacement = self._rebind(phase, relevant)
            if isinstance(replacement, ParameterExpression):
                if replacement.parameters:
                    return replacement
                number = replacement.numeric()
            else:
                number = replacement
            return (
                float(number)
                if isinstance(number, (int, float)) and isfinite(number)
                else None
            )

        corrected = None
        if self.header is not None:
            angle = rebound(self.header)
            if angle is not None and not self._same_phase(angle, circuit.global_phase):
                corrected = circuit.copy()
                corrected.global_phase = angle
        for index, phase in self.instructions:
            item = circuit.data[index]
            operation = item.operation
            if isinstance(phase, _LegacyGatePhases):
                definition = phase.restore(operation.definition, bindings)
                if definition is None:
                    continue
                replacement_gate = operation.copy()
                replacement_gate.definition = definition
            else:
                angle = rebound(phase)
                if angle is None or self._same_phase(angle, operation.params[0]):
                    continue
                replacement_gate = GlobalPhaseGate(angle, label=operation.label)
            if corrected is None:
                corrected = circuit.copy()
            corrected.data[index] = item.replace(operation=replacement_gate)
        return corrected


class _RegisterViewResolver(ValueResolver):
    """Translate inclusive array ranges after resolving relative endpoints."""

    def __init__(
        self,
        context: State,
        strict: bool,
        *,
        integer_constant: Callable[
            [ast.Expression], tuple[int, import_types.Int | import_types.Uint]
        ],
    ) -> None:
        super().__init__(context, strict=strict)
        self._integer_constant = integer_constant
        self._proof_indices: set[int] = set()
        self.repaired = False

    def visit(
        self, node: ast.QASMNode, context: None = None
    ) -> tuple[Any, import_types.Type]:
        if isinstance(node, (ast.RangeDefinition, ast.DiscreteSet)):
            self._proof_indices.update(
                map(id, _integer_collection_operands_to_prove(node))
            )
        if isinstance(node, ast.Expression) and id(node) in self._proof_indices:
            value, value_type = self._integer_constant(node)
            self.repaired = True
        else:
            value, value_type = super().visit(node, context)
        return value, value_type

    def visit_Concatenation(
        self, node: ast.Concatenation
    ) -> tuple[tuple[Clbit | Qubit, ...] | None, import_types.Type]:
        left, left_type = self.visit(node.lhs)
        right, right_type = self.visit(node.rhs)
        array_type: type[import_types.BitArray] | type[import_types.QubitArray]
        if isinstance(
            left_type, (import_types.Bit, import_types.BitArray)
        ) and isinstance(right_type, (import_types.Bit, import_types.BitArray)):
            array_type = import_types.BitArray
        elif isinstance(
            left_type, (import_types.Qubit, import_types.QubitArray)
        ) and isinstance(right_type, (import_types.Qubit, import_types.QubitArray)):
            array_type = import_types.QubitArray
        else:
            return None, import_types.Error()
        # A scalar alias is one source wire when used in a concatenation.
        scalar = (Clbit, Qubit)
        self.repaired |= isinstance(left, scalar) or isinstance(right, scalar)
        bits = (left,) if isinstance(left, scalar) else tuple(left)
        bits += (right,) if isinstance(right, scalar) else tuple(right)
        return bits, array_type(len(bits))

    def bit_indices(self, node: ast.IndexExpression, width: int) -> Sequence[int]:
        """Use array indexing rules without allocating the underlying bits."""
        positions, _ = self._index_collection(
            range(width), import_types.BitArray(width), node.index, node
        )
        # A slice or discrete selection over a range yields integer positions.
        return cast(Sequence[int], positions)

    def _index_collection(
        self,
        collection: Any,
        collection_type: import_types.Type,
        indexer: ast.IndexElement,
        base: ast.QASMNode,
    ) -> tuple[Any, import_types.Type]:
        range_operand = None
        if isinstance(indexer, list):
            if len(indexer) == 1 and isinstance(indexer[0], ast.RangeDefinition):
                range_operand = indexer[0]
            else:
                self._proof_indices.update(
                    id(operand) for operand in indexer if _needs_integer_proof(operand)
                )
        if (
            isinstance(
                collection_type, (import_types.BitArray, import_types.QubitArray)
            )
            and range_operand is not None
        ):
            resolved, _ = self.visit(range_operand)
            size = len(collection)
            step = 1 if resolved.step is None else resolved.step
            direction = 1 if step > 0 else -1
            start = resolved.start
            # Resolve a relative endpoint before turning it into an
            # exclusive stop. Passing -1 directly to Python would make
            # it refer to the last element rather than before index 0.
            end = None if resolved.stop is None else resolved.stop - direction
            if end is not None and end < 0:
                end += size
            valid_start = start is None or -size <= start < size
            valid_end = end is None or 0 <= end < size
            if not valid_start or not valid_end:
                # The SDK can silently clip this range. Reject it before
                # the caller can fall back to the shortened SDK circuit.
                raise QASM3ImporterError(
                    "a wire range endpoint is outside its register"
                )
            if step and end is not None:
                stop = end + direction
                corrected = slice(start, None if stop == -1 else stop, resolved.step)
                native_indices = range(*resolved.indices(size))
                if range(*corrected.indices(size)) != native_indices:
                    value = collection[corrected]
                    self.repaired = True
                    return value, type(collection_type)(len(value))
        value, value_type = super()._index_collection(
            collection, collection_type, indexer, base
        )
        return value, value_type


@dataclass(frozen=True)
class _SeparatedScalarControl:
    operation: Gate
    phases: tuple[GlobalPhaseGate | _DeferredScalarPhaseGate, ...]
    residual: Gate | None
    controls: int
    state: int


def _untyped_integer(
    node: ast.Expression, *, allow_bitwise: bool = False
) -> int | None:
    """Evaluate integer arithmetic that has no authored fixed width."""
    if isinstance(node, ast.IntegerLiteral):
        return cast(int, node.value)
    if isinstance(node, ast.UnaryExpression) and node.op.name == "-":
        operand = _untyped_integer(node.expression, allow_bitwise=allow_bitwise)
        return None if operand is None else -operand
    if not isinstance(node, ast.BinaryExpression):
        return None
    name = node.op.name
    operation = _DURATION_INTEGER_BINARIES.get(name)
    if operation is None and name not in ("/", "%", "**"):
        return None
    bitwise = name in _BITWISE_BINARIES or name in ("<<", ">>")
    if bitwise and not allow_bitwise:
        return None
    left = _untyped_integer(node.lhs, allow_bitwise=allow_bitwise)
    right = _untyped_integer(node.rhs, allow_bitwise=allow_bitwise)
    if left is None or right is None:
        return None
    if name in ("/", "%"):
        return _integer_quotient_or_remainder(name, left, right)
    if name == "**":
        return _bounded_integer_power(left, right)
    if bitwise:
        if left < 0 or right < 0:
            return None
        if name == "<<":
            if not left:
                return 0
            bits = left.bit_length()
            # Bound new allocations by the existing timing proof's precision.
            if bits + right > max(float_info.max_exp, bits):
                return None
        elif name == ">>" and right >= left.bit_length():
            return 0
    assert operation is not None
    return operation(left, right)


def _untyped_duration_integer(node: ast.Expression) -> int | None:
    return _untyped_integer(node, allow_bitwise=True)


def _integer_quotient_or_remainder(
    name: str, left: int, right: int, *, signed_width: int | None = None
) -> int | None:
    if not right:
        return None
    # Both operators use the integer quotient truncated toward zero.
    quotient = int(Fraction(left, right))
    if signed_width is not None and not _fits_int(quotient, signed_width):
        return None
    return quotient if name == "/" else left - quotient * right


def _bounded_integer_power(base: int, exponent: int) -> int | None:
    if exponent < 0:
        return None
    if exponent == 0:
        return 1
    if base in (0, 1):
        return base
    if base == -1:
        return -1 if exponent % 2 else 1
    bits = abs(base).bit_length()
    # Check a lower bound before allocating the result. An authored wide
    # integer can retain its width without allowing unbounded expansion.
    limit = max(float_info.max_exp, bits)
    if (bits - 1) * exponent + 1 > limit:
        return None
    powered = pow(base, exponent)
    return powered if abs(powered).bit_length() <= limit else None


@dataclass(frozen=True)
class _SignedTimingInteger:
    # Qiskit's classical IR has no signed integer. Retain the type until
    # the enclosing integer arithmetic or comparison has been evaluated.
    value: int
    width: int | None
    # The positive and negative magnitudes are mutually exclusive in each
    # evaluation. Both may be present when rounding changes the sign.
    magnitudes: tuple[expr.Expr | None, expr.Expr | None] | None = None

    @property
    def magnitude_width(self) -> int:
        if self.magnitudes is None:
            return max(1, abs(self.value).bit_length())
        return max(
            int(magnitude.type.width)
            for magnitude in self.magnitudes
            if magnitude is not None and isinstance(magnitude.type, types.Uint)
        )

    def magnitudes_at_width(
        self, dtype: types.Uint
    ) -> tuple[expr.Expr | None, expr.Expr | None]:
        if self.magnitudes is None:
            literal = _unsigned_literal(abs(self.value), dtype.width)
            return (None, literal) if self.value < 0 else (literal, None)
        positive, negative = self.magnitudes
        if positive is not None and positive.type != dtype:
            positive = expr.cast(positive, dtype)
        if negative is not None and negative.type != dtype:
            negative = expr.cast(negative, dtype)
        return positive, negative

    def as_expression(self) -> expr.Expr:
        if self.magnitudes is None:
            return _duration_integer_literal(self.value)
        positive, negative = self.magnitudes
        if positive is None:
            assert negative is not None
            return _signed_magnitude_expression(negative, True)
        if negative is None:
            return positive
        return expr.sub(
            expr.cast(positive, types.Float()), expr.cast(negative, types.Float())
        )


def _signed_timing_integer(
    value: int, width: int | None
) -> _SignedTimingInteger | None:
    if width is not None and (width <= 0 or not _fits_int(value, width)):
        return None
    return _SignedTimingInteger(value, width)


def _duration_integer_literal(integer: int) -> expr.Expr:
    magnitude = abs(integer)
    literal = _unsigned_literal(magnitude, max(1, magnitude.bit_length()))
    return _signed_magnitude_expression(literal, integer < 0)


def _signed_magnitude_expression(magnitude: expr.Expr, negative: bool) -> expr.Expr:
    return (
        expr.mul(-1.0, expr.cast(magnitude, types.Float())) if negative else magnitude
    )


def _timing_cast_values(operand: expr.Expr) -> tuple[int, int | None] | None:
    from quport.schedule import _constant_duration_value

    if operand.type.kind not in (types.Bool, types.Uint, types.Float):
        return None
    proof = _constant_duration_value(operand)
    if proof is None:
        return None
    exact, rounded, _ = proof
    return int(exact), None if rounded is None else int(rounded)


def _constant_timing_cast_value(operand: expr.Expr) -> int | None:
    values = _timing_cast_values(operand)
    return values[0] if values is not None and values[0] == values[1] else None


def _timing_unsigned_power(
    operand: expr.Expr, exponent: int, *, width: int | None = None
) -> expr.Expr | None:
    assert isinstance(operand.type, types.Uint)
    values = _timing_cast_values(operand)
    if values is None:
        return None
    exact, rounded = values
    result = _bounded_integer_power(exact, exponent)
    native = None if rounded is None else _bounded_integer_power(rounded, exponent)
    if result is None or (rounded is not None and native is None):
        return None
    bits = max(int(operand.type.width), result.bit_length(), (native or 0).bit_length())
    if width is not None and bits > width:
        return None
    if native == result:
        return _unsigned_literal(result, bits)
    dtype = types.Uint(bits)
    factor = operand if operand.type == dtype else expr.cast(operand, dtype)
    if exponent == 0:
        # Preserve an unavailable base evaluation even though its exact
        # value makes no contribution to the zeroth power.
        return expr.add(_unsigned_literal(1, bits), expr.mul(factor, 0))
    if exponent == 1 or (rounded is not None and max(exact, rounded) <= 1):
        return factor
    # Do not emit an unbounded number of factors when the native value is
    # unavailable and the exact base happened to be zero or one.
    if exponent > float_info.max_exp:
        return None
    product = _unsigned_literal(1, bits)
    while exponent:
        if exponent % 2:
            product = expr.mul(product, factor)
        exponent //= 2
        if exponent:
            factor = expr.mul(factor, factor)
    return product


def _signed_timing_magnitudes(
    positive: expr.Expr | None, negative: expr.Expr | None, width: int | None
) -> _SignedTimingInteger | None:
    values: list[tuple[int, int | None]] = []
    for magnitude in (positive, negative):
        if magnitude is None:
            values.append((0, 0))
            continue
        assert isinstance(magnitude.type, types.Uint)
        proof = _timing_cast_values(magnitude)
        if proof is None:
            return None
        exact, rounded = proof
        if not _fits_uint(exact, magnitude.type.width) or (
            rounded is not None and not _fits_uint(rounded, magnitude.type.width)
        ):
            return None
        values.append(proof)
    (exact_positive, rounded_positive), (exact_negative, rounded_negative) = values
    if (exact_positive and exact_negative) or (rounded_positive and rounded_negative):
        return None
    value = exact_positive - exact_negative
    rounded = (
        rounded_positive - rounded_negative
        if rounded_positive is not None and rounded_negative is not None
        else None
    )
    signed = _signed_timing_integer(value, width)
    if signed is None or rounded == value:
        return signed
    if width is not None and rounded is not None and not _fits_int(rounded, width):
        return None
    magnitudes = (
        positive if values[0] != (0, 0) else None,
        negative if values[1] != (0, 0) else None,
    )
    return replace(signed, magnitudes=magnitudes)


def _signed_timing_float_cast(
    operand: expr.Expr, width: int | None
) -> _SignedTimingInteger | None:
    values = _timing_cast_values(operand)
    if values is None:
        return None
    value, rounded = values
    signed = _signed_timing_integer(value, width)
    if signed is None or rounded == value:
        return signed
    bits = max(1, abs(value).bit_length(), abs(rounded or 0).bit_length())
    dtype = types.Uint(bits)
    if rounded is not None and (value < 0 < rounded or rounded < 0 < value):
        # Mask before truncating so each conversion has a nonnegative
        # operand in both evaluations, including for fractional inputs.
        below_zero = expr.less(operand, 0.0)
        positive_part = expr.mul(
            operand, expr.cast(expr.logic_not(below_zero), types.Float())
        )
        negative_part = expr.mul(
            expr.mul(-1.0, operand), expr.cast(below_zero, types.Float())
        )
        return _signed_timing_magnitudes(
            expr.cast(positive_part, dtype), expr.cast(negative_part, dtype), width
        )
    # One sign covers both results, including when either is zero. Use
    # unsigned magnitude to retain the authored Float-to-integer rounding.
    negative = value < 0 or (rounded is not None and rounded < 0)
    magnitude = expr.mul(-1.0, operand) if negative else operand
    unsigned = expr.cast(magnitude, dtype)
    return (
        _signed_timing_magnitudes(None, unsigned, width)
        if negative
        else _signed_timing_magnitudes(unsigned, None, width)
    )


def _signed_timing_cast(
    argument: ast.Expression,
    operand: expr.Expr | _SignedTimingInteger,
    width: int | None,
) -> _SignedTimingInteger | None:
    if isinstance(operand, _SignedTimingInteger):
        if operand.magnitudes is not None:
            return _signed_timing_magnitudes(*operand.magnitudes, width)
        return _signed_timing_integer(operand.value, width)
    value = _untyped_duration_integer(argument)
    if value is None:
        if operand.type.kind is types.Float:
            return _signed_timing_float_cast(operand, width)
        value = _constant_timing_cast_value(operand)
        if value is None:
            return None
        if (
            isinstance(operand.type, types.Uint)
            and width == operand.type.width == value.bit_length()
        ):
            value -= 1 << width
    return _signed_timing_integer(value, width)


def _add_timing_magnitudes(
    first: expr.Expr | None, second: expr.Expr | None
) -> expr.Expr | None:
    if first is None:
        return second
    return first if second is None else expr.add(first, second)


def _multiply_timing_magnitudes(
    first: expr.Expr | None, second: expr.Expr | None
) -> expr.Expr | None:
    return None if first is None or second is None else expr.mul(first, second)


def _signed_timing_difference(
    positive: expr.Expr | None, negative: expr.Expr | None, width: int | None
) -> _SignedTimingInteger | None:
    if positive is None or negative is None:
        return _signed_timing_magnitudes(positive, negative, width)
    result = _signed_timing_magnitudes(expr.sub(positive, negative), None, width)
    if result is not None:
        return result
    result = _signed_timing_magnitudes(None, expr.sub(negative, positive), width)
    if result is not None:
        return result
    # When the ordering differs, mask the operands before subtracting.
    # Both unsigned subtractions then stay in range in each evaluation.
    below_zero = expr.less(positive, negative)
    plus = expr.cast(expr.logic_not(below_zero), positive.type)
    minus = expr.cast(below_zero, positive.type)
    return _signed_timing_magnitudes(
        expr.sub(expr.mul(positive, plus), expr.mul(negative, plus)),
        expr.sub(expr.mul(negative, minus), expr.mul(positive, minus)),
        width,
    )


def _timing_negative(
    positive: expr.Expr | None, negative: expr.Expr | None
) -> expr.Expr | bool:
    if positive is None or negative is None:
        return negative is not None
    return expr.not_equal(negative, 0)


def _rounded_signed_timing_binary(
    name: str,
    first: _SignedTimingInteger,
    second: _SignedTimingInteger,
    width: int | None,
) -> expr.Expr | _SignedTimingInteger | None:
    first_bits, second_bits = first.magnitude_width, second.magnitude_width
    if name == "**":
        if second.magnitudes is not None or second.value < 0:
            return None
        exponent = second.value
        positive, negative = first.magnitudes_at_width(types.Uint(first_bits))
        if exponent == 0:
            base = _add_timing_magnitudes(positive, negative)
            assert base is not None
            return _signed_timing_magnitudes(
                _timing_unsigned_power(base, 0), None, width
            )
        if positive is not None:
            positive = _timing_unsigned_power(positive, exponent)
            if positive is None:
                return None
        if negative is not None:
            negative = _timing_unsigned_power(negative, exponent)
            if negative is None:
                return None
        if exponent % 2:
            return _signed_timing_magnitudes(positive, negative, width)
        # An even power sends both exclusive magnitudes to the positive side.
        return _signed_timing_magnitudes(
            _add_timing_magnitudes(positive, negative), None, width
        )
    bits = (
        first_bits + second_bits if name == "*" else max(first_bits, second_bits)
    ) + 1
    dtype = types.Uint(bits)
    ap, an = first.magnitudes_at_width(dtype)
    bp, bn = second.magnitudes_at_width(dtype)
    if name in _COMPARISONS:
        # Comparing ap - an and bp - bn is equivalent to comparing
        # unsigned cross-sums. This also handles either signed zero.
        left = _add_timing_magnitudes(ap, bn)
        right = _add_timing_magnitudes(bp, an)
        zero = _unsigned_literal(0, bits)
        return _COMPARISONS[name](
            left if left is not None else zero, right if right is not None else zero
        )
    if name in ("+", "-"):
        if name == "-":
            bp, bn = bn, bp
        return _signed_timing_difference(
            _add_timing_magnitudes(ap, bp), _add_timing_magnitudes(an, bn), width
        )
    if name == "*":
        return _signed_timing_magnitudes(
            _add_timing_magnitudes(
                _multiply_timing_magnitudes(ap, bp), _multiply_timing_magnitudes(an, bn)
            ),
            _add_timing_magnitudes(
                _multiply_timing_magnitudes(ap, bn), _multiply_timing_magnitudes(an, bp)
            ),
            width,
        )
    if name not in ("/", "%"):
        return None
    a, b = _add_timing_magnitudes(ap, an), _add_timing_magnitudes(bp, bn)
    assert a is not None and b is not None
    quotient = expr.div(a, b)
    negative = _timing_negative(ap, an)
    if name == "%":
        magnitude: expr.Expr = expr.sub(a, expr.mul(quotient, b))
    else:
        magnitude = quotient
        other = _timing_negative(bp, bn)
        negative = (
            negative != other
            if isinstance(negative, bool) and isinstance(other, bool)
            else expr.not_equal(negative, other)
        )
    if isinstance(negative, bool):
        return (
            _signed_timing_magnitudes(None, magnitude, width)
            if negative
            else _signed_timing_magnitudes(magnitude, None, width)
        )
    return _signed_timing_magnitudes(
        expr.mul(magnitude, expr.cast(expr.logic_not(negative), dtype)),
        expr.mul(magnitude, expr.cast(negative, dtype)),
        width,
    )


def _signed_timing_binary(
    node: ast.BinaryExpression,
    left: expr.Expr | int | _SignedTimingInteger,
    right: expr.Expr | int | _SignedTimingInteger,
    signed: _SignedTimingInteger,
) -> expr.Expr | _SignedTimingInteger | None:
    values = []
    for source, operand in ((node.lhs, left), (node.rhs, right)):
        if isinstance(operand, _SignedTimingInteger):
            values.append(operand)
        elif (integer := _untyped_duration_integer(source)) is not None:
            values.append(_SignedTimingInteger(integer, None))
        elif (
            isinstance(operand, expr.Expr)
            and isinstance(operand.type, types.Uint)
            and signed.width is not None
            and operand.type.width < signed.width
        ):
            # A narrower unsigned type fits entirely in the signed type.
            converted = _signed_timing_magnitudes(operand, None, signed.width)
            if converted is None:
                return None
            values.append(converted)
        else:
            return None
    first, second = values
    name = node.op.name
    width = (
        max(first.width, second.width)
        if first.width is not None and second.width is not None
        else None
    )
    if first.magnitudes is not None or second.magnitudes is not None:
        return _rounded_signed_timing_binary(name, first, second, width)
    if name in _COMPARISONS:
        # Translate both values by the same integer before comparing. This
        # preserves their order without rounding wide negative values.
        offset = min(0, first.value, second.value)
        a, b = first.value - offset, second.value - offset
        bits = max(1, a.bit_length(), b.bit_length())
        return _COMPARISONS[name](
            _unsigned_literal(a, bits), _unsigned_literal(b, bits)
        )
    if name in ("/", "%"):
        quotient_or_remainder = _integer_quotient_or_remainder(
            name, first.value, second.value
        )
        if quotient_or_remainder is None:
            return None
        result = quotient_or_remainder
    elif name == "**":
        powered = _bounded_integer_power(first.value, second.value)
        if powered is None:
            return None
        result = powered
    elif (operation := _SIGNED_CONSTANT_ARITHMETIC.get(name)) is not None:
        result = operation(first.value, second.value)
    else:
        return None
    return _signed_timing_integer(result, width)


def _promote_timing_scalar(
    operand: expr.Expr | int, other: expr.Expr | int
) -> expr.Expr | int:
    if isinstance(other, expr.Expr) and other.type.kind is types.Float:
        numeric = expr.lift(operand)
        if numeric.type.kind is types.Uint:
            # Preserve the source integer for exact timing proofs while
            # recording the binary64 conversion the operation requires.
            return expr.cast(numeric, types.Float())
    return operand


def _compound_duration_node(
    node: ast.Expression,
    resolve_identifier: Callable[[ast.Identifier], expr.Expr | None],
) -> expr.Expr | _SignedTimingInteger | None:
    """Recover the expression tree of a constant timing operand."""
    if isinstance(node, ast.Identifier):
        return resolve_identifier(node)
    if isinstance(node, ast.DurationLiteral):
        magnitude = node.value
        if not math.isfinite(magnitude):
            return None
        unit = node.unit.name
        if unit == "dt":
            if magnitude != int(magnitude):
                return None
            magnitude = int(magnitude)
        elif (wide := _wide_si_duration(magnitude, unit)) is not None:
            return wide
        return expr.lift(_DURATION_UNITS[unit](magnitude))
    if (integer := _untyped_duration_integer(node)) is not None:
        # Size the SDK literal after the untyped arithmetic. A single-bit
        # type inferred from 1 would otherwise make 1 + 1 overflow.
        return _duration_integer_literal(integer)
    if isinstance(node, ast.BooleanLiteral):
        return expr.lift(node.value)
    if isinstance(node, ast.FloatLiteral):
        return expr.lift(node.value) if math.isfinite(node.value) else None
    if isinstance(node, ast.BinaryExpression):
        name = node.op.name
        operator = _DURATION_BINARIES.get(name)
        if operator is None and name not in ("%", "**"):
            return None
        # Let Qiskit infer the width of a word-sized literal from the typed
        # operand. Wider literals need exact construction before that step.
        left = (
            node.lhs.value
            if isinstance(node.lhs, ast.IntegerLiteral)
            and node.lhs.value.bit_length() <= _WORD_BITS
            else _compound_duration_node(node.lhs, resolve_identifier)
        )
        right = (
            node.rhs.value
            if isinstance(node.rhs, ast.IntegerLiteral)
            and node.rhs.value.bit_length() <= _WORD_BITS
            else _compound_duration_node(node.rhs, resolve_identifier)
        )
        if left is None or right is None:
            return None
        signed = left if isinstance(left, _SignedTimingInteger) else right
        if isinstance(signed, _SignedTimingInteger):
            other, source = (right, node.rhs) if signed is left else (left, node.lhs)
            if (
                not isinstance(other, expr.Expr)
                or other.type.kind not in (types.Duration, types.Float)
                or _untyped_duration_integer(source) is not None
            ):
                return _signed_timing_binary(node, left, right, signed)
            left = (
                left.as_expression() if isinstance(left, _SignedTimingInteger) else left
            )
            right = (
                right.as_expression()
                if isinstance(right, _SignedTimingInteger)
                else right
            )
        if name == "%":
            quotient = expr.div(left, right)
            if isinstance(quotient.type, types.Uint):
                return expr.sub(quotient.left, expr.mul(quotient, quotient.right))
        elif name == "**":
            # Use the same unsigned operand promotion as multiplication.
            operands = expr.mul(left, right)
            if (
                isinstance(operands.type, types.Uint)
                and (exponent := _constant_timing_cast_value(operands.right))
                is not None
            ):
                return _timing_unsigned_power(
                    operands.left, exponent, width=int(operands.type.width)
                )
        if operator is None:
            return None
        if name in _UNSIGNED_ARITHMETIC or name in _COMPARISONS:
            left = _promote_timing_scalar(left, right)
            right = _promote_timing_scalar(right, left)
        if (
            name == "<<"
            and isinstance(left, expr.Value)
            and isinstance(left.type, types.Uint)
            and isinstance(distance := expr.lift(right), expr.Value)
            and isinstance(distance.type, types.Uint)
            and (
                shifted := _shifted_index_value(
                    "SHIFT_LEFT",
                    left.value,
                    distance.value,
                    left.type.width,
                    float_info.max_exp,
                )
            )
            is not None
        ):
            return _unsigned_literal(shifted, left.type.width)
        return operator(left, right)
    if isinstance(node, ast.UnaryExpression):
        operand = _compound_duration_node(node.expression, resolve_identifier)
        if operand is None:
            return None
        if isinstance(operand, _SignedTimingInteger):
            if node.op.name == "-":
                if operand.magnitudes is not None:
                    positive, negative = operand.magnitudes
                    return _signed_timing_magnitudes(negative, positive, operand.width)
                return _signed_timing_integer(-operand.value, operand.width)
            return None
        match node.op.name:
            case "~":
                return expr.bit_not(operand)
            case "!":
                return expr.logic_not(operand)
            case "-":
                if isinstance(operand, expr.Value):
                    if isinstance(operand.value, Duration):
                        value = operand.value
                        return expr.lift(_DURATION_UNITS[value.unit()](-value.value()))
                    if type(operand.value) is float:
                        return expr.lift(-operand.value)
                negate = getattr(expr, "negate", None)
                if negate is not None:
                    return negate(operand)
                if isinstance(operand.type, (types.Duration, types.Float)):
                    return expr.mul(-1.0, operand)
        return None
    if isinstance(node, ast.Cast):
        target = node.type
        if isinstance(target, ast.IntType) and isinstance(
            node.argument, ast.BitstringLiteral
        ):
            width = node.argument.width
            if target.size is None or _untyped_duration_integer(target.size) != width:
                return None
            operand = _unsigned_literal(node.argument.value, width)
        else:
            operand = _compound_duration_node(node.argument, resolve_identifier)
        if operand is None:
            return None
        if isinstance(target, ast.IntType):
            width = None
            if target.size is not None:
                width = _untyped_duration_integer(target.size)
                if width is None or width <= 0:
                    return None
            return _signed_timing_cast(node.argument, operand, width)
        if isinstance(target, ast.UintType) and isinstance(
            target.size, ast.IntegerLiteral
        ):
            width = target.size.value
            if width <= 0:
                return None
            if isinstance(operand, _SignedTimingInteger):
                if operand.magnitudes is not None:
                    positive, negative = operand.magnitudes
                    if negative is None:
                        assert positive is not None
                        return expr.cast(positive, types.Uint(width))
                    if operand.width != width or width >= float_info.max_exp:
                        return None
                    # A same-width cast copies the signed bit pattern.
                    # Offset only the negative, nonzero magnitude.
                    dtype = types.Uint(width + 1)
                    positive, negative = operand.magnitudes_at_width(dtype)
                    assert negative is not None
                    offset = expr.mul(
                        _unsigned_literal(1 << width, dtype.width),
                        expr.cast(expr.not_equal(negative, 0), dtype),
                    )
                    encoded = _add_timing_magnitudes(
                        positive, expr.sub(offset, negative)
                    )
                    assert encoded is not None
                    return expr.cast(encoded, types.Uint(width))
                if operand.width == width and width <= float_info.max_exp:
                    value = _signed_bits(operand.value, width)
                else:
                    value = operand.value
                return (
                    _unsigned_literal(value, width)
                    if _fits_uint(value, width)
                    else None
                )
            unsigned = types.Uint(width)
            if (
                isinstance(operand, expr.Value)
                and isinstance(operand.type, types.Uint)
                and _fits_uint(operand.value, width)
            ):
                # The exporter uses a cast to preserve a literal's width.
                return expr.Value(operand.value, unsigned)
            return expr.cast(operand, unsigned)
        if isinstance(target, ast.FloatType) and (
            target.size is None
            or isinstance(target.size, ast.IntegerLiteral)
            and target.size.value == 64
        ):
            value = (
                operand.as_expression()
                if isinstance(operand, _SignedTimingInteger)
                else operand
            )
            return expr.cast(value, types.Float())
        if isinstance(target, ast.BoolType):
            if isinstance(operand, _SignedTimingInteger):
                if operand.magnitudes is not None:
                    positive, negative = operand.magnitudes
                    if positive is None:
                        assert negative is not None
                        return expr.cast(negative, types.Bool())
                    nonzero = expr.cast(positive, types.Bool())
                    return (
                        nonzero
                        if negative is None
                        else expr.logic_or(nonzero, expr.cast(negative, types.Bool()))
                    )
                return expr.lift(bool(operand.value))
            return expr.cast(operand, types.Bool())
    return None


def _repair_deferred_duration_scalars(duration: expr.Expr) -> expr.Expr | None:
    """Recover rounded-zero divisors in the scalar parts of deferred timing."""
    from quport.schedule import _constant_duration_value

    repaired, unavailable = _repair_qasm_duration_divisors(duration)
    if unavailable or repaired is duration:
        return None
    pending = [(duration, repaired)]
    scalar_repaired = False
    while pending:
        original, updated = pending.pop()
        if original is updated:
            continue
        if original.type.kind is types.Duration:
            if isinstance(original, expr.Binary) and isinstance(updated, expr.Binary):
                pending.extend(
                    ((original.left, updated.left), (original.right, updated.right))
                )
            elif isinstance(original, (expr.Cast, expr.Unary)) and isinstance(
                updated, (expr.Cast, expr.Unary)
            ):
                pending.append((original.operand, updated.operand))
            continue
        # The complete duration can depend on stretches or a backend clock.
        # Prove each modified scalar independently before accepting the repair.
        value = _constant_duration_value(original)
        proof = _constant_duration_value(updated)
        if (
            value is None
            or proof is None
            or proof[0] != value[0]
            or proof[0] < 0
            or proof[1] is None
            or proof[1] < 0
            or proof[2] is not None
        ):
            return None
        scalar_repaired = True
    return repaired if scalar_repaired else None


class _CompatibilityConverter(ConvertVisitor):
    def __init__(
        self,
        selected: set[int],
        conditions: set[int],
        compound_conditions: set[int],
        switches: _ExportedSwitches,
        *,
        runtime_float_inputs: set[int],
        register_view_operands: set[int],
        classical_backing: ast.ClassicalDeclaration | None,
        unused_legacy_indices: set[int],
        unused_typed_indices: set[int],
        materialized_indices: set[int],
        preserve_phases: bool,
        ordered_phases: set[int],
        phase_groups: dict[int, int],
        phase_bindings: dict[int, _PhaseMarker],
        exact_box_durations: set[int],
        gate_math_arguments: set[int],
        reserved_local_names: frozenset[str],
        exact_numeric: bool = True,
    ) -> None:
        super().__init__()
        self._selected = selected
        self._conditions = conditions
        self._compound_conditions = compound_conditions
        self._switches = switches
        self._runtime_float_inputs = runtime_float_inputs
        self._register_view_operands = register_view_operands
        self._classical_backing = classical_backing
        self._unused_legacy_indices = unused_legacy_indices
        self._unused_typed_indices = unused_typed_indices
        self._materialized_indices = materialized_indices
        self.unused_uint_declarations: dict[Parameter, _UnusedUintDeclaration] = {}
        self._active: dict[expr.Var, int | Parameter] = {}
        self._preserve_phases = preserve_phases
        self._ordered_phases = ordered_phases
        self._phase_groups = phase_groups
        self._phase_bindings = phase_bindings
        self._exact_box_durations = exact_box_durations
        self._gate_math_arguments = gate_math_arguments
        self._reserved_local_names = reserved_local_names
        self._symbolic_phase_headers: set[State] = set()
        self._pending_phases: dict[
            int,
            list[
                tuple[
                    ast.QuantumPhase,
                    float | ParameterExpression,
                    tuple[float | ParameterExpression, ...],
                    bool,
                ]
            ],
        ] = {}
        self._exact_numeric = exact_numeric
        self._last_gate_statement: ast.Statement | None = None
        self._phase_gates: set[str] = set()
        self._boxed_gates: set[str] = set()
        self._separated_scalar_control: _SeparatedScalarControl | None = None
        self._legacy_phase_gates: set[str] = set()
        self._phase_divisor_sources: dict[str, tuple[_QasmPhaseDivisorSource, ...]] = {}
        self._phase_divisor_marker = uuid4().hex
        self.phase_repaired = False
        self.numeric_phase_repaired = False
        self.compound_condition_repaired = False
        self.register_view_repaired = False
        self.duration_expression_repaired = False
        self.gate_order_repaired = False
        self.gate_binding_repaired = False
        self.gate_power_repaired = False
        self.typed_modifier_repaired = False
        self.classical_storage_repaired = False
        self.declared_standalone_variables = False

    def visit(self, node: ast.QASMNode, context: State | None = None) -> State:
        converted: State = super().visit(node, context)
        if self._preserve_phases and (
            isinstance(node, ast.Program) or node is self._last_gate_statement
        ):
            # The importer is about to attach all still-unused formal
            # parameters. The full scope is available, including late inputs.
            circuit = converted.circuit
            phase = circuit.global_phase
            if self._dummy_erases_phase(phase, converted):
                circuit.global_phase = 0.0
                circuit.data.insert(0, CircuitInstruction(GlobalPhaseGate(phase)))
                self.phase_repaired = True
        return converted

    def visit_QuantumGateDefinition(
        self, node: ast.QuantumGateDefinition, context: State
    ) -> State:
        # Finish protection before the importer's GateScope closes, so the
        # real formal-parameter bindings and their order stay with Qiskit.
        self._last_gate_statement = node.body[-1] if node.body else None
        try:
            converted: State = super().visit_QuantumGateDefinition(node, context)
            return converted
        finally:
            self._last_gate_statement = None

    def _resolve_constant_duration(
        self, node: ast.Expression, context: State
    ) -> tuple[Any, str]:
        if (
            isinstance(node, ast.DurationLiteral)
            and (wide := _wide_si_duration(node.value, node.unit.name)) is not None
        ):
            return wide, "expr"
        try:
            duration, unit = super()._resolve_constant_duration(node, context)
        except (ConversionError, ZeroDivisionError) as error:
            if isinstance(
                node, ast.BinaryExpression | ast.UnaryExpression | ast.Identifier
            ):

                def resolve_identifier(identifier: ast.Identifier) -> expr.Expr | None:
                    symbol = context.symbol_table.get(identifier.name, identifier)
                    if symbol is not None:
                        if isinstance(symbol.data, expr.Stretch):
                            return symbol.data
                        if (
                            isinstance(symbol.type, import_types.Float)
                            and symbol.type.const
                            and type(symbol.data) is float
                            and math.isfinite(symbol.data)
                        ):
                            return expr.lift(symbol.data)
                    return None

                compound = _compound_duration_node(node, resolve_identifier)
                if (
                    isinstance(compound, expr.Expr)
                    and compound.type.kind is types.Duration
                ):
                    from quport.schedule import _constant_duration_value

                    try:
                        value = _constant_duration_value(compound, validate=True)
                        if (
                            value is None
                            and isinstance(error, ZeroDivisionError)
                            and (
                                repaired := _repair_deferred_duration_scalars(compound)
                            )
                            is not None
                        ):
                            self.duration_expression_repaired = True
                            return repaired, "expr"
                    except ZeroDivisionError:
                        raise error from None
                    except (OverflowError, ValueError, RecursionError):
                        value = None
                    # A native division failure needs positive evidence of a
                    # valid exact duration. Other native diagnostics also
                    # allow deferred timing expressions such as stretches.
                    if (value is not None and value[0] >= 0) or (
                        value is None and isinstance(error, ConversionError)
                    ):
                        self.duration_expression_repaired = True
                        return compound, "expr"
            raise
        if (
            context.scope is Scope.LOCAL
            and id(node) in self._exact_box_durations
            and duration < 2**63
        ):
            # Qiskit can store numeric box durations via binary64 when it
            # packs a surrounding scope. A duration literal keeps the ticks.
            return expr.lift(Duration.dt(duration)), "expr"
        return duration, unit

    def _contains_authored_phase(self, statements: Iterable[ast.Statement]) -> bool:
        return any(
            isinstance(statement, ast.QuantumPhase)
            or (
                isinstance(statement, ast.QuantumGate)
                and statement.name.name in self._phase_gates
            )
            or (
                isinstance(statement, ast.Box)
                and self._contains_authored_phase(statement.body)
            )
            for statement in statements
        )

    def _define_gate(
        self,
        name: str,
        definition: Callable[..., Gate],
        n_parameters: int,
        n_qubits: int,
        definer: ast.QASMNode,
        context: State,
    ) -> State:
        has_phase = False
        literal_phase_source = False
        copy_control_flow = False
        if isinstance(definition, GateBuilder) and isinstance(
            definer, ast.QuantumGateDefinition
        ):
            template = definition._definition
            by_name = {parameter.name: parameter for parameter in definition._order}
            formals = tuple(argument.name for argument in definer.arguments)
            if formals != tuple(by_name) and set(formals) == by_name.keys():
                definition = GateBuilder(
                    name,
                    template,
                    tuple(by_name[formal] for formal in formals),
                )
                self.gate_order_repaired = True
            has_phase = self._contains_authored_phase(definer.body)
            literal_phase_source = all(
                not isinstance(statement, ast.QuantumPhase)
                or not statement.modifiers
                and not statement.qubits
                and finite_phase_angle(_signed_phase_literal(statement.argument))
                is not None
                for statement in definer.body
            )
            if has_phase:
                self._phase_gates.add(name)
            copy_control_flow = bool(formals) and any(
                (
                    isinstance(operation, ControlFlowOp)
                    and (
                        has_phase or any(block.parameters for block in operation.blocks)
                    )
                )
                or (
                    type(operation) is Gate
                    and operation.name in self._boxed_gates
                    and operation.is_parameterized()
                )
                for operation in (item.operation for item in template.data)
            )
            if copy_control_flow:
                self._boxed_gates.add(name)
        if self._exact_numeric and isinstance(definition, GateBuilder):
            phases = (
                _LegacyGatePhases.collect(
                    definition._definition, self._legacy_phase_gates
                )
                if any(
                    hasattr(parameter, "_symbol_expr")
                    for parameter in definition._order
                )
                else None
            )
            if (
                phases is not None
                or has_phase
                or copy_control_flow
                or definition._order
            ):
                stock_builder = definition

                def instantiate(*arguments: float | ParameterExpression) -> Gate:
                    gate, template, formals = self._bind_gate_arguments(
                        stock_builder, arguments, copy_control_flow=copy_control_flow
                    )
                    if phases is not None:
                        # Legacy CircuitData binds each formal individually.
                        # Reconstruct the grouped phases with the call values.
                        bindings = dict(
                            zip(stock_builder._order, arguments, strict=True)
                        )
                        repaired = phases.restore(gate.definition, bindings)
                        if repaired is not None:
                            gate.definition = repaired
                            self.phase_repaired = True
                    if _remember_qasm_gate_template(
                        gate,
                        template,
                        formals,
                        literal_phase_source=literal_phase_source,
                    ):
                        self.gate_binding_repaired = True
                    return gate

                definition = instantiate
                if phases is not None:
                    self._legacy_phase_gates.add(name)
        converted: State = super()._define_gate(
            name, definition, n_parameters, n_qubits, definer, context
        )
        return converted

    def _bind_gate_arguments(
        self,
        builder: GateBuilder,
        arguments: tuple[float | ParameterExpression, ...],
        *,
        copy_control_flow: bool,
    ) -> tuple[Gate, QuantumCircuit, tuple[Parameter, ...]]:
        formals = builder._order
        template = builder._definition
        if not formals or len(formals) != len(arguments):
            return builder(*arguments), template, formals

        if len(formals) > 1:
            formal_names = {parameter.name: parameter for parameter in formals}
            actual_names = {
                parameter.name: parameter
                for argument in arguments
                if isinstance(argument, ParameterExpression)
                for parameter in argument.parameters
            }
            if any(
                formal_names[name] != actual_names[name]
                for name in formal_names.keys() & actual_names.keys()
            ):
                # The SDK can substitute one formal at a time into an expression.
                # OpenQASM gate formals and call arguments occupy separate scopes.
                taken = formal_names.keys() | actual_names.keys()
                prefix = "_quport_formal_"
                while any(name.startswith(prefix) for name in taken):
                    prefix = "_" + prefix
                aliases = tuple(
                    Parameter(f"{prefix}{index}") for index in range(len(formals))
                )
                template = _assign_parameters_copy(
                    template,
                    dict(zip(formals, aliases, strict=True)),
                    copy_gate_definitions=copy_control_flow,
                )
                formals = aliases
                self.gate_binding_repaired = True

        if copy_control_flow:
            # A stock GateBuilder can share Python gates between control blocks
            # when it binds the template separately for each authored call.
            gate = Gate(builder._name, template.num_qubits, list(arguments))
            gate.definition = _assign_parameters_copy(
                template,
                dict(zip(formals, arguments, strict=True)),
                copy_gate_definitions=True,
            )
            self.gate_binding_repaired = True
            return gate, template, formals
        if template is not builder._definition:
            builder = GateBuilder(builder._name, template, formals)
        return builder(*arguments), template, formals

    @classmethod
    def _separate_gate_phases(
        cls, gate: Gate
    ) -> tuple[list[GlobalPhaseGate | _DeferredScalarPhaseGate], Gate | None]:
        if type(gate) is not Gate or gate.definition is None:
            return [], gate
        body = gate.definition
        phases: list[GlobalPhaseGate | _DeferredScalarPhaseGate] = []
        instructions = []
        for item in body.data:
            operation = item.operation
            if type(operation) in (GlobalPhaseGate, _DeferredScalarPhaseGate):
                phases.append(operation)
                continue
            if type(operation) is Gate:
                nested_phases, residual = cls._separate_gate_phases(operation)
                phases.extend(nested_phases)
                if residual is None:
                    continue
                if residual is not operation:
                    item = item.replace(operation=residual)
            instructions.append(item)
        if not phases:
            return [], gate
        if (
            not instructions
            and not isinstance(body.global_phase, ParameterExpression)
            and body.global_phase == 0
        ):
            return phases, None
        # A circuit header has different binding semantics from a zero-wire
        # gate. Retain it in the residual circuit even when it has no gates.
        residual_body = body.copy_empty_like()
        residual_body.data = instructions
        return phases, residual_body.to_gate(label=gate.label)

    @staticmethod
    def _control_gate_with_wired_phases(
        gate: Gate,
        controls: int,
        state: int,
    ) -> Gate | None:
        """Control a plain gate without unrolling its deferred wired phases."""
        cache: dict[int, tuple[Gate, Gate | None]] = {}

        def control(operation: Gate) -> Gate | None:
            if isinstance(operation, _DeferredControlledPhaseGate):
                return _DeferredControlledPhaseGate(
                    operation.params[0],
                    operation.factors,
                    controls + operation.num_qubits,
                    state | (operation.ctrl_state << controls),
                    operations=operation.operations,
                )
            if type(operation) is not Gate or operation.definition is None:
                return None
            previous = cache.get(id(operation))
            if previous is not None:
                return previous[1]

            definition = operation.definition
            instructions = list(definition.data)
            if any(not isinstance(item.operation, Gate) for item in instructions):
                return None
            children = [control(item.operation) for item in instructions]
            if all(child is None for child in children):
                cache[id(operation)] = operation, None
                return None

            body = QuantumCircuit(
                controls + definition.num_qubits, name=f"c{operation.name}"
            )
            control_wires = list(range(controls))
            phase = definition.global_phase
            if isinstance(phase, ParameterExpression) or phase:
                header = QuantumCircuit(global_phase=phase).to_gate()
                body.append(
                    header.control(controls, ctrl_state=state, annotated=False),
                    control_wires,
                )
            for item, child in zip(instructions, children, strict=True):
                if child is None:
                    child = item.operation.control(
                        controls, ctrl_state=state, annotated=False
                    )
                wires = [
                    controls + definition.find_bit(qubit).index for qubit in item.qubits
                ]
                body.append(child, [*control_wires, *wires])
            result = body.to_gate(label=operation.label)
            cache[id(operation)] = operation, result
            return result

        return control(gate)

    def _apply_gate_modifier(
        self, modifier: ast.QuantumGateModifier, gate: Gate, context: State
    ) -> Gate:
        kind = modifier.modifier
        argument = modifier.argument
        if argument is not None and _modifier_needs_proof(modifier):
            if kind is ast.GateModifierName.pow:
                argument = self._power_operand_without_casts(argument, context)
            else:
                argument = ast.IntegerLiteral(
                    self._resolve_modifier_integer(modifier, context)
                )
            modifier = replace(modifier, argument=argument)
        if (
            self._exact_numeric
            and kind is ast.GateModifierName.pow
            and modifier.argument is not None
            and isinstance(gate, Gate)
            and type(gate).power is Gate.power
        ):
            exponent = self._resolve_constant_float(modifier.argument, context)
            if isinstance(exponent, int) or (
                isfinite(exponent) and exponent == int(exponent)
            ):
                self.gate_power_repaired = True
                if exponent != -1:
                    return self._repeat_integer_power(gate, int(exponent))
                kind = ast.GateModifierName.inv
                modifier = replace(modifier, modifier=kind, argument=None)
        if not self._exact_numeric or type(gate) is not Gate:
            return super()._apply_gate_modifier(modifier, gate, context)
        previous = self._separated_scalar_control
        if previous is not None and previous.operation is not gate:
            previous = None
        if kind is ast.GateModifierName.inv and previous is not None:
            inverse: Gate = super()._apply_gate_modifier(modifier, gate, context)
            residual = (
                previous.residual.inverse() if previous.residual is not None else None
            )
            self._separated_scalar_control = _SeparatedScalarControl(
                inverse,
                tuple(phase.inverse() for phase in previous.phases),
                residual,
                previous.controls,
                previous.state,
            )
            return inverse
        if kind not in (ast.GateModifierName.ctrl, ast.GateModifierName.negctrl):
            return super()._apply_gate_modifier(modifier, gate, context)

        phases, residual = (
            self._separate_gate_phases(gate)
            if previous is None
            else (previous.phases, previous.residual)
        )
        controls = (
            1
            if modifier.argument is None
            else self._resolve_constant_int(modifier.argument, context)
        )
        if controls <= 0:
            return super()._apply_gate_modifier(modifier, gate, context)
        width = gate.num_qubits + controls
        state = (1 << controls) - 1 if kind is ast.GateModifierName.ctrl else 0
        if not phases:
            controlled_gate = self._control_gate_with_wired_phases(
                gate, controls, state
            )
            if controlled_gate is None:
                return super()._apply_gate_modifier(modifier, gate, context)
            self.phase_repaired = True
            return controlled_gate
        if previous is not None:
            # The next modifier prepends its control wires to the existing
            # ones, which therefore move to the higher bits of the state.
            state |= previous.state << controls
            controls += previous.controls

        # Qiskit can fuse zero-wire phases before their parameters are bound.
        # Condition each phase independently on the same control state.
        controlled = QuantumCircuit(width, name=f"c{gate.name}")
        control_wires = range(controls)
        open_controls = [wire for wire in control_wires if not state & (1 << wire)]
        if open_controls:
            controlled.x(open_controls)
        for phase in phases:
            if isinstance(phase, _DeferredScalarPhaseGate):
                controlled.append(
                    _DeferredControlledPhaseGate(
                        phase.params[0],
                        phase.factors,
                        controls,
                        (1 << controls) - 1,
                        operations=phase.operations,
                    ),
                    control_wires,
                )
                continue
            conditional = PhaseGate(phase.params[0])
            if controls > 2:
                # Keep the primitive gates visible to OpenQASM export. An
                # exported generic multi-controlled phase can reapply a
                # compound parameter when loading its nested definition.
                controlled.compose(
                    conditional.control(controls - 1).definition,
                    control_wires,
                    inplace=True,
                )
            else:
                controlled.append(
                    conditional if controls == 1 else conditional.control(1),
                    control_wires,
                )
        if residual is not None:
            controlled_residual = self._control_gate_with_wired_phases(
                residual, controls, (1 << controls) - 1
            )
            if controlled_residual is None:
                controlled_residual = residual.control(controls)
            definition = getattr(controlled_residual, "definition", None)
            if (
                controls > 1
                and definition is not None
                and any(type(item.operation) is MCPhaseGate for item in definition.data)
            ):
                # Controlling a residual header can generate another generic
                # phase. Export its primitive gates for the same reason.
                controlled.compose(
                    definition.decompose(gates_to_decompose="mcphase"), inplace=True
                )
            else:
                controlled.append(controlled_residual, range(controlled.num_qubits))
        if open_controls:
            controlled.x(open_controls)
        self.phase_repaired = True
        result = controlled.to_gate(label=gate.label)
        self._separated_scalar_control = _SeparatedScalarControl(
            result, tuple(phases), residual, controls, state
        )
        return result

    @staticmethod
    def _repeat_integer_power(gate: Gate, count: int) -> Gate:
        """Retain gate parameters and definitions through an integer power."""
        if count < 0:
            gate = gate.inverse()
            count = -count
        if count == 1:
            return gate
        name = f"{gate.name}_power"
        label = gate.label
        wires = range(gate.num_qubits)

        def as_gate(body: QuantumCircuit) -> Gate:
            result = Gate(
                body.name, body.num_qubits, list(body.parameters), label=label
            )
            result.definition = body
            return result

        body = QuantumCircuit(gate.num_qubits, name=name)
        level = 0
        while count:
            if count & 1:
                body.append(gate, wires, copy=False)
            count >>= 1
            if count:
                level += 1
                # Share each doubled definition instead of expanding the
                # number of source instructions in proportion to the power.
                doubled = QuantumCircuit(gate.num_qubits, name=f"{name}_{level}")
                doubled.append(gate, wires, copy=False)
                doubled.append(gate, wires, copy=False)
                gate = as_gate(doubled)
        return as_gate(body)

    def _resolve_angle(
        self, node: ast.Expression, context: State
    ) -> float | ParameterExpression:
        if id(node) in self._gate_math_arguments:
            return _ScalarPhaseResolver(context, None, self._loop_angle).angle(node)
        try:
            angle = super()._resolve_angle(node, context)
        except (ConversionError, TypeError):
            if not self._active:
                raise
        else:
            if not isinstance(angle, expr.Var) or angle not in self._active:
                return angle
        return _ScalarAngleResolver(context, None, self._loop_angle).angle(node)

    def _loop_angle(self, variable: expr.Var) -> expr.Var | Parameter:
        binding = self._active.get(variable)
        if isinstance(binding, int):
            raise _MaterializeTypedLoop(binding)
        return variable if binding is None else binding

    def visit_QuantumGate(self, node: ast.QuantumGate, context: State) -> State:
        try:
            converted: State = super().visit_QuantumGate(node, context)
            return converted
        finally:
            self._separated_scalar_control = None

    @staticmethod
    def _dummy_erases_phase(phase: float | ParameterExpression, context: State) -> bool:
        if not isinstance(phase, (int, float)) or not phase:
            return False
        for parameter in context.all_parameters - set(context.circuit.parameters):
            # A dummy reference keeps an unused parameter bindable, but
            # adding its symbolic zero can erase a tiny numeric phase.
            zero = parameter - parameter
            if phase + zero == zero:
                return True
        return False

    def _wired_phase_terms(
        self,
        node: ast.QuantumPhase,
        context: State,
        marker: _PhaseMarker | None,
        *,
        width: int,
    ) -> tuple[float | ParameterExpression | _DeferredScalarPhaseGate, ...] | None:
        if marker is not None:
            argument, operations = _deferred_binding_input(node.argument, marker)
            angle = self._resolve_scalar_phase_angle(argument, context)
            return (
                self._read_deferred_phase(
                    node, angle, context, operations, allow_bound=True
                ),
            )
        # Keep the native angle grammar for phases with explicit operands.
        ignored_turn_nodes: set[int] | None = (
            set() if _has_turn_constant(node.argument) else None
        )
        resolver = _ScalarAngleResolver(context, ignored_turn_nodes, self._loop_angle)
        try:
            angle = resolver.angle(node.argument)
        except (TypeError, ZeroDivisionError) as error:
            recovered = self._recover_phase_arithmetic(
                node,
                context,
                integer_scale_resolver=(
                    resolver.angle if isinstance(error, TypeError) else None
                ),
            )
            if recovered is None:
                raise
            deferred, offsets = recovered
            return deferred, *offsets
        removed_full_turn = False
        if context.scope is Scope.GLOBAL and ignored_turn_nodes is not None:
            reduced = _without_additive_full_turns(
                node.argument, ignored_turn_nodes, resolver.angle
            )
            if reduced is not node.argument:
                node = replace(node, argument=reduced)
                angle = resolver.angle(reduced)
                removed_full_turn = True
        addends: tuple[float | ParameterExpression, ...]
        defer_unit_scale = width >= 3 or removed_full_turn
        if isinstance(angle, ParameterExpression):
            # Bind the symbolic term separately from its numeric offsets.
            # Combining them first can erase a relative phase on binding.
            addends = self._phase_addends(node.argument, angle, context)
            if (
                not removed_full_turn
                and not node.modifiers
                and len(addends) == 1
                and not (defer_unit_scale and isinstance(angle, Parameter))
                and not isinstance(
                    node.argument, (ast.BinaryExpression, ast.UnaryExpression)
                )
            ):
                return None
        else:
            numeric = finite_phase_angle(angle)
            if numeric is None or (
                not removed_full_turn
                and not node.modifiers
                and 0 <= numeric < tau
                and not _supports_small_controlled_phase(width, numeric)
            ):
                return None
            addends = (angle,)
        has_turn = _has_turn_constant(node.argument, ignored_turn_nodes)
        named = (
            _phase_turn_fraction(
                node.argument,
                ignored_turn_nodes,
                partial(self._resolve_angle, context=context),
            )
            if has_turn and not isinstance(angle, ParameterExpression)
            else None
        )
        phases = self._modify_scalar_phase(
            node,
            addends,
            context,
            has_turn=has_turn,
            turn_multiple=named[0] if named is not None and named[1] else None,
            defer_unit_scale=defer_unit_scale,
        )
        if (
            not removed_full_turn
            and not node.modifiers
            and isinstance(angle, ParameterExpression)
            and len(phases) == 1
            and not isinstance(phases[0], _DeferredScalarPhaseGate)
        ):
            return None
        if removed_full_turn and width <= 2:
            divisor = 1 << width
            # A generic controlled gate can lose the scalar correction when
            # translating a tiny phase to RZ. Keep a representable remainder
            # in the explicit controlled-phase lowering path.
            return tuple(
                (
                    _DeferredScalarPhaseGate(phase, (1,))
                    if isinstance(phase, float)
                    and 0 < abs(phase) < 8 * ulp(1.0)
                    and (phase / divisor) * divisor == phase
                    else phase
                )
                for phase in phases
            )
        return phases

    def _restore_wired_phase(self, node: ast.QuantumPhase, context: State) -> bool:
        marker = self._phase_bindings.get(id(node))
        if marker is not None and marker.binding not in _DEFERRED_PHASE_BINDINGS:
            raise QASM3ImporterError("a wired phase binding must be deferred")
        controls = []
        scalar_modifiers = []
        width = state = 0
        for modifier in reversed(node.modifiers):
            if modifier.modifier in (
                ast.GateModifierName.ctrl,
                ast.GateModifierName.negctrl,
            ):
                count = (
                    1
                    if modifier.argument is None
                    else self._resolve_modifier_integer(modifier, context)
                )
                if count < 0:
                    if marker is not None:
                        raise QASM3ImporterError(
                            "a deferred phase requires nonnegative controls"
                        )
                    return False
                if count:
                    controls.append(modifier)
                    state <<= count
                    if modifier.modifier is ast.GateModifierName.ctrl:
                        state |= (1 << count) - 1
                    width += count
            else:
                scalar_modifiers.append(modifier)
        if marker is not None and width != len(node.qubits):
            raise QASM3ImporterError(
                "a deferred phase requires one operand per control"
            )
        if not width:
            return False

        # Inactive control states are identity, so inverse and power may
        # act on the selected scalar before its controls are added.
        scalar = replace(node, modifiers=list(reversed(scalar_modifiers)), qubits=[])
        # The SDK's wide controlled-phase decomposition can change a small
        # bound angle and introduce phases on inactive states.
        phases = self._wired_phase_terms(scalar, context, marker, width=width)
        if phases is None:
            return False
        base = QuantumCircuit(name="quport_scalar")
        gates: list[Gate] = []
        for phase in phases:
            if isinstance(phase, _DeferredScalarPhaseGate):
                gates.append(
                    _DeferredControlledPhaseGate(
                        phase.params[0],
                        phase.factors,
                        width,
                        state,
                        operations=phase.operations,
                    )
                )
            elif isinstance(phase, (int, float)) and _supports_small_controlled_phase(
                width, phase
            ):
                gates.append(
                    _DeferredControlledPhaseGate(float(phase), (1,), width, state)
                )
            else:
                base.append(GlobalPhaseGate(phase), [])
        if base.data:
            gate = base.to_gate()
            try:
                for modifier in controls:
                    gate = self._apply_gate_modifier(modifier, gate, context)
            finally:
                self._separated_scalar_control = None
            gates.append(gate)
        operands = [self._resolve_qarg(argument, context) for argument in node.qubits]
        for wires in self._broadcast_gate(operands, node):
            for gate in gates:
                context.circuit.append(gate, wires)
        self.phase_repaired = True
        return True

    def visit_QuantumPhase(self, node: ast.QuantumPhase, context: State) -> State:
        if not _is_scalar_phase(node):
            if self._exact_numeric and self._restore_wired_phase(node, context):
                return context
            return super().visit_QuantumPhase(node, context)

        # Check the ordinary argument first so evaluating its addends cannot
        # turn a previously invalid expression into a series of valid angles.
        phase_id = id(node)
        marker = self._phase_bindings.get(phase_id)
        binding = marker.binding if marker is not None else None
        argument, operations = _deferred_binding_input(node.argument, marker)
        has_turn = _has_turn_constant(node.argument)
        ignored_turn_nodes: set[int] | None = (
            set() if self._exact_numeric and has_turn else None
        )
        deferred = None
        recovered_offsets: tuple[float, ...] = ()
        try:
            angle = self._resolve_scalar_phase_angle(
                argument, context, ignored_turn_nodes=ignored_turn_nodes
            )
        except (TypeError, ZeroDivisionError) as error:
            if not self._exact_numeric or binding is not None:
                raise
            if isinstance(error, TypeError):
                recovered = self._recover_phase_arithmetic(
                    node,
                    context,
                    integer_scale_resolver=partial(
                        self._resolve_scalar_phase_angle, context=context
                    ),
                )
            else:
                recovered = self._recover_phase_arithmetic(
                    node, context, function_recovery="sdk-error"
                )
            if recovered is None:
                raise
            deferred, recovered_offsets = recovered
            angle = deferred.params[0]
        if (
            self._exact_numeric
            and binding is None
            and deferred is None
            and isinstance(angle, ParameterExpression)
        ):
            recovered = self._recover_phase_arithmetic(
                node, context, function_recovery="nonfinite-reciprocal"
            )
            if recovered is not None:
                deferred, recovered_offsets = recovered
                angle = deferred.params[0]
        if ignored_turn_nodes:
            has_turn = _has_turn_constant(node.argument, ignored_turn_nodes)
        if self._exact_numeric and deferred is None and context.scope is Scope.LOCAL:
            self._mark_phase_divisor_sources(node, context)
        ordered = phase_id in self._ordered_phases
        if binding in _DEFERRED_PHASE_BINDINGS:
            context.circuit.append(
                self._read_deferred_phase(node, angle, context, operations), []
            )
            self.phase_repaired = True
            return context
        if binding is not None:
            if node.modifiers:
                raise QASM3ImporterError(
                    "a QuPort phase binding marker cannot modify a phase"
                )
            if binding == "header":
                if ordered or context in self._symbolic_phase_headers:
                    raise QASM3ImporterError(
                        "a QuPort phase header must precede possible loop exits"
                    )
                previous_phase = context.circuit.global_phase
                if isinstance(previous_phase, ParameterExpression) or previous_phase:
                    self._append_entry_phases(context, (previous_phase,))
                context.circuit.global_phase = angle
                self._symbolic_phase_headers.add(context)
            else:
                gate = (
                    GlobalPhaseGate(angle)
                    if binding == "gate"
                    else QuantumCircuit(
                        name="quport_scalar", global_phase=angle
                    ).to_gate()
                )
                context.circuit.append(gate, [])
            self.phase_repaired = True
            return context
        if (
            self._exact_numeric
            and context.scope is Scope.GLOBAL
            and has_turn
            and deferred is None
        ):
            reduced = _without_additive_full_turns(
                argument,
                ignored_turn_nodes,
                partial(self._resolve_scalar_phase_angle, context=context),
            )
            if reduced is not argument:
                argument = reduced
                node = replace(node, argument=argument)
                angle = self._resolve_scalar_phase_angle(argument, context)
                has_turn = _has_turn_constant(argument, ignored_turn_nodes)
                self.phase_repaired = True
        turn_multiple = None
        if (
            self._exact_numeric
            and has_turn
            and isinstance(angle, (int, float))
            and (node.modifiers or abs(angle) >= tau)
        ):
            named_turn = _phase_turn_fraction(
                argument,
                ignored_turn_nodes,
                partial(self._resolve_scalar_phase_angle, context=context),
            )
            if named_turn is not None and named_turn[1]:
                turn_multiple = named_turn[0]
                if not node.modifiers:
                    angle = _reduce_named_turn(turn_multiple)
                    self.phase_repaired = True
        if (
            not self._exact_numeric
            and context.scope is Scope.LOCAL
            and not ordered
            and not node.modifiers
            and isinstance(angle, (int, float))
            and isfinite(angle)
        ):
            # Replay the original entry terms for the legacy writer's phase
            # record. The stock parser and writer can round at different points.
            context.circuit.append(GlobalPhaseGate(angle), [])
            return context
        group = self._phase_groups.get(phase_id) if self._exact_numeric else None
        # A large raw offset needs its own gate even on SDKs that preserve
        # small constants in unbound symbolic expressions.
        may_have_raw_offset = not has_turn and isinstance(angle, ParameterExpression)
        addends: tuple[float | ParameterExpression, ...]
        if deferred is not None:
            context.circuit.append(deferred, [])
            for offset in recovered_offsets:
                context.circuit.append(GlobalPhaseGate(offset), [])
            self.phase_repaired = True
            addends = ()
        elif (
            self._exact_numeric
            and context.scope is Scope.GLOBAL
            and not node.modifiers
            and isinstance(argument, ast.Identifier)
            and isinstance(angle, Parameter)
        ):
            # The circuit header wraps a negative tiny value to one full turn
            # during binding. An explicit phase retains the supplied angle.
            context.circuit.append(GlobalPhaseGate(angle), [])
            self.phase_repaired = True
            addends = ()
        else:
            addends = (
                self._phase_addends(node.argument, angle, context)
                if self._preserve_phases
                or group is not None
                or (self._exact_numeric and (node.modifiers or may_have_raw_offset))
                else (angle,)
            )
        can_defer_scale = (
            self._exact_numeric
            and isinstance(angle, ParameterExpression)
            and isinstance(node.argument, (ast.BinaryExpression, ast.UnaryExpression))
        )
        if deferred is None and (node.modifiers or can_defer_scale):
            modified = self._modify_scalar_phase(
                node,
                addends,
                context,
                has_turn=has_turn,
                turn_multiple=turn_multiple,
                defer_negative_unit_scale=True,
            )
            retained = []
            for term in modified:
                if isinstance(term, _DeferredScalarPhaseGate):
                    base = term.params[0]
                    if (
                        not term.operations
                        and term.scale in {-2, -1, 2}
                        and isinstance(base, Parameter)
                    ):
                        # Bind and compile each unscaled phase independently
                        # so the SDK keeps its sign even close to zero.
                        phase = base if term.scale > 0 else -base
                        for _ in range(abs(term.scale)):
                            context.circuit.append(GlobalPhaseGate(phase), [])
                    else:
                        context.circuit.append(term, [])
                    self.phase_repaired = True
                else:
                    retained.append(term)
            if len(retained) != len(modified):
                # These offsets shared one authored phase with the deferred
                # input. Wrapping them into the header can change their angle.
                for term in retained:
                    context.circuit.append(GlobalPhaseGate(term), [])
                addends = ()
            else:
                addends = tuple(retained)
        if group is not None:
            pending = self._pending_phases.setdefault(group, [])
            pending.append((node, angle, addends, has_turn))
            if phase_id == group:
                del self._pending_phases[group]
                grouped_addends = (term for _, _, items, _ in pending for term in items)
                raw = any(
                    _has_raw_phase(item, terms, has_turn=authored_turn)
                    for item, _, terms, authored_turn in pending
                )
                raw_group = all(not authored_turn for _, _, _, authored_turn in pending)
                if not self._set_exact_entry_phase(
                    context, grouped_addends, raw=raw, raw_group=raw_group
                ):
                    for statement, resolved, terms, _ in pending:
                        self._apply_scalar_phase(statement, context, resolved, terms)
        else:
            raw = _has_raw_phase(node, addends, has_turn=has_turn)
            if (
                not self._exact_numeric
                or ordered
                or not (raw or context in self._symbolic_phase_headers)
                or not self._set_exact_entry_phase(context, addends, raw=raw)
            ):
                self._apply_scalar_phase(
                    node, context, angle, addends, ordered=ordered, raw=raw
                )
        return context

    def _mark_phase_divisor_sources(
        self, node: ast.QuantumPhase, context: State
    ) -> None:
        sources = []
        phase_marker = self._phase_bindings.get(id(node))
        for argument in (
            node.argument,
            *(
                modifier.argument
                for modifier in node.modifiers
                if modifier.argument is not None
            ),
        ):
            usage = _PhaseQuotientUsage()
            usage.visit(argument)
            if not usage.possible_quotient:
                continue
            from quport.distributed import _qasm_phase_divisor_source

            bindings: dict[str, Parameter] = {}
            try:
                source = self._phase_source_expression(argument, context, bindings)
            except (
                ConversionError,
                CircuitError,
                ArithmeticError,
                RecursionError,
                TypeError,
                ValueError,
            ):
                source = None
            proof = _qasm_phase_divisor_source(
                source,
                bindings,
                phase_marker.binding if phase_marker is not None else None,
            )
            if proof.divisors is None or proof.divisors:
                sources.append(proof)
        if sources:
            # The converter's local scopes share the root circuit. A temporary
            # instruction follows the active builder into the correct block.
            marker = f"{self._phase_divisor_marker}_{len(self._phase_divisor_sources)}"
            self._phase_divisor_sources[marker] = tuple(sources)
            context.circuit.append(GlobalPhaseGate(0.0, label=marker), [])

    def _phase_source_expression(
        self, node: ast.Expression, context: State, bindings: dict[str, Parameter]
    ) -> python_ast.expr | None:
        if isinstance(node, ast.BinaryExpression):
            left = self._phase_source_expression(node.lhs, context, bindings)
            right = self._phase_source_expression(node.rhs, context, bindings)
            if left is None or right is None:
                return None
            if not (
                isinstance(left, python_ast.Constant)
                and isinstance(right, python_ast.Constant)
            ):
                operator = _PHASE_SOURCE_OPERATORS.get(node.op.name)
                if operator is None:
                    return None
                if (
                    node.op.name == "**"
                    and isinstance(right, python_ast.Constant)
                    and type(right.value) is int
                    and right.value < 0
                ):
                    right = python_ast.UnaryOp(
                        op=python_ast.USub(), operand=python_ast.Constant(-right.value)
                    )
                return python_ast.BinOp(left=left, op=operator(), right=right)
        elif isinstance(node, ast.UnaryExpression):
            term = self._phase_source_expression(node.expression, context, bindings)
            if term is None:
                return None
            if not isinstance(term, python_ast.Constant):
                if node.op.name != "-":
                    return None
                return python_ast.UnaryOp(op=python_ast.USub(), operand=term)
        elif isinstance(node, (ast.Cast, ast.FunctionCall)):
            arguments = (
                (node.argument,) if isinstance(node, ast.Cast) else node.arguments
            )
            if not all(
                isinstance(
                    self._phase_source_expression(argument, context, bindings),
                    python_ast.Constant,
                )
                for argument in arguments
            ):
                return None
        elif not isinstance(
            node, (ast.Identifier, ast.IntegerLiteral, ast.FloatLiteral)
        ):
            return None

        # Evaluate only leaves and syntax-proven numeric subtrees. OpenQASM
        # integer division is distinct from the exact symbolic proof grammar.
        value = self._resolve_scalar_phase_angle(node, context)
        if isinstance(value, Parameter):
            identifier = f"p{value.uuid.hex}"
            bindings[identifier] = value
            return python_ast.Name(id=identifier, ctx=python_ast.Load())
        if isinstance(value, (int, float)) and isfinite(value):
            return python_ast.Constant(value=value)
        return None

    def remember_phase_divisor_sources(self, circuit: QuantumCircuit) -> bool:
        if not self._phase_divisor_sources:
            return False
        from quport.distributed import _remember_qasm_phase_divisor_sources

        _remember_qasm_phase_divisor_sources(circuit, self._phase_divisor_sources)
        return True

    def _set_exact_entry_phase(
        self,
        context: State,
        addends: Iterable[float | ParameterExpression],
        *,
        raw: bool,
        raw_group: bool = False,
    ) -> bool:
        """Preserve independent bindings and numeric phase corrections."""
        circuit = context.circuit
        tagged_header = context in self._symbolic_phase_headers
        header = circuit.global_phase
        terms = list(addends) if tagged_header else [header, *addends]
        symbolic = [term for term in terms if isinstance(term, ParameterExpression)]
        numeric = []
        for term in terms:
            if isinstance(term, (int, float)) and term:
                angle = finite_phase_angle(term)
                if angle is None:
                    return False
                numeric.append(angle)
        # Binding the sum can erase an independently applied phase, even
        # when the sum still has parameters or later terms cancel its head.
        separate_symbolic = symbolic if tagged_header or len(symbolic) > 1 else []
        symbolic_phase = symbolic[0] if len(symbolic) == 1 else 0.0
        if tagged_header:
            symbolic_phase = header
        total = sum(map(Fraction, numeric), Fraction())
        raw = raw or (raw_group and abs(total) >= tau)
        if not separate_symbolic and not (
            numeric and (raw or symbolic or tagged_header)
        ):
            return False
        if raw:
            # A rounded full turn cannot accurately range-reduce a raw angle.
            corrections = split_raw_phase(total)
        else:
            phase, residuals = split_numeric_phase(total)
            corrections = (phase, *residuals) if phase else residuals
        circuit.global_phase = symbolic_phase
        self._append_entry_phases(context, (*separate_symbolic, *corrections))
        if context.scope is Scope.LOCAL and numeric:
            self.numeric_phase_repaired = True
        self.phase_repaired = True
        return True

    def _apply_scalar_phase(
        self,
        node: ast.QuantumPhase,
        context: State,
        angle: float | ParameterExpression,
        addends: tuple[float | ParameterExpression, ...],
        *,
        ordered: bool = False,
        raw: bool = False,
    ) -> None:
        if not addends:
            return
        circuit = context.circuit
        if (
            ordered
            and self._exact_numeric
            and (node.modifiers or raw)
            and len(addends) > 1
        ):
            # Preserve corrections to a powered phase and raw offsets at the
            # same point after the possible exit.
            self._append_entry_phases(context, addends)
            self.phase_repaired = True
            return
        phase = 0.0 if ordered else circuit.global_phase
        residuals: list[float] = []
        numeric_repair = False
        for addend in addends:
            if (
                self._exact_numeric
                and not ordered
                and isinstance(phase, (int, float))
                and isinstance(addend, (int, float))
                and isfinite(phase)
                and isfinite(addend)
            ):
                # Stock import wraps each numeric operand separately, then
                # rounds its sum into one global phase. Either step can erase
                # an offset that matters once later statements cancel the head.
                stock = (phase + addend % tau) % tau
                phase, corrections = split_numeric_phase(
                    Fraction(phase) + Fraction(addend)
                )
                residuals.extend(corrections)
                numeric_repair = phase != stock
                if context.scope is Scope.LOCAL and (corrections or numeric_repair):
                    self.numeric_phase_repaired = True
                continue
            if isinstance(addend, (int, float)) and addend % tau == tau:
                # Wrapping a tiny negative angle to an unsigned phase can
                # round it to one full turn, which Qiskit then discards.
                residuals.append(addend)
                continue
            combined = phase + addend
            if isinstance(phase, ParameterExpression) and isinstance(
                addend, (int, float)
            ):
                if addend and combined == phase:
                    residuals.append(addend)
                    continue
            elif isinstance(addend, ParameterExpression) and isinstance(
                phase, (int, float)
            ):
                if phase and combined == addend:
                    residuals.append(phase)
            phase = combined
        if ordered:
            # A block's global phase applies at entry. These statements may be
            # skipped by an earlier exit, so append them to the active block.
            for addend in (
                addends if residuals else (phase if node.modifiers else angle,)
            ):
                circuit.append(GlobalPhaseGate(addend), [])
            self.phase_repaired = True
            return
        if context.scope is Scope.LOCAL and isinstance(phase, (int, float)):
            # The loss occurs at builder exit. Preserve the phase here so its
            # effect is still present if a later statement exits the loop.
            if self._dummy_erases_phase(phase, context):
                residuals.append(phase)
                phase = 0.0
            elif self._dummy_erases_phase(wrapped := phase % tau, context):
                # The stock importer normalizes numeric angles before it
                # attaches the dummy parameter.
                residuals.append(wrapped)
                phase = 0.0
        if not residuals and not numeric_repair and not node.modifiers:
            # The argument has already been resolved at its source statement.
            # Match the ordinary converter's unsigned wrapping of scalars.
            circuit.global_phase += QuantumCircuit(global_phase=angle).global_phase
            return

        circuit.global_phase = phase
        self._append_entry_phases(context, residuals)
        self.phase_repaired = True

    @staticmethod
    def _append_entry_phases(
        context: State, residuals: Iterable[float | ParameterExpression]
    ) -> None:
        circuit = context.circuit
        if context.scope is Scope.LOCAL:
            # QuantumCircuit.append targets the active builder. Updating data
            # directly instead would attach these phases to the program root.
            for residual in residuals:
                circuit.append(GlobalPhaseGate(residual), [])
        else:
            for residual in residuals:
                circuit.data.insert(0, CircuitInstruction(GlobalPhaseGate(residual)))

    def _scalar_phase_integer_factors(
        self,
        node: ast.Expression,
        resolve_angle: Callable[[ast.Expression], float | ParameterExpression],
        *,
        skip_additive_offsets: bool = False,
    ) -> tuple[Parameter, tuple[int, ...]] | None:
        """Recognize a single input scaled by integer-valued constants."""
        if isinstance(node, ast.Identifier):
            value = resolve_angle(node)
            return (value, ()) if isinstance(value, Parameter) else None
        if isinstance(node, ast.UnaryExpression) and node.op.name == "-":
            inner = self._scalar_phase_integer_factors(
                node.expression,
                resolve_angle,
                skip_additive_offsets=skip_additive_offsets,
            )
            if inner is not None:
                parameter, factors = inner
                return parameter, (*factors, -1)
        if (
            skip_additive_offsets
            and isinstance(node, ast.BinaryExpression)
            and node.op.name in ("+", "-")
        ):
            # Only skip terms already detached by _phase_addends. Offsets
            # inside a multiplication must stay part of the expression.
            if isinstance(resolve_angle(node.lhs), (int, float)):
                inner = self._scalar_phase_integer_factors(
                    node.rhs, resolve_angle, skip_additive_offsets=True
                )
                if inner is not None and node.op.name == "-":
                    parameter, factors = inner
                    return parameter, (*factors, -1)
                return inner
            if isinstance(resolve_angle(node.rhs), (int, float)):
                return self._scalar_phase_integer_factors(
                    node.lhs, resolve_angle, skip_additive_offsets=True
                )
        if isinstance(node, ast.BinaryExpression) and node.op.name == "*":
            inner = self._scalar_phase_integer_factors(node.lhs, resolve_angle)
            constant = node.rhs
            if inner is None:
                inner = self._scalar_phase_integer_factors(node.rhs, resolve_angle)
                constant = node.lhs
            if inner is not None:
                value = resolve_angle(constant)
                if (
                    isinstance(value, (int, float))
                    and isfinite(value)
                    and value == int(value)
                ):
                    parameter, factors = inner
                    return parameter, (*factors, int(value))
        if isinstance(node, ast.BinaryExpression) and node.op.name == "/":
            divisor = _signed_phase_literal(node.rhs)
            if divisor in {-1, 1}:
                inner = self._scalar_phase_integer_factors(node.lhs, resolve_angle)
                if inner is not None:
                    parameter, factors = inner
                    return parameter, (*factors, int(divisor))
        return None

    def _direct_phase_operations(
        self,
        node: ast.Expression,
        context: State,
        *,
        skip_additive_offsets: bool,
    ) -> tuple[Parameter, tuple[_DeferredPhaseOperation, ...]] | None:
        """Recover ordered binary64 operations on a single angle parameter."""
        sign = 1
        while True:
            if isinstance(node, ast.UnaryExpression) and node.op.name == "-":
                sign, node = -sign, node.expression
            elif (
                skip_additive_offsets
                and isinstance(node, ast.BinaryExpression)
                and node.op.name in {"+", "-"}
            ):
                if isinstance(
                    self._resolve_scalar_phase_angle(node.rhs, context), (int, float)
                ):
                    node = node.lhs
                elif isinstance(
                    self._resolve_scalar_phase_angle(node.lhs, context), (int, float)
                ):
                    if node.op.name == "-":
                        sign = -sign
                    node = node.rhs
                else:
                    return None
            else:
                break

        operations: list[_DeferredPhaseOperation] = []
        while not isinstance(node, ast.Identifier):
            if isinstance(node, ast.UnaryExpression) and node.op.name == "-":
                sign, node = -sign, node.expression
                continue
            link = _literal_phase_operation(node)
            if link is None:
                return None
            node, operation = link
            operations.append(operation)
        if not operations or all(
            isinstance(operation, _DeferredPhaseProduct)
            and operation.multiplier.is_integer()
            for operation in operations
        ):
            # Multiplication by integer constants uses the exact scale path.
            return None
        first = operations[-1]
        if (
            len(operations) == 1
            and isinstance(first, _DeferredPhaseDivision)
            and abs(first.divisor) == 1
        ):
            return None
        parameter = self._resolve_scalar_phase_angle(node, context)
        if not isinstance(parameter, Parameter):
            return None
        if sign < 0:
            # Negation commutes with each finite multiplication and division.
            operations[-1] = (
                replace(first, divisor=-first.divisor)
                if isinstance(first, _DeferredPhaseDivision)
                else replace(first, multiplier=-first.multiplier)
            )
        return parameter, tuple(reversed(operations))

    def _recover_phase_arithmetic(
        self,
        node: ast.QuantumPhase,
        context: State,
        *,
        function_recovery: Literal["sdk-error", "nonfinite-reciprocal"] | None = None,
        integer_scale_resolver: (
            Callable[[ast.Expression], float | ParameterExpression] | None
        ) = None,
    ) -> tuple[_DeferredScalarPhaseGate, tuple[float, ...]] | None:
        """Recover literal phase arithmetic the SDK cannot represent symbolically."""

        def numeric_offset(expression: ast.Expression) -> int | float | None:
            # Only evaluate constant arithmetic. Checking the symbolic
            # quotient again would reintroduce the SDK's division error.
            if not _is_literal_phase_arithmetic(expression):
                return None
            try:
                value = self._resolve_scalar_phase_angle(expression, context)
            except (ArithmeticError, ConversionError):
                return None
            if (
                isinstance(value, (int, float))
                and finite_phase_angle(value) is not None
            ):
                return value
            return None

        argument = node.argument
        leading: list[int | float] = []
        trailing: list[int | float] = []
        sign = 1
        while True:
            if isinstance(argument, ast.UnaryExpression) and argument.op.name == "-":
                sign, argument = -sign, argument.expression
                continue
            if not isinstance(
                argument, ast.BinaryExpression
            ) or argument.op.name not in {
                "+",
                "-",
            }:
                break
            subtract = argument.op.name == "-"
            right = numeric_offset(argument.rhs)
            if right is not None:
                trailing.append((-sign if subtract else sign) * right)
                argument = argument.lhs
            elif (left := numeric_offset(argument.lhs)) is not None:
                leading.append(sign * left)
                if subtract:
                    sign = -sign
                argument = argument.rhs
            else:
                return None
        offsets = [*leading, *reversed(trailing)]
        function = (
            _deferred_phase_quotient(argument, allow_sqrt=True)
            if function_recovery is not None and isinstance(argument, ast.FunctionCall)
            else None
        )
        if not offsets and function is None:
            # Preserve the established factors of a signed standalone term.
            argument, sign = node.argument, 1
        direct: tuple[Parameter, tuple[_DeferredPhaseOperation, ...]] | None
        input_factors: tuple[int, ...] = ()
        if integer_scale_resolver is not None:
            integer_scale = self._scalar_phase_integer_factors(
                argument, integer_scale_resolver
            )
            if integer_scale is not None and any(
                abs(factor) > 2**53 for factor in integer_scale[1]
            ):
                parameter, input_factors = integer_scale
                direct = parameter, ()
            else:
                # Even an integer that fits exactly in binary64 can exceed
                # the SDK's symbolic integer range. Keep it at its authored
                # position in a chain with a rounded multiplication or divide.
                direct = self._direct_phase_operations(
                    argument, context, skip_additive_offsets=False
                )
                if direct is None or not any(
                    isinstance(step, _DeferredPhaseProduct)
                    and step.multiplier.is_integer()
                    and abs(step.multiplier) > 2**53
                    for step in direct[1]
                ):
                    return None
        elif function is not None:
            operand, division = function
            if function_recovery == "nonfinite-reciprocal" and isfinite(
                1.0 / division.divisor
            ):
                return None
            if isinstance(operand, ast.UnaryExpression) and operand.op.name == "-":
                operand = operand.expression
                division = replace(division, divisor=-division.divisor)
            if not isinstance(operand, ast.Identifier):
                return None
            parameter = self._resolve_scalar_phase_angle(operand, context)
            if not isinstance(parameter, Parameter):
                return None
            direct = parameter, (division,)
        elif function_recovery == "nonfinite-reciprocal":
            return None
        else:
            direct = self._direct_phase_operations(
                argument, context, skip_additive_offsets=False
            )
        if direct is None:
            return None
        base, operations = direct
        if integer_scale_resolver is None and not any(
            isinstance(step, _DeferredPhaseDivision) for step in operations
        ):
            return None
        powers = self._scalar_phase_powers(node, context)
        if any(
            not isinstance(exponent, (int, float)) or exponent != int(exponent)
            for _, exponent in powers
        ):
            return None
        factors = tuple(int(exponent) for _, exponent in powers)
        scale = math.prod(factors)
        symbolic_factors = (*input_factors, *factors) or (1,)
        if sign < 0:
            symbolic_factors = (-1, *symbolic_factors)
        deferred = _DeferredScalarPhaseGate(
            base, symbolic_factors, operations=operations
        )
        # On earlier SDKs these top-level offsets are separate phases. Apply
        # the same exact power to each term without re-evaluating the quotient.
        corrections = tuple(
            correction
            for offset in offsets
            for correction in _represent_exact_phase(
                Fraction(offset) * scale, has_turn=False
            )
        )
        return deferred, corrections

    def _portable_deferred_phase_base(
        self,
        node: ast.Expression,
        context: State,
        angle: ParameterExpression,
        *,
        overflowing_scale: bool,
    ) -> tuple[ParameterExpression, _DeferredPhaseDivision | None] | None:
        """Preserve an attenuated input or unary function before outer scaling."""
        name = None
        if isinstance(node, ast.FunctionCall):
            name = _PHASE_FUNCTION_ALIASES.get(node.name.name, node.name.name)
            if name not in _ORDERED_PHASE_FUNCTIONS or len(node.arguments) != 1:
                return None
            node = node.arguments[0]
            if isinstance(node, ast.Identifier):
                return (
                    (angle, None)
                    if isinstance(
                        self._resolve_scalar_phase_angle(node, context), Parameter
                    )
                    else None
                )
        attenuation: tuple[ast.Expression, int | float] | None = _phase_binary_divisor(
            node
        )
        ordered_division = name == "sqrt" or overflowing_scale
        if attenuation is None:
            attenuation = _literal_phase_quotient(node)
            ordered_division = True
        if attenuation is None:
            return None
        input_node, divisor = attenuation
        if isinstance(input_node, ast.UnaryExpression) and input_node.op.name == "-":
            input_node, divisor = input_node.expression, -divisor
        if not isinstance(input_node, ast.Identifier):
            return None
        # An integer denominator must still select real division on reload.
        value, kind = _ScalarAngleResolver(context, None, self._loop_angle).visit(
            input_node
        )
        if not isinstance(value, Parameter) or not isinstance(kind, import_types.Float):
            return None
        base: ParameterExpression = value
        if ordered_division:
            if divisor < 0:
                base = -base
            return base, _DeferredPhaseDivision(abs(divisor), name)
        # Normalize odd and even functions before the SDK can rewrite the
        # signed argument differently across versions.
        negate = divisor < 0 and name in _ODD_DEFERRED_PHASE_FUNCTIONS
        if divisor < 0 and not negate and name != "cos":
            base = -base
        divisor = abs(divisor)
        # Binary64 multiplication by the reciprocal has the same rounding as
        # division by this power of two. Keep the integer division in the SDK's
        # symbolic expression so it cannot discard a real factor on binding.
        result = base / divisor
        if name is not None:
            result = getattr(result, name)()
        return (-result if negate else result), None

    def _scalar_phase_powers(
        self, node: ast.QuantumPhase, context: State
    ) -> list[tuple[ast.QuantumGateModifier, float | ParameterExpression]]:
        """Read the scalar modifiers from the gate outwards."""
        powers: list[tuple[ast.QuantumGateModifier, float | ParameterExpression]] = []
        for modifier in reversed(node.modifiers):
            if modifier.modifier is ast.GateModifierName.inv:
                powers.append((modifier, -1))
                continue
            if modifier.modifier in (
                ast.GateModifierName.ctrl,
                ast.GateModifierName.negctrl,
            ):
                controls = (
                    1
                    if modifier.argument is None
                    else self._resolve_modifier_integer(modifier, context)
                )
                if controls != 0:
                    raise QASM3ImporterError(
                        "a controlled phase requires qubit operands"
                    )
                continue
            if modifier.argument is None:
                raise_from_node(modifier, "'pow' requires exactly one argument")
            exponent = (
                self._resolve_cast_power(modifier.argument, context)
                if _has_explicit_cast(modifier.argument)
                else self._resolve_angle(modifier.argument, context)
            )
            if isinstance(exponent, ParameterExpression) and not exponent.parameters:
                exponent = float(exponent)
            # Integers have no nonfinite values and may exceed the float range.
            if isinstance(exponent, float) and not isfinite(exponent):
                raise_from_node(modifier, "'pow' requires a finite exponent")
            powers.append((modifier, exponent))
        return powers

    def _read_deferred_phase(
        self,
        node: ast.QuantumPhase,
        angle: float | ParameterExpression,
        context: State,
        operations: tuple[_DeferredPhaseOperation, ...],
        *,
        allow_bound: bool = False,
    ) -> _DeferredScalarPhaseGate:
        powers = self._scalar_phase_powers(node, context)
        unbound = isinstance(angle, ParameterExpression) and bool(angle.parameters)
        if (
            not (unbound or (allow_bound and finite_phase_angle(angle) is not None))
            or not powers
            or any(
                not isinstance(exponent, (int, float)) or exponent != int(exponent)
                for _, exponent in powers
            )
        ):
            kind = "a finite" if allow_bound else "an unbound"
            raise QASM3ImporterError(
                f"a deferred phase binding requires {kind} angle and integer powers"
            )
        return _DeferredScalarPhaseGate(
            angle,
            tuple(int(exponent) for _, exponent in powers),
            operations=operations,
        )

    def _modify_scalar_phase(
        self,
        node: ast.QuantumPhase,
        addends: tuple[float | ParameterExpression, ...],
        context: State,
        *,
        has_turn: bool,
        turn_multiple: Fraction | None,
        defer_unit_scale: bool = False,
        defer_negative_unit_scale: bool = False,
    ) -> tuple[float | ParameterExpression | _DeferredScalarPhaseGate, ...]:
        powers = self._scalar_phase_powers(node, context)
        integer_powers = all(
            isinstance(exponent, (int, float)) and exponent == int(exponent)
            for _, exponent in powers
        )
        if turn_multiple is not None and integer_powers:
            scale = math.prod(int(exponent) for _, exponent in powers)
            return (_reduce_named_turn(turn_multiple * scale),)
        # An inner principal reduction needs enough precision for the
        # powers that follow it.
        amplification = math.prod(
            (
                max(Fraction(1), abs(Fraction(exponent)))
                for _, exponent in powers
                if isinstance(exponent, (int, float))
            ),
            start=Fraction(1),
        )
        deferred: list[_DeferredScalarPhaseGate] = []
        terms: tuple[float | Fraction | ParameterExpression, ...] = addends
        if (
            self._exact_numeric
            and any(
                isinstance(term, ParameterExpression) and term.parameters
                for term in terms
            )
            and integer_powers
        ):
            factors = tuple(int(exponent) for _, exponent in powers)
            overflows = any(
                abs(scale) > float_info.max
                for scale in accumulate(factors, operator.mul)
            )
            limit = 1 << float_info.mant_dig
            loses_small_inputs = _symbolic_phase_scale_loses_small_inputs()
            ordinary = []
            for term in addends:
                factored: tuple[ParameterExpression, tuple[int, ...]] | None = None
                division = None
                if isinstance(term, ParameterExpression) and term.parameters:
                    direct = self._direct_phase_operations(
                        node.argument,
                        context,
                        skip_additive_offsets=len(addends) > 1,
                    )
                    if direct is not None:
                        base, operations = direct
                        deferred.append(
                            _DeferredScalarPhaseGate(
                                base, factors or (1,), operations=operations
                            )
                        )
                        continue
                if isinstance(term, Parameter):
                    factored = term, ()
                elif isinstance(term, ParameterExpression) and term.parameters:
                    factored = self._scalar_phase_integer_factors(
                        node.argument,
                        partial(self._resolve_scalar_phase_angle, context=context),
                        skip_additive_offsets=len(addends) > 1,
                    )
                    if (
                        factored is None
                        and len(addends) == 1
                        and context.scope is not Scope.GATE
                    ):
                        portable = self._portable_deferred_phase_base(
                            node.argument,
                            context,
                            term,
                            overflowing_scale=overflows,
                        )
                        if portable is not None:
                            base, division = portable
                            # Ordered division evaluates a finite input without
                            # ever binding the overflowing scale.
                            if not overflows or division is not None:
                                factored = base, ()
                    if factored is None and overflows:
                        raise QASM3ImporterError(
                            "an overflowing scalar phase scale requires an unscaled input parameter"
                        )
                if factored is not None:
                    base, initial_factors = factored
                    combined = (*initial_factors, *factors)
                    scale = math.prod(combined)
                    magnitude = abs(scale)
                    # Keep large integer prefixes out of the SDK's floating
                    # symbolic evaluator, which can erase small inputs even
                    # when the coefficient is still a finite float.
                    if any(
                        abs(scale) > limit
                        for scale in accumulate(combined, operator.mul)
                    ) or (
                        isinstance(base, Parameter)
                        and division is None
                        and (
                            magnitude == 2
                            or (loses_small_inputs and magnitude > 1)
                            or (defer_unit_scale and magnitude == 1)
                            or (defer_negative_unit_scale and scale == -1)
                        )
                    ):
                        deferred.append(
                            _DeferredScalarPhaseGate(
                                base, combined or (1,), division=division
                            )
                        )
                        continue
                ordinary.append(term)
            terms = tuple(ordinary)
        if turn_multiple is not None:
            # Recover exact authored turn fractions before a principal
            # reduction. Rounding pi/11 before multiplying by 11 can move
            # a half turn to the opposite side of that branch cut.
            terms = (turn_multiple * Fraction(pi),)
        for modifier, exponent in powers:
            if modifier.modifier is ast.GateModifierName.inv:
                terms = tuple(-term for term in terms)
                continue
            if isinstance(exponent, (int, float)) and exponent == int(exponent):
                # Integer powers preserve angle addition for any binding.
                terms = tuple(
                    (
                        Fraction(term) * int(exponent)
                        if self._exact_numeric
                        and not isinstance(term, ParameterExpression)
                        else term * exponent
                    )
                    for term in terms
                )
                continue
            # General powers act on the principal angle of the scalar
            # unitary. A symbolic base can cross that branch cut when bound.
            if any(
                isinstance(term, ParameterExpression) and term.parameters
                for term in terms
            ):
                raise_from_node(
                    modifier,
                    "nonconstant or fractional power of a symbolic phase is unsupported",
                )
            angles = tuple(
                term if isinstance(term, Fraction) else float(term) for term in terms
            )
            if any(
                isinstance(angle, float) and not isfinite(angle) for angle in angles
            ):
                raise_from_node(modifier, "'pow' requires a finite scalar angle")
            exact = sum(
                (
                    angle if isinstance(angle, Fraction) else Fraction(angle)
                    for angle in angles
                ),
                Fraction(),
            )
            if self._exact_numeric:
                principal = _principal_scalar_phase(
                    exact, has_turn=has_turn, amplification=amplification
                )
                terms = (
                    (
                        Fraction(exponent) * principal
                        if isinstance(exponent, (int, float))
                        else exponent * float(principal)
                    ),
                )
                continue

            # Replay the previous floating-point calculation for old manifests.
            if has_turn:
                angle = remainder(sum(angles), tau)
                rounded = pi if angle == -pi else angle
            else:
                # A binary approximation to a full turn can give the wrong
                # branch for raw angles. Use the phase of the actual unitary.
                scalar = math.prod(
                    (cmath.rect(1, term) for term in split_raw_phase(exact)),
                    start=1 + 0j,
                )
                rounded = cmath.phase(scalar)
            terms = (exponent * rounded,)
        result: list[float | ParameterExpression | _DeferredScalarPhaseGate] = list(
            deferred
        )
        for term in terms:
            if isinstance(term, Fraction):
                result.extend(_represent_exact_phase(term, has_turn=has_turn))
            else:
                result.append(term)
        return tuple(result)

    def _resolve_scalar_phase_angle(
        self,
        node: ast.Expression,
        context: State,
        *,
        ignored_turn_nodes: set[int] | None = None,
    ) -> float | ParameterExpression:
        try:
            if ignored_turn_nodes is None:
                return self._resolve_angle(node, context)
            return _ScalarAngleResolver(
                context, ignored_turn_nodes, self._loop_angle
            ).angle(node)
        except ConversionError:
            if ignored_turn_nodes is not None:
                ignored_turn_nodes.clear()
            angle = _ScalarPhaseResolver(
                context, ignored_turn_nodes, self._loop_angle
            ).angle(node)
            self.phase_repaired = True
            return angle

    def _phase_addends(
        self,
        node: ast.Expression,
        angle: float | ParameterExpression,
        context: State,
    ) -> tuple[float | ParameterExpression, ...]:
        offsets: list[float] = []

        def symbolic_part(
            expression: ast.Expression,
            value: float | ParameterExpression,
            sign: int,
        ) -> ParameterExpression | None:
            if not isinstance(value, ParameterExpression):
                # Keep the original evaluation of a purely numeric subtree.
                offsets.append(value if sign == 1 else -value)
                return None
            if (
                self._exact_numeric
                and isinstance(expression, ast.UnaryExpression)
                and expression.op.name == "-"
            ):
                before = len(offsets)
                term = symbolic_part(
                    expression.expression,
                    self._resolve_scalar_phase_angle(expression.expression, context),
                    -sign,
                )
                if before == len(offsets):
                    return value
                return -term if term is not None else None
            if not isinstance(
                expression, ast.BinaryExpression
            ) or expression.op.name not in {
                "+",
                "-",
            }:
                return value
            before = len(offsets)
            subtract = expression.op.name == "-"
            left = symbolic_part(
                expression.lhs,
                self._resolve_scalar_phase_angle(expression.lhs, context),
                sign,
            )
            right = symbolic_part(
                expression.rhs,
                self._resolve_scalar_phase_angle(expression.rhs, context),
                -sign if subtract else sign,
            )
            if before == len(offsets):
                # Keep this symbolic grouping through later binding and powers.
                return value
            if left is None:
                return -right if subtract and right is not None else right
            if right is None:
                return left
            return left - right if subtract else left + right

        symbolic = symbolic_part(node, angle, 1)
        return tuple(offsets) if symbolic is None else (symbolic, *offsets)

    def _resolve_generic(
        self, node: ast.Expression, context: State, strict: bool
    ) -> tuple[Any, import_types.Type]:
        if id(node) in self._register_view_operands:
            resolver = self._register_view_resolver(context, strict)
            value, value_type = resolver.resolve(node)
            self.register_view_repaired |= resolver.repaired
        else:
            value, value_type = super()._resolve_generic(node, context, strict)
        if isinstance(value, float) and not isfinite(value):
            raise QASM3ImporterError("an OpenQASM numeric value must be finite")
        return value, value_type

    def _register_view_resolver(
        self, context: State, strict: bool
    ) -> _RegisterViewResolver:
        return _RegisterViewResolver(
            context,
            strict,
            integer_constant=partial(
                self._resolve_constant_integer_expression,
                context=context,
                index_proof_bits=_WIRE_INDEX_PROOF_BITS,
            ),
        )

    def _resolve_qarg(
        self, node: ast.Expression, context: State, *, allow_empty: bool = False
    ) -> Qubit | QuantumRegister | list[Qubit]:
        qubits: Qubit | QuantumRegister | list[Qubit] = super()._resolve_qarg(
            node, context
        )
        if not allow_empty and not isinstance(qubits, Qubit) and not qubits:
            raise QASM3ImporterError(
                "a quantum operand view must select at least one wire"
            )
        return qubits

    def _power_operand_without_casts(
        self, node: ast.Expression, context: State
    ) -> ast.Expression:
        if not _has_explicit_cast(node):
            return node
        value = self._resolve_cast_power(node, context)
        return (
            ast.IntegerLiteral(value)
            if isinstance(value, int)
            else ast.FloatLiteral(value)
        )

    def _resolve_cast_power(self, node: ast.Expression, context: State) -> int | float:
        """Evaluate a typed constant used as a gate or scalar phase exponent."""
        if isinstance(node, ast.Cast) and isinstance(node.type, ast.FloatType):
            size = node.type.size
            if size is not None and self._resolve_constant_int(size, context) != 64:
                raise_from_node(node, "a floating-point power cast must use 64 bits")
            operand = node.argument
            value = float(
                self._resolve_cast_power(operand, context)
                if _has_explicit_cast(operand)
                else self._resolve_constant_float(operand, context)
            )
        else:
            try:
                value, _ = self._resolve_constant_integer_expression(node, context)
            except (ConversionError, TypeError):
                # A cast can make the surrounding operation real arithmetic.
                # Keep any wholly integer subtree under its original width rules.
                if isinstance(node, ast.BinaryExpression):
                    lhs = self._power_operand_without_casts(node.lhs, context)
                    rhs = self._power_operand_without_casts(node.rhs, context)
                    if not isinstance(lhs, ast.FloatLiteral) and not isinstance(
                        rhs, ast.FloatLiteral
                    ):
                        raise
                    node = replace(node, lhs=lhs, rhs=rhs)
                elif isinstance(node, ast.UnaryExpression):
                    operand = self._power_operand_without_casts(
                        node.expression, context
                    )
                    if not isinstance(operand, ast.FloatLiteral):
                        raise
                    node = replace(node, expression=operand)
                else:
                    raise
                value = self._resolve_constant_float(node, context)
        if isinstance(value, float) and not isfinite(value):
            raise_from_node(node, "'pow' requires a finite exponent")
        self.typed_modifier_repaired = True
        return value

    def _resolve_modifier_integer(
        self, modifier: ast.QuantumGateModifier, context: State
    ) -> int:
        node = modifier.argument
        assert node is not None
        if not _needs_integer_proof(node):
            native_value: int = self._resolve_constant_int(node, context)
            return native_value
        value, _ = self._resolve_constant_integer_expression(node, context)
        if value <= 0 and modifier.modifier in (
            ast.GateModifierName.ctrl,
            ast.GateModifierName.negctrl,
        ):
            raise_from_node(node, "a control count must be positive")
        self.typed_modifier_repaired = True
        return value

    def _resolve_constant_integer_expression(
        self, node: ast.Expression, context: State, *, index_proof_bits: int = 0
    ) -> tuple[int, import_types.Int | import_types.Uint]:
        if not _has_explicit_cast(node):
            return self._resolve_integer_constant(node, context)
        if isinstance(node, ast.Cast):
            try:
                return self._resolve_integer_constant(
                    node, context, index_proof_bits=index_proof_bits
                )
            except ConversionError:
                pass
        elif isinstance(node, (ast.BinaryExpression, ast.UnaryExpression)):
            signed = self._resolve_signed_constant_arithmetic(
                node, context, index_proof_bits=index_proof_bits
            )
            if signed is not None:
                return signed
        value = self._resolve_operand(node, context)
        if isinstance(value, expr.Expr) and isinstance(value.type, types.Uint):
            constant = _constant_index_value(value, index_proof_bits)
            if constant is not None:
                return constant, import_types.Uint(const=True, size=value.type.width)
        raise ConversionError("required a constant integer", node)

    def _resolve_signed_constant_arithmetic(
        self, node: ast.Expression, context: State, *, index_proof_bits: int
    ) -> tuple[int, import_types.Int] | None:
        if _sized_signed_cast(node) is not None:
            try:
                value, dtype = self._resolve_integer_constant(
                    node, context, index_proof_bits=index_proof_bits
                )
            except ConversionError:
                return None
            assert isinstance(dtype, import_types.Int)
            return value, dtype
        if isinstance(node, ast.UnaryExpression) and node.op.name == "-":
            operand = self._resolve_signed_constant_arithmetic(
                node.expression, context, index_proof_bits=index_proof_bits
            )
            if operand is None:
                return None
            value, dtype = operand
            width = dtype.size
            return (
                (-value, dtype)
                if width is not None and _fits_int(-value, width)
                else None
            )
        if not isinstance(node, ast.BinaryExpression):
            return None
        name = node.op.name
        operation = _SIGNED_CONSTANT_ARITHMETIC.get(name)
        if operation is None and name not in ("/", "%", "**"):
            return None
        left = self._resolve_signed_constant_arithmetic(
            node.lhs, context, index_proof_bits=index_proof_bits
        )
        right = self._resolve_signed_constant_arithmetic(
            node.rhs, context, index_proof_bits=index_proof_bits
        )
        if left is not None and right is not None:
            if left[1].size is None or right[1].size is None:
                return None
            width = max(left[1].size, right[1].size)
            left_value, right_value = left[0], right[0]
        else:
            signed, other = (right, node.lhs) if left is None else (left, node.rhs)
            if signed is None or (width := signed[1].size) is None:
                return None
            try:
                unsigned, dtype = self._resolve_constant_integer_expression(
                    other, context, index_proof_bits=index_proof_bits
                )
            except ConversionError:
                return None
            if (
                not isinstance(dtype, import_types.Uint)
                or dtype.size is None
                or dtype.size >= width
            ):
                return None
            # Every value of the narrower Uint fits in the signed operand type.
            left_value, right_value = (
                (unsigned, signed[0]) if left is None else (signed[0], unsigned)
            )
        result: int | None
        if operation is not None:
            result = operation(left_value, right_value)
        elif name == "**":
            result = _bounded_integer_power(left_value, right_value)
        else:
            result = _integer_quotient_or_remainder(
                name, left_value, right_value, signed_width=width
            )
        if result is None or not _fits_int(result, width):
            return None
        return result, import_types.Int(const=True, size=width)

    def visit_AliasStatement(self, node: ast.AliasStatement, context: State) -> State:
        reference = node.value
        value: Any = None
        source_type = None
        if (
            isinstance(reference, ast.IndexExpression)
            and (index := _single_index_operand(reference)) is not None
        ):
            resolver = self._register_view_resolver(context, strict=True)
            collection, value_type = resolver.resolve(reference.collection)
            if isinstance(value_type, (import_types.BitArray, import_types.QubitArray)):
                position, _ = self._resolve_constant_integer_expression(
                    index, context, index_proof_bits=_WIRE_INDEX_PROOF_BITS
                )
                if not -len(collection) <= position < len(collection):
                    raise_from_node(index, "an alias index is outside its bit array")
                value = collection[position]
        else:
            value, source_type = self._resolve_generic(reference, context, strict=True)
        if isinstance(
            source_type, (import_types.BitArray, import_types.QubitArray)
        ) and (not value):
            raise QASM3ImporterError("a register alias must select at least one wire")
        kind: import_types.Type
        if isinstance(value, (Clbit, Qubit)):
            # A scalar alias refers to the same wire in this lexical scope.
            kind = (
                import_types.Bit() if isinstance(value, Clbit) else import_types.Qubit()
            )
        elif isinstance(source_type, import_types.QubitArray):
            # Keep aliases as ordered views. Adding another QuantumRegister
            # for these same wires prevents portable OpenQASM export.
            value = list(value)
            if len(value) != len(set(value)):
                raise CircuitError("Register bits must not be duplicated.")
            kind = source_type
        else:
            converted: State = super().visit_AliasStatement(node, context)
            return converted
        context.symbol_table.insert(
            Symbol(node.target.name, value, kind, context.scope, node)
        )
        self.register_view_repaired = True
        return context

    def visit_ForInLoop(self, node: ast.ForInLoop, context: State) -> State:
        if (
            not isinstance(node.type, (ast.IntType, ast.UintType))
            or node.type.size is None
        ):
            return super().visit_ForInLoop(node, context)

        width = self._resolve_constant_int(node.type.size, context)
        indexset, index_type = self._resolve_generic(
            node.set_declaration, context, strict=True
        )
        if isinstance(index_type, import_types.Range):
            if indexset.start is None or indexset.stop is None:
                raise_from_node(node, "a typed loop range must have both endpoints")
            step = 1 if indexset.step is None else indexset.step
            indexset = range(indexset.start, indexset.stop, step)
            bounds = (indexset[0], indexset[-1]) if indexset else ()
        elif isinstance(index_type, import_types.Sequence):
            bounds = indexset
        else:
            raise_from_node(node, "a typed loop needs a constant range or integer set")
        signed = isinstance(node.type, ast.IntType)
        fits = _fits_int if signed else _fits_uint
        if width <= 0 or any(not fits(value, width) for value in bounds):
            kind = "signed" if signed else "unsigned"
            # The native importer ignores the declared width. Its result is
            # unusable once a value is known to violate that declaration.
            raise QASM3ImporterError(
                f"a loop value does not fit its declared {kind} width"
            )

        use_legacy_index = id(node) in self._unused_legacy_indices
        if id(node) not in self._selected and not use_legacy_index:
            return super().visit_ForInLoop(node, context)
        name = node.identifier.name
        if use_legacy_index:
            index = Parameter(context.unique_name("_quport_unused_index_"))
            values = indexset if isinstance(indexset, range) else tuple(indexset)
            declaration = _UnusedUintDeclaration(index, values, width)
            index = declaration.bind()
            with context.circuit.for_loop(values, index):
                with LocalScope(context) as inner:
                    inner.symbol_table.insert(
                        Symbol(
                            name,
                            index,
                            import_types.Uint(size=width),
                            Scope.LOCAL,
                            node,
                        )
                    )
                    for statement in node.block:
                        self.visit(statement, inner)
            self.unused_uint_declarations[index] = declaration
            return context
        variable = expr.Var.new(name, types.Uint(width))
        if (
            not _supports_uint_loop_variables()
            or id(node) in self._materialized_indices
        ):
            values = indexset if isinstance(indexset, range) else tuple(indexset)
            self._materialize_uint_loop(node, context, variable, values)
            return context
        with context.circuit.for_loop(indexset, variable):
            self._visit_uint_loop_body(node, context, variable, id(node))
            if (
                id(node) not in self._unused_typed_indices
                and not _supports_uint_loop_captures()
                and tuple(context.circuit.iter_captures())
            ):
                raise _MaterializeTypedLoop(id(node))
        return context

    def _visit_uint_loop_body(
        self,
        node: ast.ForInLoop,
        context: State,
        variable: expr.Var,
        binding: int | Parameter,
    ) -> None:
        self._active[variable] = binding
        try:
            with LocalScope(context) as inner:
                inner.symbol_table.insert(
                    Symbol(
                        node.identifier.name,
                        variable,
                        import_types.Uint(size=variable.type.width),
                        Scope.LOCAL,
                        node,
                    )
                )
                for statement in node.block:
                    self.visit(statement, inner)
        finally:
            del self._active[variable]

    def _materialize_uint_loop(
        self,
        node: ast.ForInLoop,
        context: State,
        variable: expr.Var,
        values: range | tuple[int, ...],
    ) -> None:
        """Provide a typed snapshot when the SDK cannot use a native loop input."""
        circuit = context.circuit
        index = Parameter(self._fresh_local_binding_name(context))
        literal = partial(_unsigned_literal, width=variable.type.width)
        first = literal(values[0] if values else 0)
        cursor = None
        if isinstance(values, range):
            if values and values[0] != values[-1]:
                cursor = expr.Var.new(
                    self._fresh_local_binding_name(context), variable.type
                )
                circuit.add_var(cursor, first)
        elif len(values) > 1:
            # The ordinal distinguishes repeated values and arbitrary order.
            ordinal_width = (len(values) - 1).bit_length()
            cursor = expr.Var.new(
                self._fresh_local_binding_name(context), types.Uint(ordinal_width)
            )
            circuit.add_var(cursor, 0)
        with circuit.for_loop(values, index):
            if cursor is None:
                circuit.add_var(variable, first)
            elif isinstance(values, range):
                circuit.add_var(variable, cursor)
                step = expr.add if values.step > 0 else expr.sub
                circuit.store(cursor, step(cursor, literal(abs(values.step))))
            else:
                circuit.add_var(variable, first)
                with circuit.switch(cursor) as case:
                    for ordinal, value in enumerate(values):
                        with case(ordinal):
                            circuit.store(variable, literal(value))
                circuit.store(cursor, expr.add(cursor, 1))
            # Advance before the authored body so continue skips no increment.
            self._visit_uint_loop_body(node, context, variable, index)
        self.classical_storage_repaired = True
        self.declared_standalone_variables = True

    def _resolve_condition(self, node: ast.Expression, context: State) -> object:
        if isinstance(node, ast.BinaryExpression) and any(
            id(operand) in self._register_view_operands
            for operand in (node.lhs, node.rhs)
        ):
            # The native importer can produce an empty or overlapping register.
            try:
                condition = self._resolve_comparison(node, context)
            except ConversionError as exc:
                # Preserve the view diagnostic even if the SDK accepted it.
                raise QASM3ImporterError(str(exc)) from exc
            self.compound_condition_repaired = True
            return condition
        if id(node) in self._conditions:
            condition = self._resolve_predicate(node, context)
            if any(variable in self._active for variable in expr.iter_vars(condition)):
                if condition.type.kind is types.Uint:
                    return expr.Cast(condition, types.Bool(), implicit=True)
                return condition
        try:
            return super()._resolve_condition(node, context)
        except (ConversionError, IndexError, TypeError):
            # The native resolver can attempt Python arithmetic on a typed
            # variable before it reaches its unsupported-condition diagnostic.
            if id(node) not in self._compound_conditions:
                raise
            condition = self._resolve_predicate(node, context)
            if condition.type.kind is types.Uint:
                condition = expr.Cast(condition, types.Bool(), implicit=True)
            elif condition.type.kind is not types.Bool:
                raise_from_node(node, "a compound condition must be Boolean")
            self.compound_condition_repaired = True
            if isinstance(condition, expr.Binary) and condition.op in (
                expr.Binary.Op.EQUAL,
                expr.Binary.Op.NOT_EQUAL,
            ):
                bit, literal = condition.left, condition.right
                if isinstance(bit, expr.Value):
                    bit, literal = literal, bit
                if (
                    isinstance(bit, expr.Var)
                    and isinstance(bit.var, Clbit)
                    and isinstance(literal, expr.Value)
                    and literal.type.kind is types.Bool
                ):
                    # Use the SDK's single-bit condition form after resolving its view.
                    equal = condition.op == expr.Binary.Op.EQUAL
                    return bit.var, bool(literal.value) == equal
            return condition

    def _standalone_binding_name(
        self, name: str, context: State, initializer: object = None
    ) -> str:
        if context.scope is not Scope.LOCAL:
            return name
        if any(item.name == name for item in context.circuit.iter_captures()) or (
            isinstance(initializer, expr.Expr)
            and any(item.name == name for item in expr.iter_identifiers(initializer))
        ):
            # Qiskit stores all captures and declarations together. Keep the
            # earlier capture and give only the new local a distinct SDK name.
            return self._fresh_local_binding_name(context)
        return name

    def _fresh_local_binding_name(self, context: State) -> str:
        fresh: str = context.unique_name(_LOCAL_BINDING_PREFIX)
        while fresh in self._reserved_local_names:
            fresh = context.unique_name(_LOCAL_BINDING_PREFIX)
        return fresh

    def _append_measurement(
        self,
        measurement: ast.QuantumMeasurement,
        target: ast.Expression,
        context: State,
    ) -> State:
        # Paired empty views are a no-op. The size check still rejects a
        # nonempty partner.
        qubits = self._resolve_qarg(measurement.qubit, context, allow_empty=True)
        bits = self._resolve_carg(target, context)
        # Qiskit can broadcast a single qubit across unrelated classical bits.
        # OpenQASM pairs scalars or equal-sized arrays in their authored order.
        if isinstance(qubits, Qubit) != isinstance(bits, Clbit):
            raise QASM3ImporterError(
                "measurement operands must both be scalar or both be registers"
            )
        if (
            not isinstance(qubits, Qubit)
            and not isinstance(bits, Clbit)
            and len(qubits) != len(bits)
        ):
            raise QASM3ImporterError(
                "register size error: measurement registers must have equal sizes"
            )
        context.circuit.measure(qubits, bits)
        return context

    def visit_QuantumMeasurementStatement(
        self, node: ast.QuantumMeasurementStatement, context: State
    ) -> State:
        if node.target is None:
            converted: State = super().visit_QuantumMeasurementStatement(node, context)
            return converted
        return self._append_measurement(node.measure, node.target, context)

    def _runtime_classical_type(
        self, node: ast.ClassicalType, context: State, *, allow_float: bool = True
    ) -> (
        tuple[
            types.Bool | types.Uint | types.Float,
            import_types.Bool | import_types.Uint | import_types.Float,
        ]
        | None
    ):
        if isinstance(node, ast.BoolType):
            return types.Bool(), import_types.Bool(const=False)
        if isinstance(node, ast.UintType) and node.size is not None:
            width = self._resolve_constant_int(node.size, context)
            if width <= 0:
                raise_from_node(node, "an unsigned variable width must be positive")
            return types.Uint(width), import_types.Uint(size=width)
        if allow_float and isinstance(node, ast.FloatType):
            if (
                node.size is not None
                and self._resolve_constant_int(node.size, context) != 64
            ):
                raise_from_node(node, "runtime floating-point storage must use 64 bits")
            return types.Float(), import_types.Float(size=64)
        return None

    def visit_IODeclaration(self, node: ast.IODeclaration, context: State) -> State:
        if (
            node.io_identifier is ast.IOKeyword.input
            and (
                runtime_type := self._runtime_classical_type(
                    node.type,
                    context,
                    allow_float=id(node) in self._runtime_float_inputs,
                )
            )
            is not None
        ):
            if context.scope is not Scope.GLOBAL or node.annotations:
                raise_from_node(node, "unsupported classical input declaration")
            kind, source_kind = runtime_type
            name = node.identifier.name
            storage = context.circuit.add_input(name, kind)
            context.symbol_table.insert(
                Symbol(name, storage, source_kind, context.scope, node)
            )
            self.classical_storage_repaired = True
            self.declared_standalone_variables = True
            return context
        converted: State = super().visit_IODeclaration(node, context)
        return converted

    def visit_ClassicalDeclaration(
        self, node: ast.ClassicalDeclaration, context: State
    ) -> State:
        if id(node) in self._switches.ignored:
            return context
        if self._classical_backing is not None and node is self._classical_backing:
            assert isinstance(node.type, ast.BitType)
            assert isinstance(node.type.size, ast.IntegerLiteral)
            width = node.type.size.value
            bits = [Clbit() for _ in range(width)]
            context.circuit.add_bits(bits)
            context.symbol_table.insert(
                Symbol(
                    node.identifier.name,
                    bits,
                    import_types.BitArray(width),
                    context.scope,
                    node,
                )
            )
            self.register_view_repaired = True
            return context
        initializer = node.init_expression
        if isinstance(node.type, ast.BitType) and isinstance(
            initializer, ast.QuantumMeasurement
        ):
            declaration = replace(node, init_expression=None)
            declaration.span = node.span
            declared: State = super().visit_ClassicalDeclaration(declaration, context)
            return self._append_measurement(initializer, node.identifier, declared)
        if (
            isinstance(node.type, ast.BitType)
            and isinstance(initializer, ast.Expression)
            and context.scope is Scope.GLOBAL
            and not node.annotations
        ):
            # The native importer can allocate the bits. Evaluate the
            # initializer in the original scope before declaring the target.
            rhs = self._resolve_operand(initializer, context)
            declaration = replace(node, init_expression=None)
            declaration.span = node.span
            declared = super().visit_ClassicalDeclaration(declaration, context)
            target = expr.lift(self._resolve_operand(node.identifier, declared))
            declared.circuit.store(
                target, self._coerce_store_value(initializer, rhs, target, context)
            )
            self.classical_storage_repaired = True
            return declared
        kind: types.Bool | types.Uint | types.Float | None
        source_kind: (
            import_types.Bool
            | import_types.Uint
            | import_types.Float
            | import_types.Duration
        )
        if (
            runtime_type := self._runtime_classical_type(node.type, context)
        ) is not None:
            kind, source_kind = runtime_type
        elif isinstance(node.type, ast.StretchType):
            kind, source_kind = None, import_types.Duration(const=False)
        else:
            converted: State = super().visit_ClassicalDeclaration(node, context)
            return converted
        if context.scope not in (Scope.GLOBAL, Scope.LOCAL) or node.annotations:
            raise_from_node(node, "unsupported classical variable declaration")
        name = node.identifier.name
        storage: expr.Var | expr.Stretch
        if kind is None:
            if node.init_expression is not None:
                raise_from_node(node, "stretch initializers are unsupported")
            storage = context.circuit.add_stretch(
                self._standalone_binding_name(name, context)
            )
        else:
            variable = expr.Var.new(name, kind)
            value = None
            if isinstance(initializer, ast.Expression):
                value = self._coerce_store_value(
                    initializer,
                    self._resolve_operand(initializer, context),
                    variable,
                    context,
                )
            elif initializer is not None:
                raise_from_node(
                    node, "a classical variable needs a compatible initializer"
                )
            binding_name = self._standalone_binding_name(name, context, value)
            if binding_name != name:
                variable = expr.Var.new(binding_name, kind)
            if value is not None:
                context.circuit.add_var(variable, value)
            elif context.scope is Scope.LOCAL:
                # The public insertion method only accepts the root circuit.
                # Use the same scoped declaration step as QuantumCircuit.add_var
                # so the authored initializer can remain a separate instruction.
                context.circuit._current_scope().add_uninitialized_var(variable)
            else:
                context.circuit.add_uninitialized_var(variable)
            storage = variable
            self.declared_standalone_variables = True
        context.symbol_table.insert(
            Symbol(name, storage, source_kind, context.scope, node)
        )
        self.classical_storage_repaired = True
        return context

    def visit_ClassicalAssignment(
        self, node: ast.ClassicalAssignment, context: State
    ) -> State:
        if id(node) in self._switches.ignored:
            return context
        operator = _COMPOUND_ASSIGNMENTS.get(node.op)
        if operator is None and node.op is not ast.AssignmentOperator["="]:
            raise_from_node(node, "this compound assignment is unsupported")
        target: ast.Expression
        if isinstance(node.lvalue, ast.Identifier):
            target = node.lvalue
        elif (indexed := _assignment_index_target(node.lvalue)) is not None:
            target = indexed
        else:
            raise_from_node(node.lvalue, "an assignment index must select one bit")
        sliced = False
        storage: object
        if isinstance(target, ast.IndexExpression) and _is_bit_view(target):
            sliced = True
            if isinstance(target.collection, ast.Identifier):
                word = self._resolve_operand(target.collection, context)
                if (
                    isinstance(word, expr.Var)
                    and word.standalone
                    and isinstance(word.type, types.Uint)
                ):
                    self._store_uint_slice(
                        node, target, word, word.type, context, operator
                    )
                    self.classical_storage_repaired = True
                    return context
            storage = self._writable_bit_view(
                self._resolve_view_bits(target, context), context
            )
        else:
            storage = self._resolve_operand(target, context, writable=True)
        if not isinstance(storage, (Clbit, ClassicalRegister, expr.Var, expr.Index)):
            raise_from_node(
                node.lvalue, "an assignment needs writable classical storage"
            )
        lvalue = expr.lift(storage)
        base = lvalue.target if isinstance(lvalue, expr.Index) else lvalue
        if not expr.is_lvalue(lvalue) or (
            isinstance(base, expr.Var) and base in self._active
        ):
            raise_from_node(
                node.lvalue, "an assignment needs writable classical storage"
            )
        if operator in _UNSIGNED_ARITHMETIC and not (
            isinstance(lvalue, expr.Var)
            and lvalue.standalone
            and isinstance(lvalue.type, types.Uint)
        ):
            raise_from_node(
                node.lvalue, "an arithmetic assignment needs an unsigned variable"
            )
        value = self._coerce_store_value(
            node.rvalue,
            self._resolve_operand(node.rvalue, context),
            lvalue,
            context,
            operator,
            sliced=sliced,
        )
        context.circuit.store(lvalue, value)
        self.classical_storage_repaired = True
        return context

    def _store_uint_slice(
        self,
        node: ast.ClassicalAssignment,
        target: ast.IndexExpression,
        word: expr.Var,
        kind: types.Uint,
        context: State,
        operator: str | None,
    ) -> None:
        if word in self._active:
            raise_from_node(target, "an assignment needs writable classical storage")
        if operator in _UNSIGNED_ARITHMETIC:
            raise_from_node(
                target, "an arithmetic assignment needs an unsigned variable"
            )
        positions = self._register_view_resolver(context, strict=True).bit_indices(
            target, kind.width
        )
        if not positions or len(set(positions)) != len(positions):
            raise_from_node(
                target, "a sliced assignment must select distinct writable bits"
            )
        offset = positions[0]
        contiguous = all(
            position == offset + index for index, position in enumerate(positions)
        )
        if contiguous:
            view_type = types.Uint(len(positions))
            view = expr.cast(expr.shift_right(word, offset), view_type)
        else:
            view = self._pack_view_bits(
                tuple(expr.index(word, index) for index in positions)
            )
        value = expr.lift(
            self._coerce_store_value(
                node.rvalue,
                self._resolve_operand(node.rvalue, context),
                view,
                context,
                operator,
                sliced=True,
            )
        )
        # Clear the destination bits, then place the new values in the same
        # order. The whole expression reads the word before this single store.
        if contiguous:
            ones = expr.bit_not(expr.Value(0, view.type))
            mask = expr.shift_left(expr.cast(ones, kind), offset)
            update = expr.shift_left(expr.cast(value, kind), offset)
        else:
            one = expr.lift(True)
            mask = self._pack_positioned_bits(
                ((position, one) for position in positions), kind
            )
            update = self._pack_positioned_bits(
                (
                    (position, expr.index(value, index))
                    for index, position in enumerate(positions)
                ),
                kind,
            )
        context.circuit.store(
            word, expr.bit_or(expr.bit_and(word, expr.bit_not(mask)), update)
        )

    @staticmethod
    def _coerce_store_value(
        node: ast.Expression,
        value: object,
        lvalue: expr.Expr,
        context: State,
        operator: str | None = None,
        *,
        sliced: bool = False,
    ) -> Clbit | ClassicalRegister | expr.Expr | bool | int:
        if (
            (operator is None or operator in _BITWISE_BINARIES)
            and (
                sliced
                or isinstance(lvalue, expr.Var)
                and isinstance(lvalue.var, ClassicalRegister)
            )
            and lvalue.type == types.Uint(1)
            and _is_boolean_operand(value)
            and _is_bit_source(node, context, array=True)
        ):
            # The SDK uses Bool for individual reads from integer values.
            value = expr.cast(value, lvalue.type)
        if sliced:
            if operator in ("<<", ">>"):
                if not _is_integer_collection(node, context):
                    raise_from_node(node, "a sliced shift requires an unsigned count")
            elif (
                not _is_bit_source(node, context, array=True)
                or expr.lift(value).type != lvalue.type
            ):
                raise_from_node(
                    node, "a sliced assignment requires equal-width bit arrays"
                )
        if operator is not None:
            # Both sides of the update address the same original storage.
            value = _classical_value_binary(operator, lvalue, value)
        elif lvalue.type.kind is types.Bool and type(value) is int and value in (0, 1):
            value = bool(value)
        if (
            isinstance(lvalue, expr.Var)
            and lvalue.standalone
            and isinstance(lvalue.type, types.Uint)
            and isinstance(value, expr.Expr)
            and isinstance(value.type, types.Uint)
            and value.type.width != lvalue.type.width
            and (
                value.type.width < lvalue.type.width
                or _unsigned_binary_result_fits(value, lvalue.type.width)
            )
        ):
            value = expr.cast(value, lvalue.type)
        if isinstance(value, (Clbit, ClassicalRegister, expr.Expr, bool)):
            return value
        if type(value) is float and isinstance(lvalue.type, types.Float):
            return expr.lift(value)
        if (
            type(value) is int
            and isinstance(lvalue.type, types.Uint)
            and _fits_uint(value, lvalue.type.width)
        ):
            if value.bit_length() > _WORD_BITS:
                return _unsigned_literal(value, lvalue.type.width)
            return value
        raise ConversionError("an assignment needs a compatible classical value", node)

    def _resolve_integer_constant(
        self,
        node: ast.Expression,
        context: State,
        *,
        index_proof_bits: int = 0,
        truncate_float: bool = False,
    ) -> tuple[int, import_types.Int | import_types.Uint]:
        if (
            isinstance(node, ast.Cast)
            and isinstance(node.type, (ast.IntType, ast.UintType))
            and node.type.size is not None
        ):
            width = self._resolve_constant_int(node.type.size, context)
            if width <= 0:
                raise_from_node(node, "an integer cast width must be positive")
            signed = isinstance(node.type, ast.IntType)
            if signed and _is_boolean_source(node.argument, context):
                operand = self._resolve_operand(node.argument, context)
                if (
                    not _is_boolean_operand(operand)
                    or (
                        constant := _constant_index_value(
                            expr.lift(operand), index_proof_bits
                        )
                    )
                    is None
                ):
                    raise ConversionError("required a constant Boolean", node.argument)
                value = constant
            else:
                if _has_explicit_cast(node.argument):
                    value, source_type = self._resolve_constant_integer_expression(
                        node.argument, context, index_proof_bits=index_proof_bits
                    )
                else:
                    value, source_type = self._resolve_integer_constant(
                        node.argument, context, truncate_float=True
                    )
                if source_type.size == width:
                    # Same-width signed and unsigned casts keep the bit pattern.
                    if signed and isinstance(source_type, import_types.Uint):
                        if value.bit_length() == width:
                            value -= 1 << width
                    elif not signed and value < 0:
                        value += 1 << width
            fits = _fits_int if signed else _fits_uint
            if not fits(value, width):
                raise_from_node(node, "a constant must fit its integer cast width")
            result_type = import_types.Int if signed else import_types.Uint
            return value, result_type(const=True, size=width)
        if (
            _needs_integer_proof(node)
            and (integer := _untyped_integer(node)) is not None
        ):
            return integer, import_types.Int(const=True, size=None)
        try:
            value, value_type = self._resolve_generic(node, context, strict=True)
        except IndexError as exc:
            # The native resolver can see an empty slice where a typed read
            # would recover its inclusive bounds.
            raise ConversionError("required a constant integer", node) from exc
        if (
            truncate_float
            and type(value) is float
            and isinstance(value_type, import_types.Float)
            and value_type.const
        ):
            # OpenQASM integer casts discard the fractional part.
            return int(value), import_types.Int(const=True, size=None)
        if (
            not isinstance(value_type, (import_types.Int, import_types.Uint))
            or not value_type.const
        ):
            raise_from_node(node, "required a constant integer")
        return value, value_type

    def _skip_signed_widening(
        self, node: ast.Cast, context: State, width: int
    ) -> ast.Cast:
        while (inner := _sized_signed_cast(node.argument)) is not None:
            inner_width = self._resolve_constant_int(inner.type.size, context)
            if not 0 < inner_width <= width:
                break
            node, width = inner, inner_width
        return node

    def _resolve_signed_cast_bits(
        self, node: ast.Cast, context: State
    ) -> tuple[ClassicalRegister | expr.Expr, int]:
        width = self._resolve_constant_int(node.type.size, context)
        if width <= 0:
            raise_from_node(node, "a signed cast width must be positive")
        try:
            value, _ = self._resolve_integer_constant(node, context)
        except ConversionError:
            inner = self._skip_signed_widening(node, context, width)
            if inner is not node:
                source, source_width = self._resolve_signed_cast_bits(inner, context)
                return _widen_signed_bits(source, source_width, width), width
            view = self._resolve_bit_view(node.argument, context, width)
            operand = (
                self._resolve_operand(node.argument, context) if view is None else view
            )
            if width == 1 and (
                isinstance(operand, Clbit)
                or (isinstance(operand, expr.Index) and operand.type.kind is types.Bool)
            ):
                # A single bit is the entire two's-complement representation.
                return expr.cast(operand, types.Uint(1)), width
            if (
                width > 1
                and _is_boolean_operand(operand)
                and _is_boolean_source(node.argument, context)
            ):
                # Widen the 0/1 value so the signed index proof sees a clear sign bit.
                numeric = expr.cast(operand, types.Uint(1))
                return expr.cast(numeric, types.Uint(width)), width
            if isinstance(operand, (ClassicalRegister, expr.Expr)):
                operand_type = expr.lift(operand).type
                if isinstance(operand_type, types.Uint):
                    if operand_type.width == width:
                        return operand, width
                    if operand_type.width < width and _is_integer_collection(
                        node.argument, context
                    ):
                        # Every source value fits in the wider signed type.
                        return expr.cast(operand, types.Uint(width)), width
            raise_from_node(node, "a signed cast must preserve the operand's bit width")
        return _unsigned_literal(_signed_bits(value, width), width), width

    def _resolve_signed_value(
        self, node: ast.Expression, context: State
    ) -> tuple[ClassicalRegister | expr.Expr, int] | None:
        if (signed := _sized_signed_cast(node)) is not None:
            return self._resolve_signed_cast_bits(signed, context)
        if isinstance(node, (ast.BinaryExpression, ast.UnaryExpression)):
            constant = self._resolve_signed_constant_arithmetic(
                node, context, index_proof_bits=0
            )
            if constant is not None:
                value, dtype = constant
                width = dtype.size
                assert width is not None
                return _unsigned_literal(_signed_bits(value, width), width), width
        return None

    def visit_SwitchStatement(self, node: ast.SwitchStatement, context: State) -> State:
        switch_selector = self._switches.selectors.get(id(node))
        if switch_selector is None:
            converted: State = self.generic_visit(node, context)
            return converted
        if node.annotations:
            raise_from_node(node, "switch annotations are unsupported")
        selector = switch_selector.expression
        width = switch_selector.unsigned_width
        signed_width = None
        signed = (
            None
            if switch_selector.temporary
            else self._resolve_signed_value(selector, context)
        )
        target: object
        if signed is not None:
            target, signed_width = signed
        else:
            try:
                target = self._resolve_operand(selector, context)
            except ConversionError:
                if switch_selector.temporary or not isinstance(selector, ast.Cast):
                    raise
                # The expression IR cannot represent a nested signed cast.
                value, constant_type = self._resolve_integer_constant(selector, context)
                if (
                    not isinstance(constant_type, import_types.Uint)
                    or constant_type.size is None
                ):
                    raise
                target = expr.Value(value, types.Uint(constant_type.size))
        if isinstance(target, bool):
            target = expr.lift(target)
        elif (
            switch_selector.temporary
            and isinstance(selector, ast.IntegerLiteral)
            and type(target) is int
        ):
            # A width-preserving adapter records the literal's original type.
            # A signed legacy temporary can hold nonnegative values in 31 bits.
            literal_width = 31 if width is None else width
            if not _fits_uint(target, literal_width):
                raise_from_node(selector, "a switch literal must fit its temporary")
            target = expr.Value(target, types.Uint(literal_width))
        if not isinstance(target, (Clbit, ClassicalRegister, expr.Expr)):
            raise_from_node(
                selector, "a switch selector must be a Boolean or unsigned expression"
            )
        lifted = expr.lift(target)
        variables = tuple(expr.iter_vars(lifted))
        if any(
            var.standalone
            and var not in self._active
            and not context.circuit.has_var(var)
            for var in variables
        ):
            raise_from_node(selector, "a switch selector reads an unsupported variable")
        if width is not None:
            if not isinstance(lifted.type, types.Uint) or lifted.type.width != width:
                raise_from_node(
                    selector, "a switch selector must match its unsigned width"
                )
        elif (
            switch_selector.temporary
            and isinstance(lifted.type, types.Uint)
            and lifted.type.width >= 32
        ):
            raise_from_node(selector, "a switch selector must fit its signed temporary")

        def import_branch(branch: ast.CompoundStatement) -> None:
            if branch.annotations:
                raise_from_node(branch, "switch case annotations are unsupported")
            with LocalScope(context) as inner:
                for statement in branch.statements:
                    self.visit(statement, inner)

        with context.circuit.switch(target) as case:
            for labels, branch in node.cases:
                values = []
                for label in labels:
                    value, _ = self._resolve_constant_integer_expression(label, context)
                    if signed_width is not None:
                        if not _fits_int(value, signed_width):
                            raise_from_node(label, "a case must fit the signed width")
                        value = _signed_bits(value, signed_width)
                    values.append(value)
                with case(*values):
                    import_branch(branch)
            if node.default is not None:
                with case(case.DEFAULT):
                    import_branch(node.default)
        return context

    def _resolve_predicate(self, node: ast.Expression, context: State) -> expr.Expr:
        value = self._resolve_operand(node, context)
        if isinstance(value, (expr.Expr, Clbit, ClassicalRegister, bool)):
            return expr.lift(value)
        raise_from_node(
            node, "a logical operand must be a Boolean or unsigned classical value"
        )

    def _resolve_bit_collection(
        self, node: ast.Expression, context: State
    ) -> ClassicalRegister | expr.Expr | tuple[Clbit | expr.Expr, ...] | None:
        signed = _sized_signed_cast(node)
        view = signed.argument if signed is not None else node
        if isinstance(view, ast.IndexExpression) and _is_bit_view(view):
            bits = self._resolve_view_bits(view, context)
            if signed is not None:
                width = self._resolve_constant_int(signed.type.size, context)
                if not 0 < width == len(bits):
                    raise_from_node(
                        signed, "a signed cast must preserve the operand's bit width"
                    )
            return bits
        if (resolved := self._resolve_signed_value(node, context)) is not None:
            # Bit indexing reads the signed value's two's-complement pattern.
            target, _ = resolved
            return target
        value = self._resolve_operand(node, context)
        return value if isinstance(value, (ClassicalRegister, expr.Expr)) else None

    def _resolve_view_bits(
        self, node: ast.IndexExpression, context: State
    ) -> tuple[Clbit | expr.Expr, ...]:
        resolver = self._register_view_resolver(context, strict=True)
        try:
            register_bits, bit_type = resolver.resolve(node)
        except ConversionError:
            target = self._resolve_bit_collection(node.collection, context)
            if isinstance(target, (ClassicalRegister, tuple)):
                return tuple(
                    target[index] for index in resolver.bit_indices(node, len(target))
                )
            if not isinstance(target, expr.Expr) or not isinstance(
                target.type, types.Uint
            ):
                raise
            return tuple(
                expr.index(target, position)
                for position in resolver.bit_indices(node, target.type.width)
            )
        if (
            not isinstance(bit_type, import_types.BitArray)
            or not isinstance(register_bits, (tuple, list, ClassicalRegister))
            or not all(isinstance(bit, Clbit) for bit in register_bits)
        ):
            raise_from_node(node, "a classical value needs a view of bits")
        return tuple(register_bits)

    def _resolve_bit_view(
        self, node: ast.Expression, context: State, width: int | None
    ) -> expr.Expr | None:
        if not isinstance(node, ast.IndexExpression) or not _is_bit_view(node):
            return None
        bits = self._resolve_view_bits(node, context)
        if not bits:
            raise_from_node(node, "a bit view used as a value must be nonempty")
        if width is not None and width != len(bits):
            raise_from_node(node, "an integer cast must preserve the bit view's width")
        return self._pack_view_bits(bits)

    def _writable_bit_view(
        self, bits: Sequence[Clbit | expr.Expr], context: State
    ) -> ClassicalRegister | None:
        """Back an ordered view with its original writable wires."""
        wires = [bit for bit in bits if isinstance(bit, Clbit)]
        if not wires or len(wires) != len(bits) or len(wires) != len(set(wires)):
            return None
        register = ClassicalRegister(
            name=self._fresh_local_binding_name(context), bits=wires
        )
        context.circuit.add_register(register)
        return register

    @classmethod
    def _pack_view_bits(cls, bits: Sequence[Clbit | expr.Expr]) -> expr.Expr:
        # Bit zero of the view is its first selected bit. Pack its bits in
        # that order without introducing an overlapping register.
        return cls._pack_positioned_bits(enumerate(bits), types.Uint(len(bits)))

    @staticmethod
    def _pack_positioned_bits(
        bits: Iterable[tuple[int, Clbit | expr.Expr]], kind: types.Uint
    ) -> expr.Expr:
        terms: deque[expr.Expr] = deque()
        for position, bit in bits:
            term = expr.cast(bit, kind)
            terms.append(expr.shift_left(term, position) if position else term)
        while len(terms) > 1:
            terms.append(expr.bit_or(terms.popleft(), terms.popleft()))
        return terms[0]

    def _resolve_signed_bit_index(
        self, node: ast.Cast, context: State, size: int
    ) -> int | expr.Expr:
        try:
            value, _ = self._resolve_integer_constant(
                node, context, index_proof_bits=_WIRE_INDEX_PROOF_BITS
            )
        except ConversionError:
            width = self._resolve_constant_int(node.type.size, context)
            inner = self._skip_signed_widening(node, context, width)
            if inner is not node:
                # Widening a signed value does not change its index range.
                return self._resolve_signed_bit_index(inner, context, size)
            bits, width = self._resolve_signed_cast_bits(node, context)
            if (
                isinstance(bits, expr.Cast)
                and isinstance(bits.operand.type, types.Uint)
                and bits.operand.type.width < width
            ):
                # A widened unsigned source cannot set the sign bit.
                return bits.operand
            if width > size.bit_length():
                raise_from_node(node, "a signed index can fall outside its bit array")
            result_width = max(width, (size - 1).bit_length())
            mask = (1 << result_width) - 1
            adjustment = (size - (1 << width)) & mask
            encoded = (
                expr.cast(bits, types.Uint(width))
                if isinstance(bits, ClassicalRegister)
                else bits
            )
            if adjustment == 0:
                return encoded
            # Add the array size for negative values and subtract the bias
            # from interpreting those two's-complement bits as unsigned.
            unsigned = types.Uint(result_width)
            widened = expr.cast(encoded, unsigned) if result_width != width else encoded
            sign = expr.cast(expr.index(bits, width - 1), unsigned)
            return expr.add(widened, expr.mul(sign, expr.cast(adjustment, unsigned)))
        return value

    def _resolve_bit_index(
        self,
        node: ast.Expression,
        context: State,
        size: int,
        *,
        fold_constant: bool = False,
    ) -> object:
        if (signed := _sized_signed_cast(node)) is not None:
            return self._resolve_signed_bit_index(signed, context, size)
        if isinstance(node, (ast.BinaryExpression, ast.UnaryExpression)):
            constant = self._resolve_signed_constant_arithmetic(
                node, context, index_proof_bits=_WIRE_INDEX_PROOF_BITS
            )
            if constant is not None:
                return constant[0]
        offset = self._resolve_operand(node, context)
        if isinstance(offset, expr.Expr):
            value: int | None
            try:
                value, _ = self._resolve_integer_constant(node, context)
            except ConversionError:
                value = _constant_index_value(
                    offset, max(_WIRE_INDEX_PROOF_BITS, (size - 1).bit_length())
                )
            if value is not None:
                if not 0 <= value < size:
                    raise_from_node(node, "an index is outside its bit array")
                if fold_constant:
                    return value
        return offset

    def _resolve_bit_cast(self, node: ast.Cast, context: State) -> expr.Expr:
        size = node.type.size
        width = 1 if size is None else self._resolve_constant_int(size, context)
        if width <= 0:
            raise_from_node(node, "a bit register cast width must be positive")
        bits = None
        if (signed := self._resolve_signed_value(node.argument, context)) is not None:
            operand_bits, operand_width = signed
            if width == operand_width:
                bits = expr.lift(operand_bits)
        else:
            bits = self._resolve_bit_view(node.argument, context, width)
            if bits is None:
                operand = self._resolve_operand(node.argument, context)
                if size is None and type(operand) is int and operand in (0, 1):
                    operand = bool(operand)
                if isinstance(operand, (expr.Expr, Clbit, ClassicalRegister, bool)):
                    value = expr.lift(operand)
                    if value.type == types.Uint(width) or (
                        width == 1 and isinstance(value.type, types.Bool)
                    ):
                        bits = value
        if bits is None:
            raise ConversionError("a bit cast must preserve the operand's width", node)
        if size is None:
            return expr.cast(bits, types.Bool())
        if isinstance(bits.type, types.Bool):
            return expr.cast(bits, types.Uint(1))
        return bits

    def _resolve_operand(
        self, node: ast.Expression, context: State, *, writable: bool = False
    ) -> object:
        if isinstance(node, ast.BitstringLiteral):
            # Leading zeroes determine the width of bit operations and indices.
            if node.value.bit_length() > _WORD_BITS:
                return _unsigned_literal(node.value, node.width)
            return expr.cast(node.value, types.Uint(node.width))
        if isinstance(node, ast.IndexExpression):
            if (index := _single_index_operand(node)) is not None:
                collection = node.collection
                target = self._resolve_bit_collection(collection, context)
                if isinstance(target, tuple):
                    if not target:
                        raise_from_node(index, "cannot index an empty bit view")
                    try:
                        constant_offset, _ = self._resolve_integer_constant(
                            index, context
                        )
                    except ConversionError:
                        offset = self._resolve_bit_index(
                            index, context, len(target), fold_constant=True
                        )
                        if type(offset) is not int:
                            if (
                                writable
                                and (
                                    register := self._writable_bit_view(target, context)
                                )
                                is not None
                            ):
                                return expr.index(register, offset)
                            return expr.index(self._pack_view_bits(target), offset)
                        constant_offset = offset
                    if not -len(target) <= constant_offset < len(target):
                        raise_from_node(index, "an index is outside its bit view")
                    # A fixed index reads one source bit even in a reordered view.
                    return target[constant_offset]
                if isinstance(target, (ClassicalRegister, expr.Expr)):
                    target_type = expr.lift(target).type
                    if isinstance(target_type, types.Uint):
                        size = target_type.width
                        offset = self._resolve_bit_index(
                            index,
                            context,
                            size,
                            fold_constant=_sized_signed_cast(collection) is not None,
                        )
                        if isinstance(offset, (ClassicalRegister, expr.Expr)):
                            return expr.index(target, offset)
                        if type(offset) is int:
                            if offset < 0:
                                offset += size
                            if not 0 <= offset < size:
                                raise_from_node(
                                    index, "an index is outside its bit array"
                                )
                            if isinstance(target, ClassicalRegister):
                                return target[offset]
                            return expr.index(target, offset)
            elif (view := self._resolve_bit_view(node, context, None)) is not None:
                return view
        if isinstance(node, ast.UnaryExpression):
            if node.op.name == "!":
                return expr.logic_not(self._resolve_predicate(node.expression, context))
            if node.op.name == "~":
                return expr.bit_not(self._resolve_predicate(node.expression, context))
            argument = node.expression
            if node.op.name == "-" and (
                (
                    isinstance(argument, ast.BinaryExpression)
                    and argument.op.name in _UNSIGNED_ARITHMETIC
                )
                or (
                    isinstance(argument, ast.UnaryExpression)
                    and argument.op.name == "-"
                )
                or _is_integer_collection(argument, context)
            ):
                operand = self._resolve_operand(argument, context)
                if isinstance(operand, expr.Expr) and isinstance(
                    operand.type, types.Uint
                ):
                    # Unsigned negation wraps in the authored operand width.
                    return expr.sub(0, operand)
        if isinstance(node, ast.BinaryExpression):
            operator = node.op.name
            if operator in _LOGICAL_BINARIES:
                return _LOGICAL_BINARIES[operator](
                    self._resolve_predicate(node.lhs, context),
                    self._resolve_predicate(node.rhs, context),
                )
            if operator in _COMPARISONS:
                return self._resolve_comparison(node, context)
            if operator in ("%", "**") and all(
                _is_integer_collection(operand, context)
                for operand in (node.lhs, node.rhs)
            ):
                left_integer, left_type = self._resolve_constant_integer_expression(
                    node.lhs, context, index_proof_bits=_WIRE_INDEX_PROOF_BITS
                )
                right_integer, right_type = self._resolve_constant_integer_expression(
                    node.rhs, context, index_proof_bits=_WIRE_INDEX_PROOF_BITS
                )
                if (
                    isinstance(left_type, import_types.Uint)
                    and isinstance(right_type, import_types.Uint)
                    and left_type.size is not None
                    and right_type.size is not None
                ):
                    width = max(left_type.size, right_type.size)
                    if operator == "%":
                        if not right_integer:
                            raise_from_node(
                                node.rhs,
                                "an unsigned remainder needs a nonzero divisor",
                            )
                        value = left_integer % right_integer
                    elif width <= _WIRE_INDEX_PROOF_BITS:
                        # Compute in the promoted unsigned word without ever
                        # allocating the unreduced power.
                        value = pow(left_integer, right_integer, 1 << width)
                    else:
                        # Above the modular proof's width limit, an exact
                        # power obtained within the proof bound already fits.
                        power = _bounded_integer_power(left_integer, right_integer)
                        if power is None:
                            raise ConversionError(
                                "an unsigned power exceeds the constant proof", node
                            )
                        value = power
                    return _unsigned_literal(value, width)
            if operator in _VALUE_BINARIES:
                left = self._resolve_operand(node.lhs, context)
                right = self._resolve_operand(node.rhs, context)
                # Leave pure numeric constants to the ordinary importer.
                if any(
                    isinstance(value, (expr.Expr, Clbit, ClassicalRegister, bool))
                    for value in (left, right)
                ):
                    if any(type(value) is int and value < 0 for value in (left, right)):
                        raise_from_node(
                            node, "a classical integer operand must be unsigned"
                        )
                    if operator in ("<<", ">>") and type(left) is int:
                        # The left operand sets the shift result width.
                        raise_from_node(
                            node, "a shifted literal needs an unsigned width"
                        )
                    if operator in _BITWISE_BINARIES:
                        left, right = _align_one_bit_arrays(node, context, left, right)
                    return _classical_value_binary(operator, left, right)
        if isinstance(node, ast.Cast) and isinstance(node.type, ast.BitType):
            return self._resolve_bit_cast(node, context)
        if isinstance(node, ast.Cast) and isinstance(node.type, ast.FloatType):
            size = node.type.size
            if size is not None and self._resolve_constant_int(size, context) != 64:
                raise_from_node(node, "a runtime floating-point cast must use 64 bits")
            return expr.cast(
                self._resolve_operand(node.argument, context), types.Float()
            )
        if isinstance(node, ast.Cast) and isinstance(node.type, ast.BoolType):
            if (
                signed := self._resolve_signed_value(node.argument, context)
            ) is not None:
                bits, _ = signed
                # The encoded value is zero exactly when the signed value is zero.
                return expr.cast(bits, types.Bool())
            argument = self._resolve_operand(node.argument, context)
            if type(argument) is int and (
                argument < 0 or argument.bit_length() > _WORD_BITS
            ):
                # Qiskit's integer expressions are unsigned, but the truth
                # value of these nonzero integer constants is already known.
                return expr.lift(True)
            return expr.cast(argument, types.Bool())
        if (
            isinstance(node, ast.Cast)
            and isinstance(node.type, ast.UintType)
            and node.type.size is not None
        ):
            width = self._resolve_constant_int(node.type.size, context)
            if width <= 0:
                raise_from_node(node, "an unsigned cast width must be positive")
            if (
                signed := self._resolve_signed_value(node.argument, context)
            ) is not None:
                try:
                    value, _ = self._resolve_integer_constant(node, context)
                except ConversionError:
                    bits, signed_width = signed
                    if width != signed_width:
                        raise_from_node(
                            node,
                            "an unsigned cast must preserve its signed operand's width",
                        )
                    return expr.cast(bits, types.Uint(width))
                return _unsigned_literal(value, width)
            view = self._resolve_bit_view(node.argument, context, width)
            if view is not None:
                return view
            argument = self._resolve_operand(node.argument, context)
            if type(argument) is float:
                # Validate the literal while retaining the runtime cast expression.
                self._resolve_integer_constant(node, context)
            if type(argument) is int and argument >= 0:
                bits = argument.bit_length()
                if bits > _WORD_BITS:
                    argument = _unsigned_literal(argument, bits)
            return expr.cast(argument, types.Uint(width))
        return self._resolve_generic(node, context, strict=True)[0]

    def _resolve_comparison(
        self, node: ast.BinaryExpression, context: State
    ) -> expr.Expr:
        operands = (node.lhs, node.rhs)
        signed = tuple(
            self._resolve_signed_value(operand, context) for operand in operands
        )
        if any(value is not None for value in signed):
            return self._resolve_signed_comparison(node, signed, context)
        values = [self._resolve_operand(operand, context) for operand in operands]
        floats = [
            type(value) is float
            or (isinstance(value, expr.Expr) and value.type.kind is types.Float)
            for value in values
        ]
        if any(floats):
            if not all(floats):
                raise_from_node(
                    node, "a floating-point comparison needs two Float operands"
                )
            return _COMPARISONS[node.op.name](*values)
        if not all(
            isinstance(value, (expr.Expr, Clbit, ClassicalRegister, int))
            for value in values
        ):
            raise_from_node(node, "a comparison operand must be a bit or integer")
        values[:] = _align_one_bit_arrays(node, context, values[0], values[1])
        has_bit_source = any(
            isinstance(value, (Clbit, expr.Index))
            or _is_bit_source(operand, context, array=False)
            or _is_bit_source(operand, context, array=True)
            for operand, value in zip(operands, values, strict=True)
        )
        if has_bit_source and all(
            _is_boolean_operand(value) or (type(value) is int and value in (0, 1))
            for value in values
        ):
            # Scalar bits and some bit[1] expressions use the SDK's Bool type.
            # Their ordered comparisons use unsigned bit order.
            values = [bool(value) if type(value) is int else value for value in values]
            if node.op.name not in ("==", "!="):
                values = [expr.cast(value, types.Uint(1)) for value in values]
            return _COMPARISONS[node.op.name](*values)
        left, right = values
        if type(left) is int and type(right) is int:
            # Translating both constants preserves their relative order and
            # lets the SDK represent them as unsigned integer values.
            base = min(left, right, 0)
            left, right = left - base, right - base
            constant_width = max(left.bit_length(), right.bit_length(), 1)
            return _COMPARISONS[node.op.name](
                _unsigned_literal(left, constant_width),
                _unsigned_literal(right, constant_width),
            )
        width = next(
            (
                len(value) if isinstance(value, ClassicalRegister) else value.type.width
                for value in values
                if isinstance(value, ClassicalRegister)
                or (isinstance(value, expr.Expr) and value.type.kind is types.Uint)
            ),
            None,
        )
        if width is not None:
            # A raw comparison against a sized view or loop index uses its
            # authored width. An explicit unsigned cast supplies wider types.
            requires_fit = any(
                isinstance(operand, ast.IndexExpression) and _is_bit_view(operand)
                for operand in operands
            ) or any(
                isinstance(value, expr.Var) and value in self._active
                for value in values
            )
            for position, value in enumerate(values):
                if type(value) is int:
                    if value < 0 or (requires_fit and not _fits_uint(value, width)):
                        raise_from_node(
                            node,
                            "a comparison constant does not fit the unsigned operand width",
                        )
                    # Give a wider literal its exact width so Qiskit promotes
                    # the runtime operand instead of narrowing the comparison.
                    values[position] = _unsigned_literal(
                        value, max(width, value.bit_length())
                    )
        return _COMPARISONS[node.op.name](*values)

    def _resolve_signed_comparison(
        self,
        node: ast.BinaryExpression,
        resolved: tuple[tuple[ClassicalRegister | expr.Expr, int] | None, ...],
        context: State,
    ) -> expr.Expr:
        width = max(entry[1] for entry in resolved if entry is not None)
        values: list[ClassicalRegister | expr.Expr] = []
        for operand, entry in zip((node.lhs, node.rhs), resolved, strict=True):
            if entry is not None:
                bits, operand_width = entry
                value = _widen_signed_bits(bits, operand_width, width)
            elif (
                _is_integer_collection(operand, context)
                and isinstance(
                    unsigned := self._resolve_operand(operand, context), expr.Expr
                )
                and isinstance(unsigned.type, types.Uint)
                and unsigned.type.width < width
            ):
                # The wider signed type represents every value of this Uint.
                value = expr.cast(unsigned, types.Uint(width))
            else:
                constant, integer_type = self._resolve_integer_constant(
                    operand, context
                )
                if (
                    not isinstance(integer_type, import_types.Int)
                    or integer_type.size is not None
                    or not _fits_int(constant, width)
                ):
                    raise_from_node(
                        operand, "a comparison constant must fit the signed width"
                    )
                value = _unsigned_literal(_signed_bits(constant, width), width)
            values.append(value)
        if node.op.name not in ("==", "!="):
            # Flipping the sign bit places negatives before nonnegatives while
            # maintaining order within each half of the two's-complement range.
            sign_bit = 1 << (width - 1)
            mask = _unsigned_literal(sign_bit, width)
            values = [
                (
                    _unsigned_literal(value.value ^ sign_bit, width)
                    if isinstance(value, expr.Value) and type(value.value) is int
                    else expr.bit_xor(value, mask)
                )
                for value in values
            ]
        return _COMPARISONS[node.op.name](*values)


@cache
def _supports_uint_loop_variables() -> bool:
    variable = expr.Var.new("index", types.Uint(1))
    try:
        ForLoopOp((), variable, QuantumCircuit(inputs=[variable]))
    except CircuitError:
        return False
    return True


@cache
def _supports_uint_loop_captures() -> bool:
    index = expr.Var.new("index", types.Uint(1))
    outer = expr.Var.new("outer", types.Uint(1))
    circuit = QuantumCircuit()
    try:
        with circuit.for_loop((), outer):
            with circuit.for_loop((), index):
                with circuit.if_test(expr.equal(index, outer)):
                    pass
    except CircuitError:
        return False
    return True


@cache
def _loses_small_symbolic_phases() -> bool:
    parameter = Parameter("quport_phase_probe")
    values = {parameter: 0.0}
    return any(
        float(phase.bind(values)) == 0.0
        for phase in (parameter + 1e-15, 1e-15 + (parameter - parameter))
    )


def load_compatible_qasm3(
    source: str, *, required_comparisons: bool
) -> QuantumCircuit | None:
    """Apply compatibility for typed loops, scalar phases, and control flow."""
    if not all(
        callable(getattr(ConvertVisitor, attr, None))
        for attr in (
            "convert",
            "visit_ForInLoop",
            "_resolve_constant_int",
            "_resolve_generic",
            "_resolve_condition",
            "_resolve_angle",
            "visit_QuantumPhase",
        )
    ):
        return None
    try:
        program = openqasm3.parse(source)
    except QASM3ParsingError:
        return None
    classical_backing = _classical_backing_declaration(program, source)
    switches = (
        _exported_switches(program)
        if required_comparisons and "switch" in source
        else _ExportedSwitches(set(), {})
    )
    collector = _ControlFlowUsage(switches.selectors, source)
    collector.visit(program)
    if required_comparisons:
        switches.selectors.update(collector.direct_switches)
    selected = set(collector.typed_loop_uses) if required_comparisons else set()
    conditions = collector.conditions if required_comparisons else set()
    compound_conditions = (
        collector.compound_conditions if required_comparisons else set()
    )
    unused = collector.explicit_uint - collector.referenced
    unused_legacy_indices: set[int] = set()
    retry_unused_indices: set[int] = set()
    if unused and _supports_uint_loop_variables():
        if not _supports_uint_loop_captures():
            # A legacy unused index leaves the parent variables capturable.
            unused.difference_update(collector.capturing)
            retry_unused_indices = unused
        selected.update(unused)
    elif unused:
        unused_legacy_indices = unused
    has_phases = "gphase" in source
    has_gate_binding_candidate = any(
        isinstance(statement, ast.QuantumGateDefinition) and statement.arguments
        for statement in program.statements
    )
    preserve_phases = has_phases and _loses_small_symbolic_phases()
    ordered_phases, phase_groups, phase_bindings = (
        _phase_positions(program, source) if has_phases else (set(), {}, {})
    )
    if (
        not selected
        and not unused_legacy_indices
        and not has_phases
        and not has_gate_binding_candidate
        and not compound_conditions
        and not switches.selectors
        and not collector.register_view_operands
        and classical_backing is None
        and not collector.sized_integer_loops
        and not collector.duration_repaired
        and not collector.compound_durations
        and not collector.gate_math_arguments
        and not collector.gate_powers
        and not collector.typed_gate_modifiers
        and not collector.classical_storage
        and not collector.measurements
    ):
        return None
    conversion_errors = (
        ConversionError,
        CircuitError,
        AttributeError,
        IndexError,
        TypeError,
        ValueError,
        OverflowError,
        ZeroDivisionError,
    )
    materialized_indices: set[int] = set()
    make_converter = partial(
        _CompatibilityConverter,
        selected,
        conditions,
        compound_conditions,
        switches,
        runtime_float_inputs=collector.runtime_float_inputs,
        register_view_operands=collector.register_view_operands,
        classical_backing=classical_backing,
        unused_legacy_indices=unused_legacy_indices,
        unused_typed_indices=retry_unused_indices,
        materialized_indices=materialized_indices,
        preserve_phases=preserve_phases,
        ordered_phases=ordered_phases,
        phase_groups=phase_groups,
        phase_bindings=phase_bindings,
        exact_box_durations=collector.exact_box_durations,
        gate_math_arguments=collector.gate_math_arguments,
        reserved_local_names=frozenset(
            re.findall(rf"{_LOCAL_BINDING_PREFIX}\w*", source)
        ),
    )
    try:
        with _legacy_mcx_synthesis():
            while True:
                converter = make_converter()
                try:
                    state = converter.convert(program)
                except _MaterializeTypedLoop as retry:
                    if retry.loop_id in materialized_indices:
                        raise QASM3ImporterError(
                            "could not bind the typed loop index"
                        ) from retry
                    materialized_indices.add(retry.loop_id)
                except CircuitError:
                    if not retry_unused_indices:
                        raise
                    # The SDK can discover owned captures while building the
                    # body. An unused index retains its declared width without
                    # introducing a typed input.
                    selected.difference_update(retry_unused_indices)
                    unused_legacy_indices.update(retry_unused_indices)
                    retry_unused_indices = set()
                else:
                    break
    except conversion_errors:
        # Keep the ordinary importer diagnostic for unsupported input.
        return None
    if converter.declared_standalone_variables:
        from quport.pipeline import _preserve_loop_exit_operands

        state.circuit = _preserve_loop_exit_operands(
            state.circuit, standalone_only=True
        )
    has_divisor_sources = converter.remember_phase_divisor_sources(state.circuit)
    state.circuit = _restore_imported_unused_uint_declarations(
        state.circuit, converter.unused_uint_declarations
    )
    if converter.numeric_phase_repaired:
        # An old bundle can record the rounded entry phase from these same
        # statements, before the newer converter exposed a lost correction.
        from quport.distributed import _remember_rounded_qasm_phases

        try:
            with _legacy_mcx_synthesis():
                rounded = make_converter(exact_numeric=False).convert(program)
        except (*conversion_errors, _MaterializeTypedLoop):
            pass
        else:
            _remember_rounded_qasm_phases(state.circuit, rounded.circuit)
    repaired = (
        selected
        or converter.unused_uint_declarations
        or converter.phase_repaired
        or has_divisor_sources
        or converter.compound_condition_repaired
        or converter.register_view_repaired
        or converter.gate_order_repaired
        or converter.gate_binding_repaired
        or converter.gate_power_repaired
        or converter.typed_modifier_repaired
        or converter.classical_storage_repaired
        or switches.selectors
        or collector.duration_repaired
        or converter.duration_expression_repaired
        or collector.gate_math_arguments
    )
    return state.circuit if repaired else None
