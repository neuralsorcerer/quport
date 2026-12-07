# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility for the optional OpenQASM importer."""

from __future__ import annotations

from functools import cache

import openqasm3
from openqasm3 import ast
from openqasm3.parser import QASM3ParsingError
from openqasm3.visitor import QASMVisitor
from qiskit import QuantumCircuit
from qiskit.circuit import CircuitError, ForLoopOp
from qiskit.circuit.classical import expr, types
from qiskit.qasm3.exceptions import QASM3ImporterError
from qiskit_qasm3_import import ConversionError
from qiskit_qasm3_import import types as import_types
from qiskit_qasm3_import.converter import ConvertVisitor
from qiskit_qasm3_import.data import Scope, Symbol
from qiskit_qasm3_import.exceptions import raise_from_node
from qiskit_qasm3_import.state import LocalScope, State

_COMPARISONS = {
    "==": expr.equal,
    "!=": expr.not_equal,
    "<": expr.less,
    "<=": expr.less_equal,
    ">": expr.greater,
    ">=": expr.greater_equal,
}


def _comparison_operands(
    node: ast.Expression,
) -> tuple[ast.Expression, ast.Expression] | None:
    if (
        isinstance(node, ast.BinaryExpression)
        and node.op.name in _COMPARISONS
        and isinstance(node.lhs, (ast.Identifier, ast.IntegerLiteral))
        and isinstance(node.rhs, (ast.Identifier, ast.IntegerLiteral))
    ):
        return node.lhs, node.rhs
    return None


class _ConditionLoops(QASMVisitor):
    """Find loops whose indices need to be real-time classical variables."""

    def __init__(self) -> None:
        self.selected: set[int] = set()
        self._binders: dict[str, ast.ForInLoop | None] = {}

    def visit_ForInLoop(self, node: ast.ForInLoop) -> None:
        name = node.identifier.name
        previous = self._binders.get(name)
        self._binders[name] = (
            node
            if isinstance(node.type, ast.UintType) and node.type.size is not None
            else None
        )
        for statement in node.block:
            self.visit(statement)
        self._binders[name] = previous

    def visit_BranchingStatement(self, node: ast.BranchingStatement) -> None:
        self._select(node.condition)
        self.generic_visit(node)

    def visit_WhileLoop(self, node: ast.WhileLoop) -> None:
        self._select(node.while_condition)
        self.generic_visit(node)

    def _select(self, condition: ast.Expression) -> None:
        for operand in _comparison_operands(condition) or ():
            if isinstance(operand, ast.Identifier):
                binder = self._binders.get(operand.name)
                if binder is not None:
                    self.selected.add(id(binder))


def _fits_uint(value: int, width: int) -> bool:
    return value >= 0 and value.bit_length() <= width


class _UintLoopConverter(ConvertVisitor):
    def __init__(self, selected: set[int]) -> None:
        super().__init__()
        self._selected = selected

    def visit_ForInLoop(self, node: ast.ForInLoop, context: State) -> State:
        if id(node) not in self._selected:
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
        if width <= 0 or any(not _fits_uint(value, width) for value in bounds):
            raise_from_node(
                node, "a loop value does not fit its declared unsigned width"
            )
        if not _supports_uint_loop_variables():
            raise QASM3ImporterError(
                "This Qiskit version cannot represent unsigned loop variables in classical conditions."
            )

        name = node.identifier.name
        variable = expr.Var.new(name, types.Uint(width))
        with context.circuit.for_loop(indexset, variable):
            with LocalScope(context) as inner:
                inner.symbol_table.insert(
                    Symbol(
                        name, variable, import_types.Uint(size=width), Scope.LOCAL, node
                    )
                )
                for statement in node.block:
                    self.visit(statement, inner)
        return context

    def _resolve_condition(self, node: ast.Expression, context: State) -> object:
        operands = _comparison_operands(node)
        if operands is not None:
            left, right = (
                self._resolve_generic(operand, context, strict=True)[0]
                for operand in operands
            )
            variables = [
                value for value in (left, right) if isinstance(value, expr.Var)
            ]
            if variables:
                width = variables[0].type.width
                values = []
                for value in (left, right):
                    if isinstance(value, expr.Var):
                        values.append(value)
                    elif type(value) is int and _fits_uint(value, width):
                        values.append(expr.Value(value, types.Uint(width)))
                    else:
                        raise_from_node(
                            node,
                            "a comparison operand does not fit the loop variable type",
                        )
                return _COMPARISONS[node.op.name](*values)
        return super()._resolve_condition(node, context)


@cache
def _supports_uint_loop_variables() -> bool:
    variable = expr.Var.new("index", types.Uint(1))
    try:
        ForLoopOp((), variable, QuantumCircuit(inputs=[variable]))
    except CircuitError:
        return False
    return True


def load_uint_loop_qasm(source: str) -> QuantumCircuit | None:
    """Load supported typed-loop comparisons after the ordinary importer fails."""
    if not all(
        callable(getattr(ConvertVisitor, attr, None))
        for attr in (
            "convert",
            "visit_ForInLoop",
            "_resolve_constant_int",
            "_resolve_generic",
            "_resolve_condition",
        )
    ):
        return None
    try:
        program = openqasm3.parse(source)
    except QASM3ParsingError:
        return None
    collector = _ConditionLoops()
    collector.visit(program)
    if not collector.selected:
        return None
    try:
        return _UintLoopConverter(collector.selected).convert(program).circuit
    except (
        ConversionError,
        CircuitError,
        AttributeError,
        TypeError,
        ValueError,
        OverflowError,
    ):
        # Keep the ordinary importer diagnostic for unsupported input.
        return None
