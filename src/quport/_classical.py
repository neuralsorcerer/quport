# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

import operator
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from qiskit.circuit import ClassicalRegister, Clbit, Parameter
from qiskit.circuit.classical import expr, types

_INDEX_BITWISE_OPERATORS: dict[str, Callable[[int, int], int]] = {
    "BIT_AND": operator.and_,
    "BIT_OR": operator.or_,
    "BIT_XOR": operator.xor,
}
_INDEX_ARITHMETIC_OPERATORS: dict[str, Callable[[int, int], int]] = {
    "ADD": operator.add,
    "SUB": operator.sub,
    "MUL": operator.mul,
    "DIV": operator.floordiv,
}
_INDEX_SAME_WIDTH_OPERATORS = (
    _INDEX_BITWISE_OPERATORS.keys() | _INDEX_ARITHMETIC_OPERATORS.keys()
)
_SHIFT_OPERATORS = ("SHIFT_LEFT", "SHIFT_RIGHT")


@dataclass(frozen=True, slots=True)
class _UnusedUintDeclaration:
    """An unused unsigned loop declaration lowered to a legacy parameter."""

    index: Parameter
    values: range | tuple[int, ...]
    width: int


def _negated_index_value(
    operator_name: str, value: int, width: int | None, index_bits: int
) -> int | None:
    if width is None:
        return int(not value) if operator_name in ("BIT_NOT", "LOGIC_NOT") else None
    if operator_name != "BIT_NOT" or width > max(index_bits, value.bit_length()):
        # A new high bit outside the register's index range cannot prove a
        # dependency. Avoid allocating a mask based only on the cast width.
        return None
    return value ^ ((1 << width) - 1)


def _shifted_index_value(
    operator_name: str, value: int, distance: int, width: int, index_bits: int
) -> int | None:
    value_bits = value.bit_length()
    if operator_name == "SHIFT_RIGHT":
        return value >> distance if distance < value_bits else 0
    if distance >= width or not value:
        return 0
    # Only the low bits of the input survive. Bound intermediate allocations
    # by the input value and the width needed to address the target register.
    retained = width - distance
    if retained < value_bits:
        value &= (1 << retained) - 1
    if not value:
        return 0
    if value.bit_length() + distance > max(index_bits, value_bits):
        return None
    return value << distance


def _binary_index_value(
    operator_name: str, left: int, right: int, width: int | None, index_bits: int
) -> int | None:
    if (bitwise := _INDEX_BITWISE_OPERATORS.get(operator_name)) is not None:
        return bitwise(left, right)
    if width is None:
        return None
    if operator_name in _SHIFT_OPERATORS:
        return _shifted_index_value(operator_name, left, right, width, index_bits)
    if operator_name == "DIV" and not right:
        return None
    arithmetic = _INDEX_ARITHMETIC_OPERATORS.get(operator_name)
    if arithmetic is None:
        return None
    value = arithmetic(left, right)
    if value >= 0 and value.bit_length() <= width:
        return value
    if value < 0 and width > max(index_bits, left.bit_length(), right.bit_length()):
        # Unsigned underflow would add high bits beyond the index range.
        return None
    return value & ((1 << width) - 1)


def _constant_index_value(node: expr.Expr, index_bits: int) -> int | None:
    """Recover literal indices through typed Boolean and unsigned operations."""
    if isinstance(node, expr.Cast):
        value = _constant_index_value(node.operand, index_bits)
        if value is not None and node.type.kind is types.Bool:
            return int(value != 0)
    elif isinstance(node, expr.Value):
        value = node.value
        if (
            node.type.kind is types.Bool
            and type(value) in (bool, int)
            and value in (0, 1)
        ):
            return int(bool(value))
    elif isinstance(node, expr.Unary):
        if node.type != node.operand.type or node.type.kind not in (
            types.Bool,
            types.Uint,
        ):
            return None
        operand = _constant_index_value(node.operand, index_bits)
        width = node.type.width if isinstance(node.type, types.Uint) else None
        if operand is not None:
            return _negated_index_value(node.op.name, operand, width, index_bits)
        return None
    elif isinstance(node, expr.Binary):
        operator_name = node.op.name
        if node.left.type != node.type:
            return None
        if operator_name in _SHIFT_OPERATORS:
            if not isinstance(node.type, types.Uint) or not isinstance(
                node.right.type, types.Uint
            ):
                return None
        elif (
            operator_name not in _INDEX_SAME_WIDTH_OPERATORS
            or node.right.type != node.type
        ):
            return None
        left = _constant_index_value(node.left, index_bits)
        right = _constant_index_value(node.right, index_bits)
        if left is None or right is None:
            return None
        width = node.type.width if isinstance(node.type, types.Uint) else None
        return _binary_index_value(operator_name, left, right, width, index_bits)
    else:
        return None
    if (
        isinstance(node.type, types.Uint)
        and type(value) is int
        and value >= 0
        and value.bit_length() <= node.type.width
    ):
        return value
    return None


def iter_expression_wires(node: expr.Expr) -> Iterator[Clbit | expr.Var]:
    """Yield classical wires read by an expression, including standalone variables."""
    if isinstance(node, (expr.Cast, expr.Unary)):
        yield from iter_expression_wires(node.operand)
    elif isinstance(node, expr.Binary):
        yield from iter_expression_wires(node.left)
        yield from iter_expression_wires(node.right)
    elif isinstance(node, expr.Index):
        if (
            isinstance(node.target, expr.Var)
            and isinstance(node.target.var, ClassicalRegister)
            and isinstance(node.index.type, types.Uint)
        ):
            register = node.target.var
            index = _constant_index_value(node.index, (len(register) - 1).bit_length())
            if index is not None and index < len(register):
                # A constant register index reads the selected bit only.
                yield register[index]
                return
        yield from iter_expression_wires(node.target)
        yield from iter_expression_wires(node.index)
    else:
        for variable in expr.iter_vars(node):
            if isinstance(variable.var, Clbit):
                yield variable.var
            elif isinstance(variable.var, ClassicalRegister):
                yield from variable.var
            else:
                yield variable
