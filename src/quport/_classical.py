# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

import operator
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from qiskit import QuantumCircuit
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
_INDEX_BOOLEAN_OPERATORS: dict[str, Callable[[int, int], int]] = {
    "LOGIC_AND": operator.and_,
    "LOGIC_OR": operator.or_,
    "EQUAL": operator.eq,
    "NOT_EQUAL": operator.ne,
    "LESS": operator.lt,
    "LESS_EQUAL": operator.le,
    "GREATER": operator.gt,
    "GREATER_EQUAL": operator.ge,
}
_SHIFT_OPERATORS = ("SHIFT_LEFT", "SHIFT_RIGHT")
_WORD_BITS = 64


@dataclass(frozen=True, slots=True)
class _UnusedUintDeclaration:
    """An unused unsigned loop declaration lowered to a legacy parameter."""

    index: Parameter
    values: range | tuple[int, ...]
    width: int

    def bind(self) -> Parameter:
        """Attach the proof to the binder that packed scopes can retain."""
        index = _DeclaredUnusedUintIndex(self.index.name, uuid=self.index.uuid)
        index.declaration = self
        return index


class _DeclaredUnusedUintIndex(Parameter):
    __slots__ = ("declaration",)

    declaration: _UnusedUintDeclaration


def _unused_uint_loop_declaration(
    index: Parameter | expr.Var | None,
    values: range | tuple[int, ...],
    body: QuantumCircuit,
) -> _UnusedUintDeclaration | None:
    """Read a proof only when the same binder and iteration set are still unused."""
    if not isinstance(index, Parameter) or index in body.parameters:
        return None
    proof = (
        getattr(index, "declaration", None)
        if isinstance(index, _DeclaredUnusedUintIndex)
        else getattr(body, "_quport_unused_uint_declaration", None)
    )
    if isinstance(proof, _UnusedUintDeclaration) and (
        proof.index == index and proof.values == values
    ):
        return proof
    return None


def _negated_index_value(
    operator_name: str, value: int, width: int | None, index_bits: int
) -> int | None:
    if width is None:
        return int(not value) if operator_name in ("BIT_NOT", "LOGIC_NOT") else None
    if operator_name != "BIT_NOT" or width > max(
        _WORD_BITS, index_bits, value.bit_length()
    ):
        # Retain small intermediate values that can later be narrowed.
        # Avoid allocating a large mask based only on the cast width.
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
    # Only the low bits of the input survive. Retain word-sized intermediates
    # and bound larger allocations by the input and target register width.
    retained = width - distance
    if retained < value_bits:
        value &= (1 << retained) - 1
    if not value:
        return 0
    if value.bit_length() + distance > max(_WORD_BITS, index_bits, value_bits):
        return None
    return value << distance


def _index_bit_width(value_type: types.Type) -> int | None:
    if isinstance(value_type, types.Uint):
        return int(value_type.width)
    return 0 if value_type.kind is types.Bool else None


def _cast_index_value(value: int | None, width: int, *, implicit: bool) -> int | None:
    if value is None:
        return None
    if not width:
        return int(value != 0)
    if value.bit_length() <= width:
        return value
    # Only an explicit cast may discard high bits. The mask is smaller than
    # the value already evaluated, even for casts declaring very wide types.
    return None if implicit else value & ((1 << width) - 1)


def _integral_float_index(value: object, width: int) -> int | None:
    """Prove a Float literal converts losslessly to a given unsigned width."""
    if isinstance(value, float):
        binary = float.__float__(value)
        if not binary.is_integer():
            return None
        index = int(binary)
    elif type(value) is int:
        # An explicitly Float-typed Qiskit literal can store an integer.
        try:
            if float(value) != value:
                return None
        except OverflowError:
            return None
        index = value
    else:
        return None
    return index if index >= 0 and index.bit_length() <= width else None


def _valid_index_binary_types(
    operator_name: str, result: int | None, left: int | None, right: int | None
) -> bool:
    """Check binary operand widths, where zero denotes Bool and None is unsupported."""
    if result is None or left is None or right is None:
        return False
    if operator_name in _SHIFT_OPERATORS:
        return result == left > 0 and right > 0
    if operator_name in ("LOGIC_AND", "LOGIC_OR"):
        return result == left == right == 0
    if operator_name in _INDEX_BOOLEAN_OPERATORS:
        return (
            result == 0
            and left == right
            and (left > 0 or operator_name in ("EQUAL", "NOT_EQUAL"))
        )
    return result == left == right and (
        operator_name in _INDEX_BITWISE_OPERATORS
        or (result > 0 and operator_name in _INDEX_ARITHMETIC_OPERATORS)
    )


def _binary_index_value(
    operator_name: str, left: int, right: int, width: int | None, index_bits: int
) -> int | None:
    if (bitwise := _INDEX_BITWISE_OPERATORS.get(operator_name)) is not None:
        return bitwise(left, right)
    if (boolean := _INDEX_BOOLEAN_OPERATORS.get(operator_name)) is not None:
        return int(boolean(left, right))
    if not width:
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
    if value < 0 and width > max(
        _WORD_BITS, index_bits, left.bit_length(), right.bit_length()
    ):
        # Unsigned underflow would add high bits beyond the index range.
        return None
    return value & ((1 << width) - 1)


def _constant_index_value(node: expr.Expr, index_bits: int) -> int | None:
    """Recover literal indices through typed Boolean and unsigned operations."""
    if isinstance(node, expr.Cast):
        width = _index_bit_width(node.type)
        if width is None:
            return None
        operand = node.operand
        if (
            width
            and not node.implicit
            and isinstance(operand, expr.Value)
            and operand.type.kind is types.Float
        ):
            return _integral_float_index(operand.value, width)
        return _cast_index_value(
            _constant_index_value(operand, index_bits),
            width,
            implicit=node.implicit,
        )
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
        width = _index_bit_width(node.type)
        if not _valid_index_binary_types(
            operator_name,
            width,
            _index_bit_width(node.left.type),
            _index_bit_width(node.right.type),
        ):
            return None
        left = _constant_index_value(node.left, index_bits)
        right = _constant_index_value(node.right, index_bits)
        if left is None or right is None:
            return None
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
