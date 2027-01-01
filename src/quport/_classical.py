# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

import operator
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import isfinite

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
_INDEX_LOGIC_OPERATORS: dict[str, Callable[[int, int], int]] = {
    "LOGIC_AND": operator.and_,
    "LOGIC_OR": operator.or_,
}
_INDEX_COMPARISONS: dict[str, Callable[[int | float, int | float], bool]] = {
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


def _finite_float_literal(value: object) -> float | None:
    """Read a finite binary64 literal without rounding its stored payload."""
    if isinstance(value, float):
        binary = float.__float__(value)
    elif type(value) is int:
        # An explicitly Float-typed Qiskit literal can store an integer.
        try:
            binary = float(value)
        except OverflowError:
            return None
        if binary != value:
            return None
    else:
        return None
    return binary if isfinite(binary) else None


def _float_literal_value(node: expr.Expr) -> float | None:
    if isinstance(node, expr.Value) and node.type.kind is types.Float:
        return _finite_float_literal(node.value)
    return None


def _cast_float_index(value: float, width: int) -> int | None:
    if not width:
        return int(bool(value))
    index = int(value)
    return index if index >= 0 and index.bit_length() <= width else None


def _integral_float_index(value: object, width: int) -> int | None:
    """Prove a Float literal converts losslessly to a given unsigned width."""
    binary = _finite_float_literal(value)
    if binary is None or not binary.is_integer():
        return None
    return _cast_float_index(binary, width)


def _valid_index_binary_types(
    operator_name: str, result: int | None, left: int | None, right: int | None
) -> bool:
    """Check binary operand widths, where zero denotes Bool and None is unsupported."""
    if result is None or left is None or right is None:
        return False
    if operator_name in _SHIFT_OPERATORS:
        return result == left > 0 and right > 0
    if operator_name in _INDEX_LOGIC_OPERATORS:
        return result == left == right == 0
    if operator_name in _INDEX_COMPARISONS:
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
    if (logic := _INDEX_LOGIC_OPERATORS.get(operator_name)) is not None:
        return logic(left, right)
    if (compare := _INDEX_COMPARISONS.get(operator_name)) is not None:
        return int(compare(left, right))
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


def _constant_index_value(
    node: expr.Expr, index_bits: int, *, fold_float_selectors: bool = False
) -> int | None:
    """Recover literal indices and Boolean selectors through typed operations."""
    pending = [(node, False)]
    values: list[int] = []
    while pending:
        current, operands_ready = pending.pop()
        if isinstance(current, expr.Cast):
            width = _index_bit_width(current.type)
            if width is None:
                return None
            operand = current.operand
            if not current.implicit and operand.type.kind is types.Float:
                if fold_float_selectors:
                    literal = _float_literal_value(operand)
                    if literal is None:
                        return None
                    value = _cast_float_index(literal, width)
                elif width and isinstance(operand, expr.Value):
                    # Register access records only use lossless Float casts.
                    value = _integral_float_index(operand.value, width)
                else:
                    return None
            elif operands_ready:
                value = _cast_index_value(
                    values.pop(), width, implicit=current.implicit
                )
            else:
                pending.extend(((current, True), (operand, False)))
                continue
        elif isinstance(current, expr.Value):
            literal = current.value
            if (
                current.type.kind is types.Bool
                and type(literal) in (bool, int)
                and literal in (0, 1)
            ):
                value = int(bool(literal))
            elif (
                isinstance(current.type, types.Uint)
                and type(literal) is int
                and literal >= 0
                and literal.bit_length() <= current.type.width
            ):
                value = literal
            else:
                return None
        elif isinstance(current, expr.Index):
            width = _index_bit_width(current.target.type)
            if (
                current.type.kind is not types.Bool
                or not width
                or not _index_bit_width(current.index.type)
            ):
                return None
            if not operands_ready:
                pending.extend(
                    ((current, True), (current.index, False), (current.target, False))
                )
                continue
            offset = values.pop()
            word = values.pop()
            if not 0 <= offset < width:
                return None
            value = (word >> offset) & 1
        elif isinstance(current, expr.Unary):
            if current.type != current.operand.type or current.type.kind not in (
                types.Bool,
                types.Uint,
            ):
                return None
            if not operands_ready:
                pending.extend(((current, True), (current.operand, False)))
                continue
            width = current.type.width if isinstance(current.type, types.Uint) else None
            value = _negated_index_value(
                current.op.name, values.pop(), width, index_bits
            )
        elif isinstance(current, expr.Binary):
            operator_name = current.op.name
            width = _index_bit_width(current.type)
            if (
                fold_float_selectors
                and width == 0
                and current.left.type.kind is types.Float
                and current.right.type.kind is types.Float
                and (compare := _INDEX_COMPARISONS.get(operator_name)) is not None
            ):
                float_left = _float_literal_value(current.left)
                float_right = _float_literal_value(current.right)
                if float_left is None or float_right is None:
                    return None
                values.append(int(compare(float_left, float_right)))
                continue
            if not _valid_index_binary_types(
                operator_name,
                width,
                _index_bit_width(current.left.type),
                _index_bit_width(current.right.type),
            ):
                return None
            if not operands_ready:
                pending.extend(
                    ((current, True), (current.right, False), (current.left, False))
                )
                continue
            right = values.pop()
            left = values.pop()
            value = _binary_index_value(operator_name, left, right, width, index_bits)
        else:
            return None
        if value is None:
            return None
        values.append(value)
    return values[0]


def iter_expression_wires(
    node: expr.Expr, *, narrow_register_indices: bool = True
) -> Iterator[Clbit | expr.Var]:
    """Yield classical wires read by an expression in authored order."""
    pending = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, expr.Cast | expr.Unary):
            pending.append(current.operand)
        elif isinstance(current, expr.Binary):
            pending.extend((current.right, current.left))
        elif isinstance(current, expr.Index):
            if (
                narrow_register_indices
                and isinstance(current.target, expr.Var)
                and isinstance(current.target.var, ClassicalRegister)
                and isinstance(current.index.type, types.Uint)
            ):
                register = current.target.var
                index = _constant_index_value(
                    current.index, (len(register) - 1).bit_length()
                )
                if index is not None and index < len(register):
                    # A constant register index reads the selected bit only.
                    yield register[index]
                    continue
            pending.extend((current.index, current.target))
        else:
            for variable in expr.iter_vars(current):
                if isinstance(variable.var, Clbit):
                    yield variable.var
                elif isinstance(variable.var, ClassicalRegister):
                    yield from variable.var
                else:
                    yield variable
