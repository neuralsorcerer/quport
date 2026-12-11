# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterator
from dataclasses import dataclass

from qiskit.circuit import ClassicalRegister, Clbit, Parameter
from qiskit.circuit.classical import expr, types


@dataclass(frozen=True, slots=True)
class _UnusedUintDeclaration:
    """An unused unsigned loop declaration lowered to a legacy parameter."""

    index: Parameter
    values: range | tuple[int, ...]
    width: int


def _constant_uint(node: expr.Expr) -> int | None:
    """Recover an unsigned literal through casts that preserve its value."""
    if not isinstance(node.type, types.Uint):
        return None
    if isinstance(node, expr.Cast):
        value = _constant_uint(node.operand)
    elif isinstance(node, expr.Value):
        value = node.value
    else:
        return None
    if type(value) is int and value >= 0 and value.bit_length() <= node.type.width:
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
            and (index := _constant_uint(node.index)) is not None
            and index < len(node.target.var)
        ):
            # A constant register index reads the selected bit only.
            yield node.target.var[index]
        else:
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
