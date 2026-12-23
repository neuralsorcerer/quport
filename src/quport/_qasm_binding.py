# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import chain, islice, permutations, product
from math import frexp, isfinite, ldexp
from typing import Any

from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter, ParameterExpression
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import GlobalPhaseGate

_MAX_TRACE_NODES = 8192
_MAX_TRACE_DEPTH = 64
_MAX_LITERALS = 24
_MAX_REBINDS = 80
_MAX_TWO_INPUT_VALUES = 8


def _recognized_numeric(value: object) -> int | float | None:
    if type(value) is int and value.bit_length() <= 63:
        return value
    if type(value) is float and isfinite(value):
        return value
    return None


def _number_key(value: int | float) -> tuple[str, int | str]:
    return ("float", value.hex()) if type(value) is float else ("int", int(value))


def _replay_opcode(record: Any) -> str:
    opcode = record.op
    return getattr(opcode, "name", None) or str(opcode).rpartition(".")[2]


def _parameters(arguments: Sequence[object]) -> set[Parameter]:
    return {
        parameter
        for argument in arguments
        if isinstance(argument, ParameterExpression)
        for parameter in argument.parameters
    }


def _primitive_body(circuit: QuantumCircuit, width: int) -> bool:
    return (
        circuit.num_qubits == width
        and not circuit.num_clbits
        and not circuit.num_vars
        and not circuit.num_stretches
        and len(circuit.data) <= _MAX_TRACE_NODES
        and all(
            item.is_standard_gate() or type(item.operation) is GlobalPhaseGate
            for item in circuit.data
        )
    )


def _raw_operation_signature(operation: Gate) -> tuple[object, ...]:
    """Keep exact local opcode, parameter, wire and post-binding history."""
    remaining = _MAX_TRACE_NODES

    def value(argument: object, depth: int = 0) -> tuple[object, ...]:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > _MAX_TRACE_DEPTH:
            raise ValueError("bound gate replay exceeds proof bounds")
        if argument is None:
            return ("pop",)
        if isinstance(argument, Parameter):
            return ("parameter", argument)
        number = _recognized_numeric(argument)
        if number is not None:
            return _number_key(number)
        if not isinstance(argument, ParameterExpression):
            raise ValueError("unsupported gate operand")
        replay = argument._qpy_replay
        if not isinstance(replay, (tuple, list)) or len(replay) > remaining:
            raise ValueError("unverifiable gate replay")
        if not replay and not argument.parameters:
            number = _recognized_numeric(float(argument))
            if number is not None:
                return _number_key(number)
        if not replay:
            raise ValueError("missing parameterized replay")
        records = []
        for item in replay:
            opcode = _replay_opcode(item)
            bindings = getattr(item, "binds", None)
            operands: tuple[object, ...]
            if isinstance(bindings, Mapping):
                if len(bindings) > remaining:
                    raise ValueError("bound gate replay exceeds proof bounds")
                operands = tuple(
                    (value(before, depth + 1), value(after, depth + 1))
                    for before, after in bindings.items()
                )
            else:
                operands = (value(item.lhs, depth + 1), value(item.rhs, depth + 1))
            records.append((opcode, operands))
        # Legacy parameter bindings retain the replay dict by reference. The
        # immutable backend result catches a changed or stale substitution.
        legacy = hasattr(argument, "_symbol_expr")
        snapshot = argument.sympify() if legacy else None
        return (
            "expression",
            frozenset(argument.parameters),
            tuple(records),
            snapshot,
        )

    body = operation.definition
    if body is None:
        raise ValueError("missing gate definition")
    return (
        tuple(value(parameter) for parameter in operation.params),
        value(body.global_phase),
        tuple(
            (
                item.operation.base_class,
                item.operation.name,
                tuple(body.find_bit(qubit).index for qubit in item.qubits),
                tuple(value(operand) for operand in item.operation.params),
            )
            for item in body.data
        ),
    )


def _replay_records(arguments: Iterable[object]) -> Iterable[Any]:
    """Visit at most a bounded number of native replay records."""
    pending = list(arguments)
    seen: dict[int, ParameterExpression] = {}
    remaining = _MAX_TRACE_NODES
    while pending and remaining:
        argument = pending.pop()
        remaining -= 1
        if (
            not isinstance(argument, ParameterExpression)
            or isinstance(argument, Parameter)
            or id(argument) in seen
        ):
            continue
        seen[id(argument)] = argument
        replay = argument._qpy_replay
        if not isinstance(replay, (tuple, list)) or len(replay) > remaining:
            return
        for record in replay:
            remaining -= 1
            yield record
            bindings = getattr(record, "binds", None)
            if isinstance(bindings, Mapping):
                if len(bindings) > remaining:
                    return
                pending.extend(bindings.values())
            else:
                pending.extend((record.lhs, record.rhs))


def _candidate_bindings(
    original_args: Sequence[object], current: Gate, parameter: Parameter
) -> Iterable[int | float]:
    primary: dict[tuple[str, int | str], int | float] = {}
    literals: dict[tuple[str, int | str], int | float] = {}

    def remember(
        value: object, choices: dict[tuple[str, int | str], int | float]
    ) -> None:
        if (number := _recognized_numeric(value)) is not None:
            choices.setdefault(_number_key(number), number)

    matching = []
    for original, active in zip(original_args, current.params, strict=True):
        if (
            not isinstance(original, ParameterExpression)
            or parameter not in original.parameters
        ):
            continue
        if isinstance(original, Parameter) and original == parameter:
            remember(active, primary)
        remember(active, literals)
        matching.append(active)
    body = current.definition
    if body is None:
        return
    for item in _replay_records(
        [
            *(angle for node in body.data for angle in node.operation.params),
            *matching,
        ]
    ):
        bindings = getattr(item, "binds", None)
        if isinstance(bindings, Mapping):
            if parameter in bindings:
                remember(bindings[parameter], primary)
            continue
        remember(item.lhs, literals)
        remember(item.rhs, literals)
        if len(literals) >= _MAX_LITERALS:
            break

    # Qiskit versions with an accelerated binder can fold a sign or a scale
    # into the result. Numeric candidates have no authority without an exact
    # replay match after re-running the original binding below.
    choices = dict(primary)
    for number in literals.values():
        remember(number, choices)
        remember(-number, choices)
    for zero in (0.0, -0.0, 0):
        remember(zero, choices)
    scales = set()
    for item in _replay_records(original_args):
        if _replay_opcode(item) not in {"DIV", "MUL", "RDIV"}:
            continue
        for operand in (item.lhs, item.rhs):
            if (factor := _recognized_numeric(operand)) is not None:
                fraction, exponent = frexp(factor)
                if abs(fraction) == 0.5 and 0 < abs(exponent - 1) <= 32:
                    scales.add(exponent - 1)
    for number in literals.values():
        for exponent in sorted(scales | {-scale for scale in scales}, key=abs):
            try:
                guess = ldexp(float(number), exponent)
                # Try only an exactly reversible dyadic arithmetic candidate.
                if isfinite(guess) and ldexp(guess, -exponent) == number:
                    remember(guess, choices)
            except OverflowError:
                continue
            if len(choices) >= _MAX_REBINDS:
                break
        if len(choices) >= _MAX_REBINDS:
            break
    yield from choices.values()


def _prove_partial_numeric_binding(
    original_args: Sequence[object],
    original_definition: QuantumCircuit,
    current: Gate,
    *,
    recorded: tuple[tuple[Parameter, int | float], ...] = (),
) -> tuple[tuple[Parameter, int | float], ...] | None:
    """Recover a supported numeric bind by re-executing the original SDK stage."""
    actual = current.definition
    if (
        type(current) is not Gate
        or actual is None
        or len(current.params) != len(original_args)
        or not _primitive_body(original_definition, current.num_qubits)
        or not _primitive_body(actual, current.num_qubits)
    ):
        return None
    original_parameters = _parameters(original_args)
    remaining_parameters = _parameters(current.params)
    if not remaining_parameters or not remaining_parameters < original_parameters:
        return None
    missing = original_parameters - remaining_parameters
    eliminated = tuple(sorted(missing, key=lambda parameter: parameter.name))
    if not 1 <= len(eliminated) <= 2:
        return None
    try:
        observed = _raw_operation_signature(current)
        limit = _MAX_REBINDS if len(eliminated) == 1 else _MAX_TWO_INPUT_VALUES
        pools = [
            tuple(islice(_candidate_bindings(original_args, current, parameter), limit))
            for parameter in eliminated
        ]
        inferred = (
            ordered
            for combination in product(*pools)
            for ordered in permutations(zip(eliminated, combination, strict=True))
        )
        # Prefer the actual serialized literals, even when the SDK folds two
        # distinct candidate values to the same result. Still prove the bind.
        known = (
            (recorded,)
            if len(recorded) == len(missing)
            and {parameter for parameter, _ in recorded} == missing
            else ()
        )
        original = Gate(current.name, current.num_qubits, list(original_args))
        original.definition = original_definition.copy()
        fragment = QuantumCircuit(current.num_qubits)
        fragment.append(original, range(fragment.num_qubits))
        for ordered in chain(known, inferred):
            try:
                rebound = fragment.assign_parameters(dict(ordered))
                gate = rebound.data[0].operation
                if _raw_operation_signature(gate) == observed:
                    return ordered
            except (
                ArithmeticError,
                CircuitError,
                KeyError,
                RuntimeError,
                ValueError,
            ):
                continue
    except (ArithmeticError, CircuitError, KeyError, RuntimeError, ValueError):
        return None
    return None
