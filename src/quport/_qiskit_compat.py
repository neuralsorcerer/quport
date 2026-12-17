# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility for supported Qiskit releases."""

import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from fractions import Fraction
from sys import float_info

from qiskit import QuantumCircuit
from qiskit.circuit import (
    AnnotatedOperation,
    BoxOp,
    BreakLoopOp,
    CircuitInstruction,
    Clbit,
    ContinueLoopOp,
    ControlFlowOp,
    Delay,
    ForLoopOp,
    Gate,
    Instruction,
    Parameter,
    ParameterExpression,
    Qubit,
    Store,
    WhileLoopOp,
)
from qiskit.circuit._classical_resource_map import VariableMapper
from qiskit.circuit.classical import expr
from qiskit.circuit.library import GlobalPhaseGate
from qiskit.utils.units import apply_prefix


def _may_exit_control_scope(operation: object) -> bool:
    """Whether an instruction can exit the current body before its next item."""
    if isinstance(operation, BreakLoopOp | ContinueLoopOp):
        return True
    return (
        isinstance(operation, ControlFlowOp)
        and not isinstance(operation, ForLoopOp | WhileLoopOp)
        and any(
            _may_exit_control_scope(instruction.operation)
            for block in operation.blocks
            for instruction in block.data
        )
    )


def _written_scope_vars(
    circuit: QuantumCircuit, *, include_open_locals: bool = False
) -> tuple[expr.Var, ...]:
    """Find standalone writes visible here, or include locals outside nested loops."""
    variables: dict[expr.Var, None] = {}
    pending = [circuit]
    while pending:
        for item in pending.pop().data:
            operation = item.operation
            if isinstance(operation, Store):
                target = operation.lvalue
                while isinstance(target, expr.Index):
                    target = target.target
                if (
                    isinstance(target, expr.Var)
                    and target.standalone
                    and (include_open_locals or circuit.has_var(target))
                ):
                    variables[target] = None
            elif isinstance(operation, ControlFlowOp):
                if not include_open_locals or not isinstance(
                    operation, ForLoopOp | WhileLoopOp
                ):
                    pending.extend(operation.blocks)
    return tuple(variables)


def _rename_shadowing_scope_identifiers(
    block: QuantumCircuit, variables: tuple[expr.Var, ...]
) -> QuantumCircuit:
    """Make room to capture an outer variable without changing local references."""
    names = {var.name for var in variables}
    shadows = [
        identifier
        for identifier in (
            *block.iter_declared_vars(),
            *block.iter_declared_stretches(),
        )
        if identifier.name in names
    ]
    if not shadows:
        return block

    pending = [block]
    while pending:
        scope = pending.pop()
        names.update(
            item.name
            for items in (
                scope.iter_vars(),
                scope.iter_stretches(),
                scope.qregs,
                scope.cregs,
                scope.parameters,
            )
            for item in items
        )
        for item in scope.data:
            operation = item.operation
            if isinstance(operation, ForLoopOp) and operation.params[1] is not None:
                names.add(operation.params[1].name)
            if isinstance(operation, ControlFlowOp):
                pending.extend(operation.blocks)

    replacements: dict[expr.Var | expr.Stretch, expr.Var | expr.Stretch] = {}
    index = 0
    for identifier in shadows:
        kind = "var" if isinstance(identifier, expr.Var) else "stretch"
        while (name := f"quport_local_{kind}{index}") in names:
            index += 1
        names.add(name)
        replacements[identifier] = (
            expr.Var.new(name, identifier.type)
            if isinstance(identifier, expr.Var)
            else expr.Stretch.new(name)
        )
    return _compose_renamed_scope_identifiers(block, replacements)


def _compose_renamed_scope_identifiers(
    block: QuantumCircuit,
    replacements: Mapping[expr.Var | expr.Stretch, expr.Var | expr.Stretch],
) -> QuantumCircuit:
    """Compose local references while preserving independent loop inputs."""
    from .distributed import _carry_unused_uint_loop_declaration

    # Durations contain only constant expressions, including stretches.
    # Qiskit compose leaves Box durations untouched and some releases also
    # leave Delay durations untouched even when moving their declarations.
    duration_mapper = VariableMapper((), {}, replacements)

    def is_closed_loop(operation: Instruction) -> bool:
        return isinstance(operation, ForLoopOp) and operation.params[1] in replacements

    def mask_closed_loops(source: QuantumCircuit) -> QuantumCircuit:
        updates = {}
        for index, item in enumerate(source.data):
            operation = item.operation
            if is_closed_loop(operation):
                # Typed loop bodies have an input and cannot capture enclosing
                # declarations. Compose would remap the input but leave its
                # owning ForLoopOp binder unchanged. Keep that scope opaque
                # until the remap of the containing scope finishes.
                placeholder = Instruction(
                    "quport_closed_loop", operation.num_qubits, operation.num_clbits, []
                )
                updates[index] = item.replace(operation=placeholder)
            elif isinstance(operation, ControlFlowOp):
                blocks = operation.blocks
                masked = tuple(mask_closed_loops(body) for body in blocks)
                if any(old is not new for old, new in zip(blocks, masked, strict=True)):
                    replacement = operation.replace_blocks(masked)
                    replacement.label = operation.label
                    updates[index] = item.replace(operation=replacement)
        if not updates:
            return source
        out = source.copy_empty_like()
        for index, item in enumerate(source.data):
            out.append(updates.get(index, item))
        return out

    def restore_scope_operations(
        source: QuantumCircuit, updated: QuantumCircuit
    ) -> QuantumCircuit:
        updates = {}
        for index, (before, after) in enumerate(
            zip(source.data, updated.data, strict=True)
        ):
            original, composed = before.operation, after.operation
            replacement = composed
            if is_closed_loop(original):
                updates[index] = after.replace(operation=original)
                continue
            if isinstance(original, ControlFlowOp) and isinstance(
                replacement, ControlFlowOp
            ):
                blocks = replacement.blocks
                restored = tuple(
                    restore_scope_operations(old, new)
                    for old, new in zip(original.blocks, blocks, strict=True)
                )
                if any(
                    old is not new for old, new in zip(blocks, restored, strict=True)
                ):
                    replacement = replacement.replace_blocks(restored)
                    replacement.label = original.label
                if isinstance(original, ForLoopOp) and isinstance(
                    replacement, ForLoopOp
                ):
                    _carry_unused_uint_loop_declaration(original, replacement)
            if (
                isinstance(original, BoxOp | Delay)
                and isinstance(original.duration, expr.Expr)
                and any(
                    var in replacements
                    for var in expr.iter_identifiers(original.duration)
                )
            ):
                replacement = replacement.copy()
                replacement.duration = duration_mapper.map_expr(original.duration)
            if replacement is not composed:
                updates[index] = after.replace(operation=replacement)
        if not updates:
            return updated
        out = updated.copy_empty_like()
        for index, item in enumerate(updated.data):
            out.append(updates.get(index, item))
        return out

    renamed = block.copy_empty_like(vars_mode="drop")
    renamed.global_phase = 0
    renamed.compose(mask_closed_loops(block), inplace=True, var_remap=replacements)
    return restore_scope_operations(block, renamed)


def _widen_control_scope_exit(
    operation: ControlFlowOp | BreakLoopOp | ContinueLoopOp,
    num_qubits: int,
    num_clbits: int,
    *,
    variables: tuple[expr.Var, ...] | None = None,
) -> ControlFlowOp | BreakLoopOp | ContinueLoopOp:
    """Carry expanded operands through jumps leaving the current loop."""
    if isinstance(operation, BreakLoopOp | ContinueLoopOp):
        if (operation.num_qubits, operation.num_clbits) == (num_qubits, num_clbits):
            return operation
        exit_type = (
            BreakLoopOp if isinstance(operation, BreakLoopOp) else ContinueLoopOp
        )
        return exit_type(num_qubits, num_clbits, label=operation.label)

    blocks = []
    for block in operation.blocks:
        if variables:
            block = _rename_shadowing_scope_identifiers(block, variables)
        expanded = block.copy_empty_like()
        extra_qubits = num_qubits - block.num_qubits
        extra_clbits = num_clbits - block.num_clbits
        if extra_qubits:
            # The previous layout only describes the original qubits.
            expanded._layout = None
        expanded.add_bits(
            [Qubit() for _ in range(extra_qubits)]
            + [Clbit() for _ in range(extra_clbits)]
        )
        child_variables = None
        if variables is not None:
            for var in variables:
                if not expanded.has_identifier(var.name):
                    expanded.add_capture(var)
            child_variables = tuple(
                dict.fromkeys(
                    (
                        *[var for var in variables if expanded.has_var(var)],
                        *_written_scope_vars(block),
                    )
                )
            )
        for item in block.data:
            inner = item.operation
            if isinstance(
                inner, ControlFlowOp | BreakLoopOp | ContinueLoopOp
            ) and _may_exit_control_scope(inner):
                used_qubits = set(item.qubits)
                used_clbits = set(item.clbits)
                # Jump operands keep the added wires live through optimization.
                item = item.replace(
                    operation=_widen_control_scope_exit(
                        inner, num_qubits, num_clbits, variables=child_variables
                    ),
                    qubits=(
                        *item.qubits,
                        *(q for q in expanded.qubits if q not in used_qubits),
                    ),
                    clbits=(
                        *item.clbits,
                        *(c for c in expanded.clbits if c not in used_clbits),
                    ),
                )
            expanded.append(item)
            if variables is not None and isinstance(
                inner, BreakLoopOp | ContinueLoopOp
            ):
                break
        blocks.append(expanded)
    widened = operation.replace_blocks(blocks)
    widened.label = operation.label
    if variables is not None and set(variables) - set(widened.iter_captured_vars()):
        raise ValueError(
            "cannot preserve loop-exit order for a shadowed classical variable"
        )
    return widened


def _delay_precision_plan(delay: Delay) -> tuple[Delay, str] | None:
    """Select an authored duration that cannot survive native unit conversion."""
    from .schedule import _DURATION_SI_DIVISORS, _constant_duration_value

    duration = delay.duration
    unit = delay.unit
    if (
        isinstance(duration, ParameterExpression)
        and duration.parameters
        and unit != "s"
        and unit in _DURATION_SI_DIVISORS
    ):
        # Conversion before binding could underflow even when the eventual
        # value fits in the authored unit.
        return delay, "s"
    if (
        unit == "dt"
        and delay.label is not None
        and isinstance(duration, int)
        and int(float(duration)) != duration
    ):
        # Preserve the label in subsequent passes after an exact expression
        # has already been lowered to this form.
        return delay, "dt"
    if isinstance(duration, expr.Expr):
        try:
            result = _constant_duration_value(duration)
        except (ArithmeticError, ValueError, RecursionError):
            return None
        if result is None:
            return None
        exact, rounded, unit = result
        if unit == "dt" and exact == rounded and exact.denominator == 1:
            ticks = exact.numerator
            if 0 < ticks < 2**63 and int(float(ticks)) != ticks:
                # The native expression path first divides by 1.0, whereas
                # a literal tick count stays an integer throughout.
                literal = Delay(ticks, unit="dt")
                literal.label = delay.label
                return literal, "dt"
    elif isinstance(duration, float) and duration > 0 and unit in _DURATION_SI_DIVISORS:
        rounded = apply_prefix(duration, unit)
        if rounded >= float_info.min:
            return None
        exact = Fraction(duration) / _DURATION_SI_DIVISORS[unit]
        unit = "s"
    else:
        return None
    if unit == "s" and 0 < exact and 0 <= rounded < float_info.min and exact != rounded:
        return delay, "s"
    return None


def _transpile_preserving_delay_precision(
    circuit: QuantumCircuit, run: Callable[[QuantumCircuit], QuantumCircuit]
) -> QuantumCircuit:
    """Carry precise durations through unscheduled, uncalibrated transpilation."""
    from .distributed import _carry_unused_uint_loop_declaration, _routing_scopes

    protected: dict[Parameter, tuple[Delay, str]] = {}
    restored: set[Parameter] = set()
    names: set[str] = set()

    def transform(
        source: QuantumCircuit, transform_delay: Callable[[Delay], Delay]
    ) -> QuantumCircuit:
        updates = {}
        for index, item in enumerate(source.data):
            operation = item.operation
            if type(operation) is Delay:
                replacement = transform_delay(operation)
            elif isinstance(operation, ControlFlowOp):
                blocks = operation.blocks
                updated = tuple(transform(block, transform_delay) for block in blocks)
                if all(old is new for old, new in zip(blocks, updated, strict=True)):
                    continue
                replacement = operation.replace_blocks(updated)
                replacement.label = operation.label
                if isinstance(operation, ForLoopOp):
                    _carry_unused_uint_loop_declaration(operation, replacement)
            else:
                continue
            if replacement is not operation:
                updates[index] = item.replace(operation=replacement)
        if not updates:
            return source
        out = source.copy_empty_like()
        for index, item in enumerate(source.data):
            out.append(updates.get(index, item))
        return out

    def prepare(delay: Delay) -> Delay:
        plan = _delay_precision_plan(delay)
        if plan is None:
            return delay
        if not protected:
            for scope in _routing_scopes(circuit):
                names.update(parameter.name for parameter in scope.parameters)
                for item in scope.data:
                    operation = item.operation
                    if (
                        isinstance(operation, ForLoopOp)
                        and operation.params[1] is not None
                    ):
                        names.add(operation.params[1].name)
        index = len(protected)
        while (name := f"_quport_delay{index}") in names:
            index += 1
        names.add(name)
        token = Parameter(name)
        protected[token] = plan
        # A canonical-unit symbolic delay stays a delay on the same wire,
        # and the SDK has no unit arithmetic to perform on its parameter.
        return Delay(token, unit=plan[1])

    def restore(delay: Delay) -> Delay:
        duration = delay.duration
        if not isinstance(duration, Parameter) or duration not in protected:
            return delay
        original, unit = protected[duration]
        if delay.unit != unit or duration in restored:
            raise ValueError("transpilation changed a preserved delay")
        restored.add(duration)
        return original

    result = run(transform(circuit, prepare))
    if not protected:
        return result
    result = transform(result, restore)
    if restored != protected.keys() or protected.keys() & set(result.parameters):
        raise ValueError("transpilation did not preserve every protected delay")
    return result


def _assign_parameters_copy(
    circuit: QuantumCircuit,
    bindings: Mapping[Parameter, float | ParameterExpression],
    *,
    strict: bool = True,
    copy_gate_definitions: bool = False,
) -> QuantumCircuit:
    """Bind on a copy whose control-flow bodies own their parameterized gates."""
    copied = _detach_parameterized_blocks(
        circuit, copy_gate_definitions=copy_gate_definitions
    )
    if copied is circuit:
        return circuit.assign_parameters(bindings, strict=strict)
    copied.assign_parameters(bindings, inplace=True, strict=strict)
    return copied


def _detach_parameterized_blocks(
    circuit: QuantumCircuit, *, copy_gate_definitions: bool = False
) -> QuantumCircuit:
    """Copy shared parameterized operations in control blocks before binding."""
    unchanged: dict[int, QuantumCircuit] = {}

    def detach(
        source: QuantumCircuit,
        *,
        copy_leaves: bool,
        ancestors: frozenset[int],
    ) -> QuantumCircuit:
        if not source.num_parameters:
            return source
        identity = id(source)
        if identity in ancestors:
            raise ValueError("cannot detach a cyclic circuit definition")
        if not copy_leaves and identity in unchanged:
            return source
        parents = ancestors | {identity}
        replacements: dict[int, CircuitInstruction] = {}
        for index, item in enumerate(source.data):
            if not copy_leaves and item.is_standard_gate():
                continue
            operation = item.operation
            if isinstance(operation, ControlFlowOp):
                originals = operation.blocks
                blocks = tuple(
                    detach(block, copy_leaves=True, ancestors=parents)
                    for block in originals
                )
                if all(old is new for old, new in zip(originals, blocks, strict=True)):
                    continue
                operation = operation.replace_blocks(blocks)
            elif any(
                isinstance(param, ParameterExpression) and param.parameters
                for param in getattr(operation, "params", ())
            ):
                base = (
                    operation.base_op
                    if type(operation) is AnnotatedOperation
                    else operation
                )
                definition = (
                    base._definition if type(base) in (Gate, Instruction) else None
                )
                body = (
                    detach(definition, copy_leaves=copy_leaves, ancestors=parents)
                    if definition is not None
                    else None
                )
                if not copy_leaves and body is definition:
                    continue
                if body is None:
                    operation = operation.copy()
                else:
                    updated = base.copy()
                    updated.definition = body
                    operation = (
                        AnnotatedOperation(updated, operation.modifiers.copy())
                        if base is not operation
                        else updated
                    )
            else:
                continue
            replacements[index] = item.replace(operation=operation)

        if not replacements and not copy_leaves:
            # Skip repeated scans of shared definitions. Rebuild changed
            # bodies independently so their later bindings stay isolated.
            unchanged[identity] = source
            return source
        copied = source.copy_empty_like()
        phase = source.global_phase
        if copied.global_phase != phase:
            copied.global_phase = 0.0
            copied.append(GlobalPhaseGate(phase), [])
        # Re-appending control blocks recreates Qiskit's internal references.
        for index, item in enumerate(source.data):
            copied.append(replacements.get(index, item), copy=False)
        return copied

    return detach(circuit, copy_leaves=copy_gate_definitions, ancestors=frozenset())


@contextmanager
def _legacy_mcx_synthesis() -> Iterator[None]:
    """Allow Qiskit 2.0 to use its own deprecated helpers during synthesis."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                r"The (?:method|class) ``qiskit\.circuit\.library\.standard_gates\.x\."
                r"(?:MCXGate\.get_num_ancilla_qubits\(\)|MCXRecursive|MCXVChain)`` "
                r"is pending deprecation as of Qiskit 1\.3\."
            ),
            category=PendingDeprecationWarning,
            module=r"qiskit\.circuit\.(?:quantumcircuit|library\.standard_gates\.x)$",
        )
        yield
