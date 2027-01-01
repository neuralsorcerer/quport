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
from math import isfinite
from numbers import Real
from sys import float_info
from traceback import walk_tb
from typing import TypeGuard, cast

import qiskit
from qiskit import QuantumCircuit
from qiskit.circuit import (
    CASE_DEFAULT,
    AnnotatedOperation,
    BoxOp,
    BreakLoopOp,
    CircuitInstruction,
    ClassicalRegister,
    Clbit,
    ContinueLoopOp,
    ControlFlowOp,
    Delay,
    Duration,
    ForLoopOp,
    Gate,
    IfElseOp,
    Instruction,
    Operation,
    Parameter,
    ParameterExpression,
    Qubit,
    Store,
    SwitchCaseOp,
    WhileLoopOp,
)
from qiskit.circuit._classical_resource_map import VariableMapper
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import GlobalPhaseGate
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.utils.units import apply_prefix

from ._classical import (
    _constant_index_value,
    _DeclaredUnusedUintIndex,
    _unused_uint_loop_declaration,
    _UnusedUintDeclaration,
)


def _is_rust_panic(exc: BaseException) -> bool:
    """Recognize a panic propagated from Qiskit's Rust core."""
    kind = type(exc)
    return kind.__name__ == "PanicException" and kind.__module__ == "pyo3_runtime"


def _is_legacy_sabre_scope_panic(
    circuit: QuantumCircuit, routing_method: str | None, exc: BaseException
) -> bool:
    """Recognize SABRE releases that lose variable wires rebuilding blocks."""
    if (
        routing_method not in {None, "default", "sabre"}
        or qiskit.__version__.partition("+")[0] not in {"2.0.0", "2.0.1", "2.0.2"}
        or not _is_rust_panic(exc)
        or str(exc) != "called `Option::unwrap()` on a `None` value"
        or not any(
            frame.f_code.co_name == "_apply_sabre_result"
            and frame.f_globals.get("__name__")
            == "qiskit.transpiler.passes.routing.sabre_swap"
            for frame, _ in walk_tb(exc.__traceback__)
        )
    ):
        return False
    pending = [circuit]
    while pending:
        for instruction in pending.pop().data:
            operation = instruction.operation
            if isinstance(operation, ControlFlowOp):
                for block in operation.blocks:
                    if block.num_vars or block.num_stretches:
                        return True
                    pending.append(block)
    return False


@contextmanager
def _report_legacy_sabre_scope_failure(
    circuit: QuantumCircuit, routing_method: str | None
) -> Iterator[None]:
    """Report a known routing bug in early Qiskit 2.0 releases."""
    try:
        yield
    except BaseException as exc:
        if not _is_legacy_sabre_scope_panic(circuit, routing_method, exc):
            raise
        raise ValueError(
            f"Qiskit {qiskit.__version__} SABRE cannot route classical variables "
            "inside control-flow blocks. Use Qiskit 2.0.3 or newer to route "
            "this circuit."
        ) from exc


_LOOP_JUMPS = (BreakLoopOp, ContinueLoopOp)
_LOOP_EXIT_BRANCHES = (IfElseOp, SwitchCaseOp)
_LOOP_EXIT_ITEMS = (*_LOOP_JUMPS, *_LOOP_EXIT_BRANCHES)


def _constant_boolean(condition: object) -> bool | None:
    if isinstance(condition, expr.Expr) and isinstance(condition.type, types.Bool):
        value = _constant_index_value(
            condition, index_bits=0, fold_float_selectors=True
        )
        if value is not None:
            return bool(value)
    return None


def _constant_switch_blocks(
    operation: SwitchCaseOp,
) -> tuple[QuantumCircuit, ...] | None:
    """Select the arm for a proven constant, including an unmatched case."""
    target = operation.target
    if not isinstance(target, expr.Expr):
        return None
    value = _constant_index_value(target, index_bits=0, fold_float_selectors=True)
    if value is None:
        return None
    cases = operation.cases()
    block = cases.get(value, cases.get(CASE_DEFAULT))
    return () if block is None else (block,)


def _constant_branch_blocks(
    operation: Operation,
) -> tuple[QuantumCircuit, ...] | None:
    """Return the selected arms when a stock branch has a proven selector."""
    if type(operation) is IfElseOp:
        value = _constant_boolean(operation.condition)
        if value is not None:
            branch = 0 if value else 1
            blocks = cast(tuple[QuantumCircuit, ...], operation.blocks)
            return blocks[branch : branch + 1]
    if type(operation) is SwitchCaseOp:
        return _constant_switch_blocks(operation)
    return None


def _reachable_control_blocks(operation: ControlFlowOp) -> tuple[QuantumCircuit, ...]:
    """Return the arms a stock control operation may execute."""
    selected = _constant_branch_blocks(operation)
    return (
        cast(tuple[QuantumCircuit, ...], operation.blocks)
        if selected is None
        else selected
    )


def _is_inactive_control(operation: object) -> bool:
    """Recognize stock control flow with no runtime work or dependencies."""
    if type(operation) is ForLoopOp:
        return not cast(ForLoopOp, operation).params[0]
    if type(operation) is WhileLoopOp:
        return _constant_boolean(cast(WhileLoopOp, operation).condition) is False
    if type(operation) in _LOOP_EXIT_BRANCHES:
        blocks = _constant_branch_blocks(cast(ControlFlowOp, operation))
        return blocks is not None and all(
            not block.data
            and isinstance(phase := block.global_phase, Real)
            and phase == 0
            for block in blocks
        )
    return False


def _exhaustive_branches(operation: Operation) -> tuple[QuantumCircuit, ...]:
    selected = _constant_branch_blocks(operation)
    if selected is not None:
        return selected
    if type(operation) is IfElseOp:
        blocks = cast(tuple[QuantumCircuit, ...], operation.blocks)
        return blocks if len(blocks) == 2 else ()
    if type(operation) is not SwitchCaseOp:
        return ()
    blocks = cast(tuple[QuantumCircuit, ...], operation.blocks)
    cases = operation.cases()
    if CASE_DEFAULT in cases:
        return blocks
    target = operation.target
    if isinstance(target, ClassicalRegister):
        width = len(target)
    elif isinstance(target, expr.Expr) and isinstance(target.type, types.Uint):
        width = target.type.width
    else:
        width = 1
    # Check the number of cases before constructing a value of the target width.
    count = len(cases)
    if (
        count.bit_length() == width + 1
        and count == 1 << width
        and min(cases) == 0
        and max(cases) == count - 1
    ):
        return blocks
    return ()


def _branches_always_exit_loop(operation: Operation) -> bool:
    """Prove a loop jump on every path through nested exhaustive branches."""
    pending: list[tuple[Operation, tuple[tuple[Operation, ...], ...] | None]] = [
        (operation, None)
    ]
    proofs: dict[int, tuple[Operation, bool]] = {}
    while pending:
        current, arms = pending.pop()
        key = id(current)
        if key in proofs:
            continue
        if arms is not None:
            exits = all(any(proofs[id(child)][1] for child in arm) for arm in arms)
        elif type(current) in _LOOP_JUMPS:
            exits = True
        elif blocks := _exhaustive_branches(current):
            arms = tuple(
                tuple(
                    child
                    for inst in block.data
                    if type(child := inst.operation) in _LOOP_EXIT_ITEMS
                )
                for block in blocks
            )
            if all(arms):
                pending.append((current, arms))
                pending.extend((child, None) for arm in arms for child in arm)
                continue
            exits = False
        else:
            exits = False
        # Keep the operation alive while its identity is used as a key.
        proofs[key] = current, exits
    return proofs[id(operation)][1]


def _scope_until_loop_exit(circuit: QuantumCircuit) -> Iterator[CircuitInstruction]:
    """Yield instructions through a loop exit that every path takes."""
    for instruction in circuit.data:
        yield instruction
        operation = instruction.operation
        if type(operation) in _LOOP_JUMPS or (
            type(operation) in _LOOP_EXIT_BRANCHES
            and _branches_always_exit_loop(operation)
        ):
            return


def _may_exit_control_scope(operation: object) -> bool:
    """Whether an instruction can exit the current body before its next item."""
    if not isinstance(operation, ControlFlowOp):
        return isinstance(operation, BreakLoopOp | ContinueLoopOp)

    pending: list[Iterator[object]] = [iter((operation,))]
    while pending:
        current = next(pending[-1], None)
        if current is None:
            pending.pop()
        elif isinstance(current, BreakLoopOp | ContinueLoopOp):
            return True
        elif isinstance(current, ControlFlowOp) and not isinstance(
            current, ForLoopOp | WhileLoopOp
        ):
            pending.append(
                instruction.operation
                for block in _reachable_control_blocks(current)
                for instruction in block.data
            )
    return False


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
    block: QuantumCircuit, outer: tuple[expr.Var | expr.Stretch, ...]
) -> QuantumCircuit:
    """Avoid collisions with outer declarations without changing local references."""
    names = {identifier.name for identifier in outer}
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


def _rewrite_for_loops(
    source: QuantumCircuit,
    update_loop: Callable[[ForLoopOp, QuantumCircuit], ForLoopOp],
) -> QuantumCircuit:
    """Rebuild only scopes with a changed ForLoopOp."""
    updates = {}
    for position, item in enumerate(source.data):
        operation = item.operation
        if not isinstance(operation, ControlFlowOp):
            continue
        blocks = operation.blocks
        rewritten = tuple(_rewrite_for_loops(block, update_loop) for block in blocks)
        if isinstance(operation, ForLoopOp):
            replacement: ControlFlowOp = update_loop(operation, rewritten[0])
        elif any(old is not new for old, new in zip(blocks, rewritten, strict=True)):
            replacement = operation.replace_blocks(rewritten)
            replacement.label = operation.label
        else:
            continue
        if replacement is not operation:
            updates[position] = item.replace(operation=replacement)
    if not updates:
        return source
    out = source.copy_empty_like()
    for position, item in enumerate(source.data):
        out.append(updates.get(position, item), copy=False)
    return out


def _restore_imported_unused_uint_declarations(
    circuit: QuantumCircuit,
    declarations: Mapping[Parameter, _UnusedUintDeclaration],
) -> QuantumCircuit:
    """Reattach valid proofs after a builder packs nested loop bodies."""
    if not declarations:
        return circuit

    def restore(loop: ForLoopOp, updated: QuantumCircuit) -> ForLoopOp:
        values, index, body = loop.params
        proof = declarations.get(index) if isinstance(index, Parameter) else None
        if (
            proof is None
            or proof.index != index
            or proof.values != values
            or index in updated.parameters
        ):
            return loop if updated is body else loop.replace_blocks((updated,))
        if isinstance(index, _DeclaredUnusedUintIndex) and (
            _unused_uint_loop_declaration(index, values, updated) == proof
        ):
            return loop if updated is body else loop.replace_blocks((updated,))
        return ForLoopOp(values, proof.bind(), updated, label=loop.label)

    return _rewrite_for_loops(circuit, restore)


def _transpile_preserving_unused_uint_declarations(
    circuit: QuantumCircuit, run: Callable[[QuantumCircuit], QuantumCircuit]
) -> QuantumCircuit:
    """Carry verified unused loop declarations through native body copies."""
    from .distributed import _routing_scopes

    protected: dict[Parameter, tuple[_UnusedUintDeclaration, Parameter, str | None]] = (
        {}
    )
    names: set[str] = set()
    restored: set[Parameter] = set()

    def prepare(loop: ForLoopOp, updated: QuantumCircuit) -> ForLoopOp:
        values, index, body = loop.params
        proof = _unused_uint_loop_declaration(index, values, body)
        if proof is None:
            return loop if updated is body else loop.replace_blocks((updated,))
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
        position = len(protected)
        while (name := f"_quport_uint_loop{position}") in names:
            position += 1
        names.add(name)
        mark = Parameter(name)
        original = (
            index if isinstance(index, _DeclaredUnusedUintIndex) else proof.bind()
        )
        protected[mark] = (proof, original, loop.label)
        # Native transpilation can rebuild both the loop body and the
        # Parameter object, but it retains the binder's unique identity.
        return ForLoopOp(values, mark, updated, label=loop.label)

    def restore(loop: ForLoopOp, updated: QuantumCircuit) -> ForLoopOp:
        values, index, body = loop.params
        if not isinstance(index, Parameter) or index not in protected:
            return loop if updated is body else loop.replace_blocks((updated,))
        proof, original, label = protected[index]
        if (
            index in restored
            or values != proof.values
            or index in updated.parameters
            or original in updated.parameters
        ):
            raise ValueError(
                "transpilation changed a preserved unsigned loop declaration"
            )
        restored.add(index)
        return ForLoopOp(values, original, updated, label=label)

    result = run(_rewrite_for_loops(circuit, prepare))
    if not protected:
        return result
    result = _rewrite_for_loops(result, restore)
    if restored != protected.keys() or protected.keys() & set(result.parameters):
        raise ValueError("transpilation lost a preserved unsigned loop declaration")
    return result


def _needs_duration_expression_guard(
    duration: expr.Expr, *, calibrated: bool = False
) -> bool:
    """Find operands that Qiskit's unit converter rejects before evaluation."""
    units: set[str] = set()
    pending = [duration]
    while pending:
        operand = pending.pop()
        if (
            operand.type.kind in (types.Uint, types.Bool)
            or isinstance(operand, expr.Unary)
            or isinstance(operand, expr.Value)
            and isinstance(operand.value, int)
        ):
            return True
        if (
            not calibrated
            and isinstance(operand, expr.Value)
            and isinstance(operand.value, Duration)
        ):
            units.add("dt" if operand.value.unit() == "dt" else "s")
            if len(units) > 1:
                return True
        elif isinstance(operand, expr.Binary):
            pending.extend((operand.left, operand.right))
        elif isinstance(operand, expr.Cast):
            pending.append(operand.operand)
    return False


def _duration_has_stretch(duration: expr.Expr) -> bool:
    return any(isinstance(var, expr.Stretch) for var in expr.iter_identifiers(duration))


def _native_duration_operand(
    exact: Fraction, clock: str | None
) -> tuple[int | float | expr.Expr, str] | None:
    """Represent an exact duration using operands the native evaluator supports."""
    from .distributed import _exact_qasm_duration_literal, _exact_qasm_duration_quotient

    if (literal := _exact_qasm_duration_literal(exact, clock)) is not None:
        return literal
    if (quotient := _exact_qasm_duration_quotient(exact, clock)) is not None:
        return quotient, "expr"
    return None


def _exact_device_ticks(exact: Fraction, *, label: str) -> tuple[int, str]:
    """Round a proved duration once, within the SDK's signed tick range."""
    ticks = round(exact)
    if 0 <= ticks < 2**63:
        return ticks, "dt"
    raise TranspilerError(f"{label} cannot be represented for native timing.")


def _is_wide_si_duration(seconds: Fraction) -> bool:
    from .schedule import _DURATION_SI_DIVISORS

    return any(
        (amount := seconds * divisor).denominator == 1
        and _is_wide_si_integer(amount.numerator)
        for divisor in _DURATION_SI_DIVISORS.values()
    )


def _recover_calibrated_duration(
    duration: expr.Expr, dt: float, *, label: str, finalize_ticks: bool
) -> tuple[int, str] | None:
    """Recover a constant duration in ticks when native timing cannot use it."""
    from qiskit.transpiler.passes.scheduling.time_unit_conversion import (
        _EvalDurationImpl,
    )

    from .schedule import (
        _constant_duration_value,
        _ExactDurationIndexError,
        _ExactDurationZeroDivisor,
    )

    clock_period = Fraction(dt)
    try:
        value = _constant_duration_value(
            duration, validate=True, clock_period=clock_period
        )
    except _ExactDurationZeroDivisor as error:
        raise TranspilerError(f"{label} has an exact zero divisor.") from error
    except _ExactDurationIndexError as error:
        raise TranspilerError(f"{label} has {error}.") from error
    except (ArithmeticError, ValueError, RecursionError):
        return None
    if value is None or _duration_has_stretch(duration):
        return None
    exact = value[0]
    if finalize_ticks and _is_wide_si_duration(exact * clock_period):
        # Losing the low bits before calibration can move a wait across a
        # rounding boundary even when the elapsed tick count is small.
        return _exact_device_ticks(exact, label=label)
    if not _needs_duration_expression_guard(duration, calibrated=True):
        try:
            native = duration.accept(_EvalDurationImpl(dt))
        except ArithmeticError:
            native = None
        except (ValueError, RecursionError, TranspilerError):
            return None
        if (
            native is not None
            and isfinite(native)
            and round(native) >= 0
            and round(exact) >= 0
            and (
                not finalize_ticks
                or (max(exact, native) < 2**53 and round(native) == round(exact))
            )
        ):
            if finalize_ticks and native != round(native):
                # Finalize an agreed fractional result before native timing
                # rounds it again and warns about the discarded fraction.
                return _exact_device_ticks(exact, label=label)
            return None
    if exact < 0:
        raise TranspilerError(f"{label} resolves to a negative duration.")

    # Round the exact ticks once. Passing a fractional replacement through
    # the SDK could round it to a half-tick before the integer rounding.
    return _exact_device_ticks(exact, label=label)


def _check_constant_duration(
    duration: object, *, label: str
) -> tuple[Fraction, int | float | None, str | None] | None:
    """Check authored timing literals and return any exact expression proof."""
    from .distributed import _require_finite_qasm_number

    pending = [duration]
    try:
        while pending:
            literal = pending.pop()
            if isinstance(literal, expr.Binary):
                pending.extend((literal.left, literal.right))
            elif isinstance(literal, expr.Index):
                pending.extend((literal.target, literal.index))
            elif isinstance(literal, expr.Cast | expr.Unary):
                pending.append(literal.operand)
            elif isinstance(literal, expr.Value):
                pending.append(literal.value)
            elif isinstance(literal, (Real, Duration)):
                _require_finite_qasm_number(literal, label=label)
    except ValueError as error:
        raise TranspilerError(f"{label} must have finite duration literals.") from error
    if isinstance(duration, (int, float)) and duration < 0:
        raise TranspilerError(f"{label} has a negative duration.")
    if not isinstance(duration, expr.Expr):
        return None
    from .schedule import (
        _constant_duration_value,
        _ExactDurationIndexError,
        _ExactDurationZeroDivisor,
    )

    try:
        value = _constant_duration_value(duration, validate=True)
    except _ExactDurationZeroDivisor as error:
        raise TranspilerError(f"{label} has an exact zero divisor.") from error
    except _ExactDurationIndexError as error:
        raise TranspilerError(f"{label} has {error}.") from error
    except (ArithmeticError, ValueError, RecursionError):
        return None
    if value is not None and value[0] < 0:
        raise TranspilerError(f"{label} resolves to a negative duration.")
    return value


def _recover_native_duration(
    duration: object,
    *,
    label: str,
    target_dt: float | None,
    authored_unit: str | None = None,
    finalize_ticks: bool = False,
) -> tuple[int | float | expr.Expr, str] | None:
    """Give native timing an exact operand it can evaluate."""
    value = _check_constant_duration(duration, label=label)
    dt = (
        target_dt if target_dt is not None and 0 < target_dt <= float_info.max else None
    )
    if value is None:
        if dt is not None:
            if isinstance(duration, expr.Expr):
                return _recover_calibrated_duration(
                    duration, dt, label=label, finalize_ticks=finalize_ticks
                )
            if (
                finalize_ticks
                and authored_unit is not None
                and isinstance(duration, (int, float))
            ):
                from .schedule import _DURATION_SI_DIVISORS

                if (divisor := _DURATION_SI_DIVISORS.get(authored_unit)) is not None:
                    exact = Fraction(duration) / (divisor * Fraction(dt))
                    return _exact_device_ticks(exact, label=label)
        return None
    assert isinstance(duration, expr.Expr)
    if value[1] is not None:
        if _duration_has_stretch(duration):
            return None
        if dt is not None:
            # Conversion can round each SI literal before evaluating the
            # expression, even when its uncalibrated result is nonnegative.
            return _recover_calibrated_duration(
                duration, dt, label=label, finalize_ticks=finalize_ticks
            )
        if value[1] >= 0 and not _needs_duration_expression_guard(duration):
            return None
        if (operand := _native_duration_operand(value[0], value[2])) is not None:
            return operand
        raise TranspilerError(f"{label} cannot be represented for native timing.")
    if finalize_ticks and dt is not None and value[2] in ("dt", "s"):
        # The calibrated pass will turn this outer delay into ticks. Avoid
        # sending the exact repair through a second binary64 evaluation.
        exact = value[0] / Fraction(dt) if value[2] == "s" else value[0]
        return _exact_device_ticks(exact, label=label)
    from qiskit.qasm3.exceptions import QASM3ExporterError

    from .distributed import _qasm_duration_parts

    try:
        normalized, unit = _qasm_duration_parts(duration, "expr")
    except QASM3ExporterError as error:
        raise TranspilerError(
            f"{label} cannot be represented for native timing."
        ) from error
    if isinstance(normalized, expr.Expr) and _needs_duration_expression_guard(
        normalized
    ):
        # The OpenQASM operand can still use types rejected by the SDK's
        # timing visitor. A quotient of a duration and a float is supported.
        if (operand := _native_duration_operand(value[0], value[2])) is not None:
            return operand
        raise TranspilerError(f"{label} cannot be represented for native timing.")
    return normalized, unit


def _is_wide_si_integer(amount: object) -> TypeGuard[int]:
    return (
        isinstance(amount, int)
        and 2**53 < amount <= float_info.max
        and float(amount) != amount
    )


def _wide_si_duration(amount: object, unit: str) -> expr.Expr | None:
    """Represent a wide integral SI magnitude with exact binary64 terms."""
    from .schedule import _DURATION_SI_DIVISORS

    if not _is_wide_si_integer(amount) or unit not in _DURATION_SI_DIVISORS:
        return None
    literal = getattr(Duration, "s" if unit == "ps" else unit)
    duration = None
    while amount:
        # Take the 53 most significant bits for each exactly representable term.
        shift = max(0, amount.bit_length() - 53)
        chunk = (amount >> shift) << shift
        term = expr.lift(literal(float(chunk)))
        duration = term if duration is None else expr.add(duration, term)
        amount -= chunk
    assert duration is not None
    if unit == "ps":
        return expr.div(duration, _DURATION_SI_DIVISORS[unit])
    return duration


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
    if delay.label is not None and isinstance(duration, (int, float)):
        # The SDK's conversion loses Delay labels even when the time is exact.
        return delay, "s" if unit in _DURATION_SI_DIVISORS else unit
    if unit in _DURATION_SI_DIVISORS and _is_wide_si_integer(duration):
        return delay, "s"
    if isinstance(duration, expr.Expr):
        if _duration_has_stretch(duration):
            # Qiskit already keeps stretches out of ordinary unit conversion.
            return None
        try:
            result = _constant_duration_value(duration)
        except (ArithmeticError, ValueError, RecursionError):
            return None
        if result is None:
            return None
        exact, rounded, unit = result
        if unit not in {"dt", "s"} or exact < 0:
            return None
        if rounded is None or rounded < 0:
            # Preserve a proved nonnegative duration when the SDK's staged
            # binary64 calculation fails or leaves a negative residue.
            return delay, unit
        if unit == "s":
            try:
                exact_seconds = float(exact)
            except OverflowError:
                return None
            if exact_seconds != rounded:
                # Native evaluation rounds each operand and intermediate
                # result. Cancellation can then change the remaining wait.
                return delay, unit
            if exact != rounded and _is_wide_si_duration(exact):
                # Keep the low bits of a wide integral SI count even when
                # both ways of evaluating it give the same rounded seconds.
                return delay, unit
        else:
            if max(exact, rounded) >= 2**63:
                return None
            # An unscheduled circuit can retain a fractional clock duration.
            # The SDK's unit conversion would round it to an integer tick.
            if exact.denominator != 1 or exact != rounded:
                return delay, unit
            ticks = exact.numerator
            if int(float(ticks)) != ticks:
                # The native expression path first divides by 1.0, whereas
                # a literal tick count stays an integer throughout.
                literal = Delay(ticks, unit="dt")
                literal.label = delay.label
                return literal, "dt"
        if _needs_duration_expression_guard(duration):
            # The SDK's duration pass rejects uint operands and mixed clocks
            # before arithmetic can establish the proven result.
            return delay, unit
        if delay.label is not None:
            return delay, unit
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


def _delay_clock_overrides(
    delays: list[tuple[int, Delay]],
) -> dict[int, str]:
    """Validate an uncalibrated scope and select clocks for protected delays."""
    if not delays:
        return {}
    from .schedule import (
        _DURATION_SI_DIVISORS,
        _is_proven_duration_zero,
        _mixed_duration_clock_totals,
    )

    units: set[str] = set()
    active_units: set[str] = set()
    positive_units: set[str] = set()
    zeros: dict[int, str] = {}
    overrides: dict[int, str] = {}
    unknown = False
    for position, delay in delays:
        duration = delay.duration
        value = _check_constant_duration(duration, label="A delay expression")
        if isinstance(duration, expr.Expr):
            has_stretch = _duration_has_stretch(duration)
            if value is None and not has_stretch:
                totals = _mixed_duration_clock_totals(duration)
                if totals is not None:
                    active = [(unit, exact) for unit, exact in totals.items() if exact]
                    if len(active) > 1:
                        positive_units.update(clock for clock, _ in active)
                    else:
                        clock, exact = active[0] if active else ("dt", Fraction())
                        if exact < 0:
                            raise TranspilerError(
                                "A delay expression resolves to a negative duration."
                            )
                        value = exact, None, clock
                        # Keep the authored grouping. Qiskit checks units before
                        # recognizing that the other clock cancels completely.
                        overrides[position] = clock
            if value is None:
                unknown |= not has_stretch
                continue
            exact, rounded, unit = value
            if has_stretch:
                # Classify other delays for clock aliasing. Qiskit keeps the
                # stretch expression and can stop unit conversion at it.
                continue
            zero = _is_proven_duration_zero(value)
            positive = exact > 0 and (rounded is None or rounded >= 0)
        else:
            unit = "s" if delay.unit in _DURATION_SI_DIVISORS else delay.unit
            zero = isinstance(duration, (int, float)) and duration == 0
            positive = (
                isinstance(duration, (int, float)) and 0 < duration <= float_info.max
            )
        if unit not in ("s", "dt"):
            unknown = True
            continue
        units.add(unit)
        if zero:
            zeros[position] = unit
        else:
            active_units.add(unit)
        if positive:
            positive_units.add(unit)
    if len(positive_units) > 1:
        # Native conversion can stop at a stretch or skip a nested scope.
        # Two proven positive durations still need a common calibrated clock.
        raise TranspilerError(
            "SI units and dt unit must not be mixed when dt is not supplied."
        )
    if unknown or len(units) < 2 or len(active_units) > 1:
        return overrides
    active_unit = next(iter(active_units), "dt")
    overrides.update(
        (position, active_unit)
        for position, unit in zeros.items()
        if unit != active_unit
    )
    return overrides


def _transpile_preserving_delay_precision(
    circuit: QuantumCircuit,
    run: Callable[[QuantumCircuit], QuantumCircuit],
    *,
    native_timing: bool = False,
    target_dt: float | None = None,
) -> QuantumCircuit:
    """Prepare precise durations and leave scheduled clock conversion to Qiskit."""
    from .distributed import _carry_unused_uint_loop_declaration, _routing_scopes

    protected: dict[Parameter, tuple[Delay, str]] = {}
    restored: set[Parameter] = set()
    names: set[str] = set()

    def transform(
        source: QuantumCircuit,
        transform_delay: Callable[[Delay, str | None, bool], Delay],
        *,
        prepare_timing: bool = False,
    ) -> QuantumCircuit:
        items = list(source.data)
        overrides = (
            _delay_clock_overrides(
                [
                    (index, item.operation)
                    for index, item in enumerate(items)
                    if type(item.operation) is Delay
                ]
            )
            if prepare_timing and not native_timing
            else {}
        )
        updates = {}
        for index, item in enumerate(items):
            operation = item.operation
            if type(operation) is Delay:
                replacement = transform_delay(
                    operation, overrides.get(index), source is circuit
                )
            elif isinstance(operation, ControlFlowOp):
                recovered = None
                if prepare_timing and isinstance(operation, BoxOp):
                    if native_timing:
                        recovered = _recover_native_duration(
                            operation.duration, label="A box", target_dt=target_dt
                        )
                    else:
                        _check_constant_duration(operation.duration, label="A box")
                    amount, unit = recovered or (operation.duration, operation.unit)
                    if (
                        unit == "dt"
                        and isinstance(amount, int)
                        and 0 <= amount < 2**63
                        and float(amount) != amount
                    ):
                        # A pass can pack a numeric box header through
                        # binary64. A typed duration carries the exact ticks.
                        recovered = expr.lift(Duration.dt(amount)), "expr"
                blocks = operation.blocks
                updated = tuple(
                    transform(
                        block,
                        transform_delay,
                        prepare_timing=prepare_timing,
                    )
                    for block in blocks
                )
                if recovered is None and all(
                    old is new for old, new in zip(blocks, updated, strict=True)
                ):
                    continue
                replacement = operation.replace_blocks(updated)
                replacement.label = operation.label
                if recovered is not None:
                    assert isinstance(replacement, BoxOp)
                    replacement.duration, replacement.unit = recovered
                if isinstance(operation, ForLoopOp):
                    _carry_unused_uint_loop_declaration(operation, replacement)
            else:
                continue
            if replacement is not operation:
                updates[index] = item.replace(operation=replacement)
        if not updates:
            return source
        out = source.copy_empty_like()
        for index, item in enumerate(items):
            out.append(updates.get(index, item))
        return out

    def prepare_native(delay: Delay, _: str | None, outer_scope: bool) -> Delay:
        recovered = _recover_native_duration(
            delay.duration,
            label="A delay expression",
            target_dt=target_dt,
            authored_unit=delay.unit,
            finalize_ticks=outer_scope,
        )
        if recovered is None:
            return delay
        replacement = Delay(*recovered)
        replacement.label = delay.label
        return replacement

    if native_timing:
        return run(transform(circuit, prepare_native, prepare_timing=True))

    def prepare(delay: Delay, clock_override: str | None, _: bool) -> Delay:
        plan = (
            _delay_precision_plan(delay)
            if clock_override is None
            else (delay, clock_override)
        )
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

    def restore(delay: Delay, _: str | None, _outer_scope: bool) -> Delay:
        duration = delay.duration
        if not isinstance(duration, Parameter) or duration not in protected:
            return delay
        original, unit = protected[duration]
        if delay.unit != unit or duration in restored:
            raise ValueError("transpilation changed a preserved delay")
        restored.add(duration)
        return original

    result = run(transform(circuit, prepare, prepare_timing=True))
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
