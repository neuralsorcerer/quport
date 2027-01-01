# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from copy import copy
from dataclasses import dataclass
from typing import TypeAlias

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import (
    BoxOp,
    BreakLoopOp,
    CircuitInstruction,
    Clbit,
    ContinueLoopOp,
    ControlFlowOp,
    ForLoopOp,
    IfElseOp,
    Qubit,
    Store,
    SwitchCaseOp,
    WhileLoopOp,
)
from qiskit.circuit.classical import expr

from quport._classical import iter_expression_wires
from quport._qiskit_compat import (
    _is_inactive_control,
    _reachable_control_blocks,
    _scope_until_loop_exit,
)
from quport.architecture import MultiQPUArchitecture
from quport.entanglement import _is_native_swap
from quport.interaction import WeightValue, _mapped_operations, cut_weight


@dataclass(frozen=True)
class CircuitMetrics:
    swaps: int
    depth: int
    size: int
    n_1q: int
    n_2q: int
    remote_2q: int


def count_ops(qc: QuantumCircuit) -> Counter[str]:
    """Tally ``qc``'s instructions by name, including those in control flow.

    A control-flow operation counts once itself, and every instruction in each
    of its bodies counts too, so a SWAP that routing placed inside a branch is
    tallied like one outside it.
    """
    return Counter(operation.name for operation, _, _ in _mapped_operations(qc))


_METRIC_CONTROL_FLOW = (BoxOp, ForLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp)
_DepthBit: TypeAlias = Qubit | Clbit


def _depth_references(item: CircuitInstruction) -> Iterator[_DepthBit]:
    operation = item.operation
    if type(operation) not in (*_METRIC_CONTROL_FLOW, BreakLoopOp, ContinueLoopOp):
        yield from item.qubits
        yield from item.clbits

    condition = getattr(operation, "_condition", None)
    if isinstance(condition, tuple):
        condition = condition[0]
    if isinstance(operation, SwitchCaseOp):
        condition = operation.target
    if isinstance(condition, Clbit):
        yield condition
    elif isinstance(condition, ClassicalRegister):
        yield from condition

    references: tuple[object, ...] = (condition,)
    if isinstance(operation, Store):
        references += (operation.lvalue, operation.rvalue)
    for reference in references:
        if isinstance(reference, expr.Expr):
            # Match Qiskit's depth dependency on the full register, even
            # when a constant index reads only one bit at runtime.
            for wire in iter_expression_wires(reference, narrow_register_indices=False):
                if isinstance(wire, Clbit):
                    yield wire


def _depth_operands(
    instruction: CircuitInstruction, *, reachable_only: bool
) -> set[_DepthBit]:
    roots = set(instruction.qubits + instruction.clbits)
    found: set[_DepthBit] = set()
    pending = [(iter((instruction,)), {bit: bit for bit in roots})]
    while pending:
        items, positions = pending[-1]
        item = next(items, None)
        if item is None:
            pending.pop()
            continue
        operation = item.operation
        if reachable_only and _is_inactive_control(operation):
            continue
        found.update(positions.get(bit, bit) for bit in _depth_references(item))
        if roots <= found:
            return found
        if (
            isinstance(operation, ControlFlowOp)
            and type(operation) in _METRIC_CONTROL_FLOW
        ):
            blocks = (
                _reachable_control_blocks(operation)
                if reachable_only
                else operation.blocks
            )
            operands = item.qubits + item.clbits
            for block in blocks:
                if len(block.qubits) != len(item.qubits) or len(block.clbits) != len(
                    item.clbits
                ):
                    found.update(positions.get(bit, bit) for bit in operands)
                    continue
                outer = dict(
                    zip(
                        (*block.qubits, *block.clbits),
                        (positions.get(bit, bit) for bit in operands),
                        strict=True,
                    )
                )
                body = (
                    _scope_until_loop_exit(block)
                    if reachable_only
                    else iter(block.data)
                )
                pending.append((body, outer))
    return found


def _metric_depth_view(qc: QuantumCircuit) -> QuantumCircuit:
    """Remove inactive synchronization points without changing Qiskit's metric."""
    updates: dict[int, CircuitInstruction | None] = {}
    extra_bits: list[_DepthBit] = []
    for index, item in enumerate(qc.data):
        if _is_inactive_control(item.operation):
            updates[index] = None
            continue
        operands = item.qubits + item.clbits
        if not operands or type(item.operation) not in _METRIC_CONTROL_FLOW:
            continue
        inactive = set(operands) - _depth_operands(item, reachable_only=True)
        if not inactive:
            continue
        dormant = inactive & _depth_operands(item, reachable_only=False)
        if not dormant:
            continue
        # Give a dormant operand a private wire. The operation keeps its
        # arity, class, and predicate, so Qiskit computes depth as usual.
        qubits = {bit: Qubit() for bit in item.qubits if bit in dormant}
        clbits = {bit: Clbit() for bit in item.clbits if bit in dormant}
        extra_bits.extend(qubits.values())
        extra_bits.extend(clbits.values())
        updates[index] = item.replace(
            qubits=tuple(qubits.get(bit, bit) for bit in item.qubits),
            clbits=tuple(clbits.get(bit, bit) for bit in item.clbits),
        )
    if not updates:
        return qc
    # Metadata is not needed for depth and may not be deep-copyable.
    active = copy(qc)
    active.metadata = {}
    active = active.copy_empty_like()
    active.add_bits(extra_bits)
    for index, item in enumerate(qc.data):
        if (updated := updates.get(index, item)) is not None:
            active.append(updated, copy=False)
    return active


def compute_metrics(qc: QuantumCircuit, arch: MultiQPUArchitecture) -> CircuitMetrics:
    """Gate counts of a physical circuit, with ``depth`` and ``size`` from Qiskit.

    Instructions inside control-flow bodies are counted on the qubits the block
    applies them to -- once each, in every reachable branch -- rather than the block
    itself, so wrapping gates in a ``box`` or a condition does not hide them.
    A scope's tail after a guaranteed loop exit contributes no gates.
    Top-level controls that cannot execute a block add no depth or size.
    Operands used only by inactive scope instructions add no depth dependency.
    """
    active = _metric_depth_view(qc)
    depth = active.depth()
    size = active.size()

    swaps = 0
    n_1q = 0
    n_2q = 0
    remote_2q = 0
    qpu_at: dict[int, int] = {}
    check_active_owners = (
        qc.num_qubits > arch.n_phys
        or getattr(arch.qpu_of_phys, "__func__", None)
        is not MultiQPUArchitecture.qpu_of_phys
    )

    def qpu_of(position: int) -> int:
        if position not in qpu_at:
            qpu_at[position] = arch._validated_qpu_of_phys(position)
        return qpu_at[position]

    for operation, qubits, _ in _mapped_operations(
        qc, skip_directives=True, skip_inactive=True
    ):
        # A loop's break or continue spans the loop's qubits but is no gate.
        if isinstance(operation, (BreakLoopOp, ContinueLoopOp, ControlFlowOp)):
            continue
        if check_active_owners:
            for position in qubits:
                qpu_of(position)
        if _is_native_swap(operation):
            swaps += 1
        if len(qubits) == 1:
            n_1q += 1
        elif len(qubits) == 2:
            n_2q += 1
            if qpu_of(qubits[0]) != qpu_of(qubits[1]):
                remote_2q += 1

    return CircuitMetrics(
        swaps=swaps,
        depth=depth,
        size=size,
        n_1q=n_1q,
        n_2q=n_2q,
        remote_2q=remote_2q,
    )


def compute_cut(
    weights: Mapping[tuple[int, int], WeightValue], part: list[int]
) -> float:
    return cut_weight(weights, part)
