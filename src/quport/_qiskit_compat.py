# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility for supported Qiskit releases."""

import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from qiskit import QuantumCircuit
from qiskit.circuit import (
    AnnotatedOperation,
    CircuitInstruction,
    ControlFlowOp,
    Gate,
    Instruction,
    Parameter,
    ParameterExpression,
)
from qiskit.circuit.library import GlobalPhaseGate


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
