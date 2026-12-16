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
from qiskit.circuit import ControlFlowOp, Gate, Parameter, ParameterExpression
from qiskit.circuit.library import GlobalPhaseGate


def _assign_parameters_copy(
    circuit: QuantumCircuit,
    bindings: Mapping[Parameter, float | ParameterExpression],
    *,
    strict: bool = True,
    copy_gate_definitions: bool = False,
) -> QuantumCircuit:
    """Bind on a copy whose control-flow bodies own their parameterized gates."""
    has_control_flow = getattr(circuit, "has_control_flow_op", None)
    if has_control_flow is None:
        has_blocks = any(
            isinstance(item.operation, ControlFlowOp) for item in circuit.data
        )
    else:
        has_blocks = has_control_flow()
    if not has_blocks and not copy_gate_definitions:
        return circuit.assign_parameters(bindings, strict=strict)

    def detach(source: QuantumCircuit) -> QuantumCircuit:
        copied = source.copy_empty_like()
        phase = source.global_phase
        if copied.global_phase != phase:
            copied.global_phase = 0.0
            copied.append(GlobalPhaseGate(phase), [])
        for item in source.data:
            operation = item.operation
            if isinstance(operation, ControlFlowOp):
                # Qiskit can share Python gates inside copied control blocks.
                # Appending rebuilt blocks also recreates their SDK references.
                operation = operation.replace_blocks(
                    tuple(detach(block) for block in operation.blocks)
                )
            elif any(
                isinstance(param, ParameterExpression) and param.parameters
                for param in getattr(operation, "params", ())
            ):
                definition = (
                    operation.definition
                    if copy_gate_definitions and type(operation) is Gate
                    else None
                )
                operation = operation.copy()
                if definition is not None:
                    # An authored gate call can wrap another declaration with a
                    # boxed body, even when its own definition has no blocks.
                    operation.definition = detach(definition)
            copied.append(operation, item.qubits, item.clbits, copy=False)
        return copied

    copied = detach(circuit)
    copied.assign_parameters(bindings, inplace=True, strict=strict)
    return copied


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
