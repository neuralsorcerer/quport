# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.circuit import BreakLoopOp, ContinueLoopOp, ControlFlowOp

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


def compute_metrics(qc: QuantumCircuit, arch: MultiQPUArchitecture) -> CircuitMetrics:
    """Gate counts of a physical circuit, with ``depth`` and ``size`` from Qiskit.

    Instructions inside control-flow bodies are counted on the qubits the block
    applies them to -- once each, in every branch -- rather than the block
    itself, so wrapping gates in a ``box`` or a condition does not hide them.
    """
    depth = qc.depth()
    size = qc.size()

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

    for operation, qubits, _ in _mapped_operations(qc, skip_directives=True):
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
