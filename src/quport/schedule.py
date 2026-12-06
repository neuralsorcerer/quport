# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import Any, SupportsFloat, SupportsIndex, cast

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import Barrier, Clbit, ControlFlowOp, Store
from qiskit.circuit.classical import expr

from quport._validation import is_boolean, validate_finite_result
from quport.aggregation import (
    AggregationPlan,
    RemoteBlock,
    _require_cat_copy_semantics,
    _require_plan_for,
    aggregate_remote_operations,
)
from quport.architecture import MultiQPUArchitecture
from quport.config import (
    LatencyModel,
    MultiQPUConfig,
    _sum_latency_terms,
    validate_epr_success_prob,
)
from quport.entanglement import is_directive, is_standard_gate
from quport.network import UNREACHABLE_DISTANCE, QpuEdge, path_edges

UNSCHEDULABLE_PENALTY: float = float(UNREACHABLE_DISTANCE)


@dataclass(frozen=True)
class ScheduleSummary:
    """A coarse schedule summary (research metric).

    ``steps`` means something different for each estimator that returns this:
    the number of remote synchronisations for :func:`estimate_parallel_makespan`,
    and the number of DAG layers -- with or without remote operations -- for
    :func:`estimate_parallel_makespan_layered`.
    """

    makespan: float
    steps: int
    remote_ops: int


def _validated_bool(value: object, *, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _validated_nonnegative_int(value: object, *, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, not boolean")
    if not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer")
    out = int(value)
    if out < 0:
        raise ValueError(f"{label} must be non-negative")
    return out


def _validated_nonnegative_finite(value: object, *, label: str) -> float:
    if is_boolean(value):
        raise ValueError(f"{label} must be numeric, not boolean")
    try:
        out = float(cast(SupportsFloat | SupportsIndex | str, value))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be numeric") from None
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite")
    if out < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return out


@dataclass(frozen=True)
class _ValidatedLatencyValues:
    oneq: float
    twoq: float
    swap: float
    epr_gen: float
    classical_rtt: float
    remote_gate_overhead: float

    def remote_cost(
        self,
        *,
        hops: int = 1,
        classical_rtt: float | None = None,
        reconfiguration: float = 0.0,
    ) -> float:
        return _sum_latency_terms(
            hops * self.epr_gen,
            self.classical_rtt if classical_rtt is None else classical_rtt,
            self.remote_gate_overhead,
            reconfiguration,
            label="schedule makespan",
        )


def _validated_latency_values(model: LatencyModel) -> _ValidatedLatencyValues:
    return _ValidatedLatencyValues(
        oneq=_validated_nonnegative_finite(model.oneq, label="oneq"),
        twoq=_validated_nonnegative_finite(model.twoq, label="twoq"),
        swap=_validated_nonnegative_finite(model.swap, label="swap"),
        epr_gen=_validated_nonnegative_finite(model.epr_gen, label="epr_gen"),
        classical_rtt=_validated_nonnegative_finite(
            model.classical_rtt, label="classical_rtt"
        ),
        remote_gate_overhead=_validated_nonnegative_finite(
            model.remote_gate_overhead, label="remote_gate_overhead"
        ),
    )


def _validate_schedule_inputs(
    arch: MultiQPUArchitecture, model: LatencyModel
) -> _ValidatedLatencyValues:
    n_qpus = _validated_nonnegative_int(arch.cfg.n_qpus, label="n_qpus")
    if n_qpus == 0:
        raise ValueError("n_qpus must be positive")
    return _validated_latency_values(model)


def _qubit_qpu_indices(
    mapped: QuantumCircuit, arch: MultiQPUArchitecture
) -> tuple[dict[object, int], list[int]]:
    """Build logical-qubit and physical-to-QPU lookup tables with validation."""
    qubits = mapped.qubits
    qindex = {q: i for i, q in enumerate(qubits)}
    phys_to_qpu: list[int] = []
    n_qpus = arch.cfg.n_qpus
    for phys in range(len(qubits)):
        qpu = arch.qpu_of_phys(phys)
        if isinstance(qpu, bool) or not isinstance(qpu, Integral):
            raise ValueError(
                f"qpu_of_phys({phys}) must return an integer QPU index, got {qpu!r}"
            )
        if qpu < 0 or qpu >= n_qpus:
            raise ValueError(f"qpu_of_phys({phys}) returned out-of-range QPU {qpu}")
        phys_to_qpu.append(int(qpu))
    return qindex, phys_to_qpu


def _instruction_qpus(
    qargs: tuple[object, ...] | list[object],
    qindex: dict[object, int],
    phys_to_qpu: list[int],
) -> tuple[int, ...]:
    """Map operation qargs to QPU ids with a small fast-path for 0/1/2 qubits."""
    argc = len(qargs)
    if argc == 0:
        return ()
    if argc == 1:
        return (phys_to_qpu[qindex[qargs[0]]],)
    if argc == 2:
        return (phys_to_qpu[qindex[qargs[0]]], phys_to_qpu[qindex[qargs[1]]])
    return tuple(phys_to_qpu[qindex[q]] for q in qargs)


def _first_remote_partner(qpus: Sequence[int]) -> int | None:
    """Return the first QPU differing from the operation's leading QPU.

    :func:`quport.distributed.split_into_qpus` turns an operation on three or
    more qubits that spans several QPUs into one remote event, between the QPU
    of its first operand and the first operand sitting on a different QPU. The
    layered and topology estimators mirror that choice so that every view of a
    circuit agrees on how many remote events it contains: the split program, the
    remote-op manifest, and all three schedule estimators.

    Returns ``None`` when every operand shares one QPU, i.e. the operation is
    local and costs local two-qubit time.
    """
    first = qpus[0]
    return next((qpu for qpu in qpus[1:] if qpu != first), None)


def _dag_layer_work(
    mapped: QuantumCircuit, arch: MultiQPUArchitecture, lat: _ValidatedLatencyValues
) -> Iterator[tuple[float, list[QpuEdge]]]:
    """Yield the longest local gate and the remote pairs in each DAG layer."""
    from qiskit.converters import circuit_to_dag

    global_barriers = [
        index
        for index, instruction in enumerate(mapped.data)
        if isinstance(instruction.operation, Barrier) and not instruction.qubits
    ]
    if global_barriers and mapped.num_qubits:
        # Qiskit's layer iterator drops zero-wire barriers. QuPort treats
        # them as global synchronizations, so put them on the quantum wires.
        mapped = mapped.copy()
        qubits = tuple(mapped.qubits)
        for index in global_barriers:
            instruction = mapped.data[index]
            mapped.data[index] = instruction.replace(
                operation=Barrier(len(qubits), label=instruction.operation.label),
                qubits=qubits,
            )

    qindex, phys_to_qpu = _qubit_qpu_indices(mapped, arch)
    for layer in circuit_to_dag(mapped).layers():
        local_duration = 0.0
        remote_pairs: list[QpuEdge] = []
        for node in layer["graph"].op_nodes():
            if is_directive(node.op) or not node.qargs:
                continue
            qpus = _instruction_qpus(node.qargs, qindex, phys_to_qpu)
            partner = _first_remote_partner(qpus)
            if partner is not None:
                remote_pairs.append((min(qpus[0], partner), max(qpus[0], partner)))
                continue
            if len(qpus) == 1:
                duration = lat.oneq
            elif is_standard_gate(node.op, "swap"):
                duration = lat.swap
            else:
                duration = lat.twoq
            local_duration = max(local_duration, duration)
        yield local_duration, remote_pairs


def _classical_wires(instruction: Any) -> list[Any]:
    """Every classical bit and variable ``instruction`` reads or writes.

    ``instruction.clbits`` names only the bits an operation takes as arguments.
    A classical ``store`` names its target and source inside expressions, and
    a control-flow block can test a variable, or use one in its body, without
    naming it there either; Qiskit's DAG follows those as wires, and so must a
    list scheduler, or feedforward through a copied bit starts before the
    measurement it reads. A variable backed by a bit or register stands for
    those bits.
    """
    wires: list[Any] = list(instruction.clbits)
    operation = instruction.operation
    references: list[Any] = []
    if isinstance(operation, Store):
        references.extend((operation.lvalue, operation.rvalue))
    if isinstance(operation, ControlFlowOp):
        condition = getattr(operation, "condition", None)
        if isinstance(condition, tuple):
            condition = condition[0]
        references.extend((condition, getattr(operation, "target", None)))
        for block in operation.blocks:
            wires.extend(block.iter_captured_vars())
    for reference in references:
        if isinstance(reference, Clbit):
            wires.append(reference)
        elif isinstance(reference, ClassicalRegister):
            wires.extend(reference)
        elif isinstance(reference, expr.Expr):
            for var in expr.iter_vars(reference):
                if isinstance(var.var, Clbit):
                    wires.append(var.var)
                elif isinstance(var.var, ClassicalRegister):
                    wires.extend(var.var)
                else:
                    wires.append(var)
    return list(dict.fromkeys(wires))


def estimate_parallel_makespan(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
) -> ScheduleSummary:
    """Estimate execution makespan assuming QPUs run in parallel with sync on remote ops.

    Model (coarse):
    - Each QPU has its own timeline.
    - Local gates add (oneq/twoq/swap) to that QPU's time.
    - Remote ops require:
        * every involved QPU to reach a synchronization point -- for an
          operation on three or more qubits that is each QPU holding an
          operand, not only the two endpoints its manifest entry names
        * add remote cost to each of those timelines (EPR + RTT + overhead)
    - An operation that touches a classical bit waits for the previous
      operation on that bit, whichever QPU ran it, so feedforward cannot start
      before the measurement it reads.
    - A barrier consumes no time but synchronizes the QPUs it spans.

    This is intended for *comparative* studies across mappings/topologies.
    """
    lat = _validate_schedule_inputs(arch, model)
    # Validate QPU mappings before downstream splitting/scheduling logic.
    qindex, phys_to_qpu = _qubit_qpu_indices(mapped, arch)

    t = [0.0] * arch.cfg.n_qpus

    # Build a simplified linear scan over original circuit instructions, applying costs.

    # The remote events, chosen exactly as split_into_qpus chooses them. They
    # are read off the circuit rather than off a split, which a circuit with
    # classical variables cannot be turned into, but which every estimator
    # here can schedule.
    remote_indices = _cross_qpu_operation_indices(mapped, arch)
    remote_cost = lat.remote_cost() if remote_indices else 0.0
    steps = 0
    # When each classical bit and variable was last touched. A measurement on
    # one QPU and the conditional on another that reads it share no qubit, so
    # the QPU timelines alone would let the conditional run first.
    classical_ready: dict[Any, float] = {}

    for idx, inst in enumerate(mapped.data):
        wires = _classical_wires(inst)
        after = max((classical_ready.get(wire, 0.0) for wire in wires), default=0.0)
        if not inst.qubits and not isinstance(inst.operation, Barrier):
            # A classical store, or a block acting on classical data only,
            # takes no QPU time and synchronizes no QPU, but it carries data:
            # whatever reads what it writes waits for what it read.
            for wire in wires:
                classical_ready[wire] = after
            continue
        # Compiler directives (barriers) synchronize but consume no time; they
        # are never RemoteOps (split_into_qpus handles them separately). A
        # barrier with no qubits spans the whole machine.
        if getattr(inst.operation, "_directive", False):
            spanned = set(_instruction_qpus(inst.qubits, qindex, phys_to_qpu))
            if not inst.qubits:
                spanned = set(range(len(t)))
            if spanned:
                sync_time = max(t[qpu] for qpu in spanned)
                for qpu in spanned:
                    t[qpu] = sync_time
            continue
        qpus = _instruction_qpus(inst.qubits, qindex, phys_to_qpu)
        if idx in remote_indices:
            # Still one remote event, as split_into_qpus counts it, but every
            # QPU holding an operand takes part: a wide operation cannot start
            # while one of its qubits is still busy elsewhere.
            participants = tuple(dict.fromkeys(qpus))
            sync_time = max([t[qpu] for qpu in participants] + [after])
            finish = sync_time + remote_cost
            for qpu in participants:
                t[qpu] = finish
            steps += 1
        else:
            if len(qpus) == 1:
                qpu = qpus[0]
                t[qpu] = max(t[qpu], after) + lat.oneq
                finish = t[qpu]
            elif len(qpus) == 2:
                qpu0, qpu1 = qpus
                if qpu0 == qpu1:
                    duration = (
                        lat.swap
                        if is_standard_gate(inst.operation, "swap")
                        else lat.twoq
                    )
                    t[qpu0] = max(t[qpu0], after) + duration
                    finish = t[qpu0]
                else:
                    # should have been remote op; be safe
                    sync_time = max(t[qpu0], t[qpu1], after)
                    t[qpu0] = sync_time + remote_cost
                    t[qpu1] = sync_time + remote_cost
                    finish = t[qpu0]
                    steps += 1
            else:
                # conservative: serialize on first qpu
                t[qpus[0]] = max(t[qpus[0]], after) + lat.twoq
                finish = t[qpus[0]]
        for wire in wires:
            classical_ready[wire] = finish

    makespan = validate_finite_result(max(t), label="schedule makespan")
    return ScheduleSummary(
        makespan=makespan, steps=steps, remote_ops=len(remote_indices)
    )


def estimate_parallel_makespan_layered(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
) -> ScheduleSummary:
    """Estimate a parallel makespan using a DAG-layer scheduler with comm-port constraints.

    This is a more *paper-friendly* estimator than :func:`estimate_parallel_makespan`.

    Key differences
    ---------------
    - Uses the circuit DAG layers (i.e., an approximate parallel schedule under gate dependencies).
    - Within a layer, local ops on different QPUs are assumed to proceed in parallel.
    - Remote ops in the same layer are executed in parallel **up to comm port capacity**.

    Remote ops are charged in "rounds", each QPU taking part in at most
    `arch.cfg.comm_qubits_per_qpu` remote ops per round. The round count is the
    per-QPU lower bound ``ceil(max remote ops on one QPU / comm ports)``, not
    the result of packing the ops: three QPUs exchanging pairwise with one port
    each need three rounds and are charged two. That optimism is of a piece with
    the best-case model below; :func:`estimate_parallel_makespan_topology`
    packs the rounds explicitly.

    The per-layer duration is computed as:
        max(local_layer_duration, remote_rounds * remote_cost)

    This corresponds to a best-case overlap model where remote communication can be pipelined
    alongside local compute when it uses distinct comm resources.
    """
    lat = _validate_schedule_inputs(arch, model)

    n_qpus = arch.cfg.n_qpus
    comm_ports = _validated_nonnegative_int(
        arch.cfg.comm_qubits_per_qpu, label="comm_qubits_per_qpu"
    )

    layer_times: list[float] = []
    total_remote = 0
    steps = 0

    for layer_local, remote_pairs in _dag_layer_work(mapped, arch, lat):
        steps += 1

        # Compute number of remote rounds needed given comm port capacity.
        if not remote_pairs:
            layer_time = layer_local
        else:
            total_remote += len(remote_pairs)
            if comm_ports <= 0:
                # Remote ops infeasible: penalize each unschedulable remote op.
                layer_time = max(layer_local, UNSCHEDULABLE_PENALTY * len(remote_pairs))
            else:
                # Lower bound via per-QPU degree/port
                deg = [0] * n_qpus
                for a, b in remote_pairs:
                    deg[a] += 1
                    deg[b] += 1
                max_deg = max(deg, default=0)
                rounds = (max_deg + comm_ports - 1) // comm_ports
                layer_time = max(layer_local, rounds * lat.remote_cost())

        layer_times.append(layer_time)

    makespan = _sum_latency_terms(*layer_times, label="schedule makespan")
    return ScheduleSummary(makespan=makespan, steps=steps, remote_ops=total_remote)


def _json_ready_nonnegative_int(value: object, *, label: str) -> int:
    """Validate an integer schedule-manifest field before JSON export."""
    return _validated_nonnegative_int(value, label=label)


def _json_ready_nonnegative_float(value: object, *, label: str) -> float:
    """Validate a finite non-negative timing field before JSON export."""
    return _validated_nonnegative_finite(value, label=label)


def _json_ready_pair(value: object, *, label: str) -> list[int]:
    """Validate an unordered non-self QPU/link pair and return a JSON list."""
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError(f"{label} must be a 2-tuple")
    a = _json_ready_nonnegative_int(value[0], label=f"{label}[0]")
    b = _json_ready_nonnegative_int(value[1], label=f"{label}[1]")
    if a == b:
        raise ValueError(f"{label} entries must be distinct")
    return [a, b]


@dataclass(frozen=True)
class TopologyScheduleSummary:
    """Topology- and resource-aware schedule summary (paper-friendly)."""

    makespan: float
    layers: int
    remote_ops: int
    remote_rounds: int
    peak_link_util: int
    peak_qpu_ports_used: int

    def to_dict(self) -> dict[str, float | int]:
        """Return a stable JSON-ready representation of the summary."""
        return {
            "makespan": _json_ready_nonnegative_float(
                self.makespan, label="summary.makespan"
            ),
            "layers": _json_ready_nonnegative_int(self.layers, label="summary.layers"),
            "remote_ops": _json_ready_nonnegative_int(
                self.remote_ops, label="summary.remote_ops"
            ),
            "remote_rounds": _json_ready_nonnegative_int(
                self.remote_rounds, label="summary.remote_rounds"
            ),
            "peak_link_util": _json_ready_nonnegative_int(
                self.peak_link_util, label="summary.peak_link_util"
            ),
            "peak_qpu_ports_used": _json_ready_nonnegative_int(
                self.peak_qpu_ports_used, label="summary.peak_qpu_ports_used"
            ),
        }


@dataclass(frozen=True)
class RemoteRoundTrace:
    """Resource usage for one packed remote-operation communication round.

    ``start_time`` and ``end_time`` are absolute offsets in the schedule plan.
    They make the trace directly consumable by simulators and visualization tools
    without re-integrating layer and round durations from the summary.

    A round is one of two kinds, and ``unschedulable_ops`` tells them apart:

    ``unschedulable_ops == 0``
        A real round. ``qpu_pairs`` lists the operations placed in it, one entry
        each, and ``qpu_ports_used`` and ``link_utilization`` are exactly what
        those operations consume.
    ``unschedulable_ops > 0``
        A penalty round for an operation no port, link, or route could serve:
        ``unschedulable_ops`` is 1, and the round lasts one
        :data:`UNSCHEDULABLE_PENALTY`. ``qpu_pairs`` still names the operation,
        so the count of operations a round accounts for is ``unschedulable_ops
        or len(qpu_pairs)`` -- never their sum, which would count a penalty
        operation twice.
    """

    layer_index: int
    round_index: int
    qpu_pairs: tuple[tuple[int, int], ...]
    duration: float
    qpu_ports_used: tuple[int, ...]
    link_utilization: tuple[tuple[tuple[int, int], int], ...]
    unschedulable_ops: int = 0
    start_time: float = 0.0
    end_time: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-ready representation of this communication round."""
        return {
            "layer_index": _json_ready_nonnegative_int(
                self.layer_index, label="round.layer_index"
            ),
            "round_index": _json_ready_nonnegative_int(
                self.round_index, label="round.round_index"
            ),
            "qpu_pairs": [
                _json_ready_pair(pair, label=f"round.qpu_pairs[{idx}]")
                for idx, pair in enumerate(self.qpu_pairs)
            ],
            "duration": _json_ready_nonnegative_float(
                self.duration, label="round.duration"
            ),
            "qpu_ports_used": [
                _json_ready_nonnegative_int(
                    port_count, label=f"round.qpu_ports_used[{idx}]"
                )
                for idx, port_count in enumerate(self.qpu_ports_used)
            ],
            "link_utilization": [
                {
                    "edge": _json_ready_pair(
                        edge, label=f"round.link_utilization[{idx}].edge"
                    ),
                    "count": _json_ready_nonnegative_int(
                        count, label=f"round.link_utilization[{idx}].count"
                    ),
                }
                for idx, (edge, count) in enumerate(self.link_utilization)
            ],
            "unschedulable_ops": _json_ready_nonnegative_int(
                self.unschedulable_ops, label="round.unschedulable_ops"
            ),
            "start_time": _json_ready_nonnegative_float(
                self.start_time, label="round.start_time"
            ),
            "end_time": _json_ready_nonnegative_float(
                self.end_time, label="round.end_time"
            ),
        }


@dataclass(frozen=True)
class LayerScheduleTrace:
    """Detailed schedule trace for one circuit DAG layer.

    ``start_time`` and ``end_time`` are absolute offsets in the schedule plan.
    Local work is assumed to occupy the layer interval while remote rounds are
    serialized from ``start_time`` until their cumulative duration is complete.
    """

    layer_index: int
    local_duration: float
    remote_ops: int
    remote_rounds: tuple[RemoteRoundTrace, ...]
    duration: float
    start_time: float = 0.0
    end_time: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-ready representation of this DAG-layer schedule."""
        return {
            "layer_index": _json_ready_nonnegative_int(
                self.layer_index, label="layer.layer_index"
            ),
            "local_duration": _json_ready_nonnegative_float(
                self.local_duration, label="layer.local_duration"
            ),
            "remote_ops": _json_ready_nonnegative_int(
                self.remote_ops, label="layer.remote_ops"
            ),
            "remote_rounds": [
                round_trace.to_dict() for round_trace in self.remote_rounds
            ],
            "duration": _json_ready_nonnegative_float(
                self.duration, label="layer.duration"
            ),
            "start_time": _json_ready_nonnegative_float(
                self.start_time, label="layer.start_time"
            ),
            "end_time": _json_ready_nonnegative_float(
                self.end_time, label="layer.end_time"
            ),
        }


@dataclass(frozen=True)
class TopologySchedulePlan:
    """Topology schedule summary plus per-layer/per-round trace details."""

    summary: TopologyScheduleSummary
    layers: tuple[LayerScheduleTrace, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-ready schedule manifest.

        The manifest preserves absolute layer and round timing, resource usage,
        and unschedulable penalty rounds, making compiled schedules easier to
        feed into visualization, simulation, or artifact-export workflows.
        """
        return {
            "summary": self.summary.to_dict(),
            "layers": [layer.to_dict() for layer in self.layers],
        }


@dataclass(frozen=True)
class _NetworkLimits:
    """Interconnect limits the topology-aware estimator schedules against."""

    link_capacity: int
    switch_like: bool
    switch_parallel_links: int
    switch_reconfig_delay: float


def _network_limits(cfg: MultiQPUConfig) -> _NetworkLimits:
    """Validate and resolve the interconnect limits of ``cfg``.

    The switch budgets only apply to a switch-like fabric, so they are read --
    and validated -- only there. Clos counts as one only with the two ports its
    2-level approximation needs; with one port it falls back to a ring.
    """
    link_capacity = _validated_nonnegative_int(
        getattr(cfg, "link_capacity", 1), label="link_capacity"
    )
    ports = _validated_nonnegative_int(
        cfg.comm_qubits_per_qpu, label="comm_qubits_per_qpu"
    )
    switch_like = cfg.inter_topology in ("switch", "mesh") or (
        cfg.inter_topology == "clos" and ports >= 2
    )
    switch_parallel_links = 1_000_000
    switch_reconfig_delay = 0.0
    if switch_like:
        switch_parallel_links = _validated_nonnegative_int(
            getattr(cfg, "switch_parallel_links", 1_000_000),
            label="switch_parallel_links",
        )
        switch_reconfig_delay = _validated_nonnegative_finite(
            getattr(cfg, "switch_reconfig_delay", 0.0), label="switch_reconfig_delay"
        )
    return _NetworkLimits(
        link_capacity=link_capacity,
        switch_like=switch_like,
        switch_parallel_links=switch_parallel_links,
        switch_reconfig_delay=switch_reconfig_delay,
    )


def validate_network_limits(cfg: MultiQPUConfig) -> None:
    """Check the interconnect limits the schedule estimators read, up front.

    The estimators read ``link_capacity`` -- and, on a switch-like fabric,
    ``switch_parallel_links`` and ``switch_reconfig_delay`` -- only once they
    reach the remote operations, which in a compile comes after partitioning
    and routing. This runs the same checks without scheduling anything.
    """
    _network_limits(cfg)


def _effective_classical_rtt(
    cfg: MultiQPUConfig, lat: _ValidatedLatencyValues
) -> float:
    """Compute effective classical RTT under optional overlap (latency hiding)."""
    async_classical = _validated_bool(
        getattr(cfg, "async_classical", False), label="async_classical"
    )
    if async_classical:
        overlap = _validated_nonnegative_finite(
            getattr(cfg, "async_overlap", 0.0), label="async_overlap"
        )
        overlap = min(1.0, overlap)
        return lat.classical_rtt * (1.0 - overlap)
    return lat.classical_rtt


def _topology_schedule_plan(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
) -> TopologySchedulePlan:
    """Build a topology-aware schedule summary and detailed trace.

    Compared to :func:`estimate_parallel_makespan_layered`, this estimator:

    - respects comm port capacity (comm qubits per QPU)
    - respects per-link capacity on the inter-QPU topology
    - charges remote ops proportional to QPU distance (hop count)
    - optionally includes a per-round switch reconfiguration delay

    This is intended for paper plots comparing different topologies/port budgets.

    Notes
    -----
    - We use Qiskit's DAG layers as a dependency-aware parallelization heuristic.
    - Within each layer, local ops are parallel across QPUs.
    - Remote ops are packed into rounds using a greedy algorithm.

    The public summary function projects this plan down to the historical
    :class:`TopologyScheduleSummary` return type.
    """
    lat = _validate_schedule_inputs(arch, model)

    cfg = arch.cfg
    n_qpus = cfg.n_qpus
    ports = _validated_nonnegative_int(
        cfg.comm_qubits_per_qpu, label="comm_qubits_per_qpu"
    )
    limits = _network_limits(cfg)
    link_cap = limits.link_capacity
    is_switch_like = limits.switch_like
    sw_pairs_cap = limits.switch_parallel_links
    sw_reconf = limits.switch_reconfig_delay

    sp = arch.qpu_shortest_paths()
    classical_eff = _effective_classical_rtt(cfg, lat)

    total = 0.0
    layers = 0
    total_remote = 0
    total_rounds = 0
    peak_link = 0
    peak_ports = 0
    layer_traces: list[LayerScheduleTrace] = []

    edge_cache: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    hop_cache: dict[tuple[int, int], int] = {}
    cost_cache: dict[tuple[int, int], float] = {}

    def pair_key(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    def hops_for(a: int, b: int) -> int:
        key = pair_key(a, b)
        if key not in hop_cache:
            hop_cache[key] = sp.dist[a][b]
        return hop_cache[key]

    def edges_for(a: int, b: int) -> tuple[tuple[int, int], ...]:
        # Route the canonical orientation, not the one the caller happened to
        # pass. A BFS next-hop table need not be reversal-symmetric, so
        # `path_edges(sp, a, b)` and `path_edges(sp, b, a)` can name different
        # links of the same length; caching either under an unordered key would
        # make an operation's route depend on the orientation it was first seen
        # with, and disagree with every other reader of the same pair.
        key = pair_key(a, b)
        cached = edge_cache.get(key)
        if cached is None:
            cached = tuple(path_edges(sp, key[0], key[1]))
            edge_cache[key] = cached
        return cached

    def is_reachable(a: int, b: int) -> bool:
        return hops_for(a, b) < UNREACHABLE_DISTANCE

    def remote_cost(a: int, b: int) -> float:
        key = pair_key(a, b)
        if key not in cost_cache:
            hops = hop_cache.get(key)
            if hops is None:
                hops = sp.dist[a][b]
                hop_cache[key] = hops
            if hops >= UNREACHABLE_DISTANCE:
                cost_cache[key] = UNSCHEDULABLE_PENALTY
            else:
                # EPR generation cost grows with hops (entanglement swapping / path loss proxy)
                cost_cache[key] = lat.remote_cost(
                    hops=hops, classical_rtt=classical_eff, reconfiguration=sw_reconf
                )
        return cost_cache[key]

    def append_unschedulable_round_trace(
        a: int,
        b: int,
        round_traces: list[RemoteRoundTrace],
        *,
        layer_start: float,
        elapsed_rounds_time: float,
        qpu_ports_used: tuple[int, ...] | None = None,
    ) -> float:
        """Append one penalty round and return updated remote-round elapsed time."""
        round_start = layer_start + elapsed_rounds_time
        elapsed_rounds_time += UNSCHEDULABLE_PENALTY
        round_traces.append(
            RemoteRoundTrace(
                layer_index=layers - 1,
                round_index=len(round_traces),
                qpu_pairs=(pair_key(a, b),),
                duration=UNSCHEDULABLE_PENALTY,
                qpu_ports_used=qpu_ports_used or (0,) * n_qpus,
                link_utilization=(),
                unschedulable_ops=1,
                start_time=round_start,
                end_time=layer_start + elapsed_rounds_time,
            )
        )
        return elapsed_rounds_time

    def append_layer_trace(
        *,
        local_duration: float,
        remote_ops: int,
        remote_rounds: list[RemoteRoundTrace],
        duration: float,
        layer_start: float,
    ) -> None:
        layer_traces.append(
            LayerScheduleTrace(
                layer_index=layers - 1,
                local_duration=local_duration,
                remote_ops=remote_ops,
                remote_rounds=tuple(remote_rounds),
                duration=duration,
                start_time=layer_start,
                end_time=layer_start + duration,
            )
        )

    for layer_local, remote_pairs in _dag_layer_work(mapped, arch, lat):
        layer_start = total
        layers += 1

        if not remote_pairs:
            total += layer_local
            append_layer_trace(
                local_duration=layer_local,
                remote_ops=0,
                remote_rounds=[],
                duration=layer_local,
                layer_start=layer_start,
            )
            continue

        total_remote += len(remote_pairs)
        round_traces: list[RemoteRoundTrace] = []

        if ports <= 0 or link_cap == 0:
            # Remote ops impossible: either no comm ports or zero link capacity.
            unschedulable_ops = len(remote_pairs)
            rounds_time = 0.0
            for a, b in remote_pairs:
                rounds_time = append_unschedulable_round_trace(
                    a,
                    b,
                    round_traces,
                    layer_start=layer_start,
                    elapsed_rounds_time=rounds_time,
                )
            layer_time = max(layer_local, rounds_time)
            total += layer_time
            total_rounds += unschedulable_ops
            append_layer_trace(
                local_duration=layer_local,
                remote_ops=len(remote_pairs),
                remote_rounds=round_traces,
                duration=layer_time,
                layer_start=layer_start,
            )
            continue

        reachable_pairs: list[tuple[int, int]] = []
        unreachable_pairs = 0
        for a, b in remote_pairs:
            if is_reachable(a, b):
                reachable_pairs.append((a, b))
            else:
                unreachable_pairs += 1

        rounds_time = 0.0
        rounds_here = unreachable_pairs
        for a, b in remote_pairs:
            if not is_reachable(a, b):
                rounds_time = append_unschedulable_round_trace(
                    a,
                    b,
                    round_traces,
                    layer_start=layer_start,
                    elapsed_rounds_time=rounds_time,
                )

        # Greedy round packing with port + link constraints for reachable pairs.
        remaining = sorted(
            reachable_pairs,
            key=lambda ab: hops_for(ab[0], ab[1]),
            reverse=True,
        )

        # Fast path: zero switch pair budget makes every remaining reachable op unschedulable.
        if is_switch_like and sw_pairs_cap == 0 and remaining:
            for a, b in remaining:
                rounds_time = append_unschedulable_round_trace(
                    a,
                    b,
                    round_traces,
                    layer_start=layer_start,
                    elapsed_rounds_time=rounds_time,
                )
            rounds_here += len(remaining)
            remaining = []

        while remaining:
            used_ports = [0] * n_qpus
            # A plain dict, not a defaultdict: the feasibility probe below reads
            # an edge that may never be used, and a defaultdict would insert it
            # at zero. Those phantom entries reach `link_utilization`, which is
            # supposed to say what the round's placed operations consume.
            used_link: dict[tuple[int, int], int] = {}  # edge->count
            used_pairs: set[tuple[int, int]] = set()
            placed_pairs: list[tuple[int, int]] = []
            placed_any = False
            round_max_cost = 0.0

            next_remaining: list[tuple[int, int]] = []
            for a, b in remaining:
                if used_ports[a] >= ports or used_ports[b] >= ports:
                    next_remaining.append((a, b))
                    continue

                # switch network optional cap on distinct pairs
                key = pair_key(a, b)
                if (
                    is_switch_like
                    and len(used_pairs) >= sw_pairs_cap
                    and key not in used_pairs
                ):
                    next_remaining.append((a, b))
                    continue

                edges = edges_for(a, b)
                feasible = True
                for e in edges:
                    if used_link.get(e, 0) >= link_cap:
                        feasible = False
                        break
                if not feasible:
                    next_remaining.append((a, b))
                    continue

                # place op
                placed_pairs.append(key)
                used_ports[a] += 1
                used_ports[b] += 1
                peak_ports = max(peak_ports, used_ports[a], used_ports[b])
                used_pairs.add(key)
                for e in edges:
                    carried = used_link.get(e, 0) + 1
                    used_link[e] = carried
                    peak_link = max(peak_link, carried)

                placed_any = True
                round_max_cost = max(round_max_cost, remote_cost(a, b))

            if not placed_any:
                # Termination guard, not a costing path. Every round starts with
                # empty port/link/pair usage, so the three deferral tests above
                # reduce to ports <= 0, link_capacity == 0 and switch_parallel_links
                # == 0 -- each already diverted by a fast path before this loop.
                # A round that places nothing would leave `remaining` unchanged and
                # spin forever, so charge one penalty round and defer the rest.
                skipped = remaining[0]
                next_remaining = remaining[1:]
                rounds_time = append_unschedulable_round_trace(
                    skipped[0],
                    skipped[1],
                    round_traces,
                    layer_start=layer_start,
                    elapsed_rounds_time=rounds_time,
                    qpu_ports_used=tuple(used_ports),
                )
                rounds_here += 1
                remaining = next_remaining
                continue

            remaining = next_remaining

            # Use one rounded absolute boundary for this round's end and the
            # next round's start, even when summing durations loses precision.
            round_start = layer_start + rounds_time
            rounds_time += round_max_cost
            rounds_here += 1
            round_traces.append(
                RemoteRoundTrace(
                    layer_index=layers - 1,
                    round_index=len(round_traces),
                    qpu_pairs=tuple(placed_pairs),
                    duration=round_max_cost,
                    qpu_ports_used=tuple(used_ports),
                    link_utilization=tuple(sorted(used_link.items())),
                    start_time=round_start,
                    end_time=layer_start + rounds_time,
                )
            )

        total_rounds += rounds_here
        layer_time = max(layer_local, rounds_time)
        total += layer_time
        append_layer_trace(
            local_duration=layer_local,
            remote_ops=len(remote_pairs),
            remote_rounds=round_traces,
            duration=layer_time,
            layer_start=layer_start,
        )

    summary = TopologyScheduleSummary(
        makespan=validate_finite_result(total, label="schedule makespan"),
        layers=layers,
        remote_ops=total_remote,
        remote_rounds=total_rounds,
        peak_link_util=peak_link,
        peak_qpu_ports_used=peak_ports,
    )
    return TopologySchedulePlan(summary=summary, layers=tuple(layer_traces))


def estimate_parallel_makespan_topology(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
) -> TopologyScheduleSummary:
    """Estimate makespan with **comm-port + link-capacity** constraints."""
    return _topology_schedule_plan(mapped, arch, model).summary


def estimate_topology_schedule_plan(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
) -> TopologySchedulePlan:
    """Return a topology-aware schedule summary plus per-layer/per-round trace.

    The trace exposes which QPU pairs were packed into each communication round,
    per-QPU port usage, per-link utilization, and unschedulable penalty rounds.
    """
    return _topology_schedule_plan(mapped, arch, model)


def _is_pair_sequence(items: object) -> bool:
    """Recognize two-field records from dataclasses or a JSON round trip."""
    return isinstance(items, (tuple, list)) and all(
        isinstance(item, (tuple, list)) and len(item) == 2 for item in items
    )


def _audit_numeric_problems(
    counts: Sequence[tuple[str, object]], durations: Sequence[tuple[str, object]]
) -> list[str]:
    """Check that values are safe to compare and use in schedule arithmetic."""
    problems: list[str] = []
    for label, count in counts:
        if is_boolean(count) or not isinstance(count, Integral) or count < 0:
            problems.append(f"{label} is {count!r}, not a non-negative integer")
    for label, duration in durations:
        try:
            valid = (
                not is_boolean(duration)
                and isinstance(duration, Real)
                and cast(float, duration) >= 0
                and math.isfinite(duration)
            )
        except OverflowError:
            valid = False
        if not valid:
            problems.append(
                f"{label} is {duration!r}, not a finite non-negative number"
            )
    return problems


def audit_topology_schedule_plan(
    plan: TopologySchedulePlan,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
    mapped: QuantumCircuit | None = None,
) -> tuple[str, ...]:
    """Re-derive a schedule plan's numbers from the outside, and report mismatches.

    The estimator computes the summary and the trace in one pass, which means
    nothing in it cross-checks the two, or checks either against the resource
    budgets the plan claims to respect. A downstream consumer of
    ``schedule_trace.json`` has no way to tell a sound manifest from a
    self-consistent-looking wrong one. This walks the finished plan and rebuilds
    each figure independently:

    - layer and round intervals chain, accounting for the legacy rounding of
      round ends, and adding each duration to its ``start_time`` agrees with
      ``end_time`` within floating-point rounding;
    - a layer lasts ``max(local_duration, sum of its round durations)``;
    - each round's ``qpu_ports_used`` and ``link_utilization`` are exactly what
      routing its ``qpu_pairs`` over shortest paths consumes, and neither exceeds
      ``comm_qubits_per_qpu`` or ``link_capacity``; on a switch-like fabric a
      round also holds at most ``switch_parallel_links`` distinct pairs;
    - each round lasts as long as its slowest placed operation;
    - a penalty round stands for exactly one operation, which no port, link,
      or route could serve, and consumes no port or link;
    - the six summary fields agree with the trace they summarise.

    Passing ``mapped`` also checks each layer's local duration and the multiset
    of QPU pairs the rounds must serve, counted the way
    :func:`quport.distributed.split_into_qpus` counts remote operations.

    What this does *not* re-derive is the cost model itself -- per-hop EPR time,
    classical-RTT overlap, and the round-packing policy are taken as given, since
    they are modelling choices rather than claims. It checks that the plan is a
    faithful, feasible account of those choices.

    Returns
    -------
    tuple[str, ...]
        One description per inconsistency, in the order found. Empty means every
        figure was reproduced.
    """
    lat = _validate_schedule_inputs(arch, model)
    cfg = arch.cfg
    n_qpus = cfg.n_qpus
    sp = arch.qpu_shortest_paths()
    ports = _validated_nonnegative_int(
        cfg.comm_qubits_per_qpu, label="comm_qubits_per_qpu"
    )
    limits = _network_limits(cfg)
    link_cap = limits.link_capacity
    reconfig = limits.switch_reconfig_delay
    classical_eff = _effective_classical_rtt(cfg, lat)
    # The estimator places a remote operation unless one of these holds; only
    # then does it charge a penalty round instead.
    nothing_serves = (
        ports <= 0
        or link_cap == 0
        or (limits.switch_like and limits.switch_parallel_links == 0)
    )

    summary = plan.summary
    problems = _audit_numeric_problems(
        (
            ("summary.layers", summary.layers),
            ("summary.remote_ops", summary.remote_ops),
            ("summary.remote_rounds", summary.remote_rounds),
            ("summary.peak_link_util", summary.peak_link_util),
            ("summary.peak_qpu_ports_used", summary.peak_qpu_ports_used),
        ),
        (("summary.makespan", summary.makespan),),
    )
    if problems:
        return tuple(problems)

    def close(left: float, right: float) -> bool:
        if not math.isfinite(left) or not math.isfinite(right) or min(left, right) < 0:
            return False
        if left == right:
            return True
        # These figures add nonnegative durations, so a few representable
        # steps of slack cover float rounding without hiding small durations
        # or appreciably moving an event late on a long timeline.
        return min(left, right) > 0 and abs(left - right) <= 4 * math.ulp(
            max(left, right)
        )

    elapsed = 0.0
    previous_layer_end = 0.0
    seen_rounds = 0
    seen_remote = 0
    peak_link = 0
    peak_ports = 0
    traced_pairs: list[Counter[QpuEdge]] = []

    for index, layer in enumerate(plan.layers):
        where = f"layer {index}"
        invalid = _audit_numeric_problems(
            (
                (f"{where}.layer_index", layer.layer_index),
                (f"{where}.remote_ops", layer.remote_ops),
            ),
            (
                (f"{where}.local_duration", layer.local_duration),
                (f"{where}.duration", layer.duration),
                (f"{where}.start_time", layer.start_time),
                (f"{where}.end_time", layer.end_time),
            ),
        )
        if invalid:
            return tuple(problems + invalid)
        layer_pairs: Counter[QpuEdge] = Counter()
        traced_pairs.append(layer_pairs)
        if layer.layer_index != index:
            problems.append(f"{where}: layer_index is {layer.layer_index}")
        if layer.start_time != previous_layer_end:
            problems.append(
                f"{where}: starts at {layer.start_time}, but the layers before it "
                f"end at {previous_layer_end}"
            )
        if layer.end_time < layer.start_time or not close(
            layer.end_time, layer.start_time + layer.duration
        ):
            problems.append(
                f"{where}: ends at {layer.end_time}, not start + duration "
                f"({layer.start_time + layer.duration})"
            )

        rounds_time = 0.0
        previous_round_end = layer.start_time
        previous_round_has_legacy_end = False
        for r_index, rnd in enumerate(layer.remote_rounds):
            spot = f"{where} round {r_index}"
            if not _is_pair_sequence(rnd.qpu_pairs):
                return (*problems, f"{spot}: each remote operation must name two QPUs")
            if not _is_pair_sequence(rnd.link_utilization):
                return (
                    *problems,
                    f"{spot}: each link utilization needs an edge and count",
                )
            if not isinstance(rnd.qpu_ports_used, (tuple, list)):
                return (
                    *problems,
                    f"{spot}: qpu_ports_used must be a sequence of counts",
                )
            invalid = _audit_numeric_problems(
                (
                    (f"{spot}.layer_index", rnd.layer_index),
                    (f"{spot}.round_index", rnd.round_index),
                    (f"{spot}.unschedulable_ops", rnd.unschedulable_ops),
                    *(
                        (f"{spot}.qpu_ports_used[{qpu}]", used)
                        for qpu, used in enumerate(rnd.qpu_ports_used)
                    ),
                    *(
                        (f"{spot}.link_utilization[{edge}].count", count)
                        for edge, count in rnd.link_utilization
                    ),
                ),
                (
                    (f"{spot}.duration", rnd.duration),
                    (f"{spot}.start_time", rnd.start_time),
                    (f"{spot}.end_time", rnd.end_time),
                ),
            )
            if invalid:
                return tuple(problems + invalid)
            if rnd.layer_index != index:
                problems.append(f"{spot}: layer_index is {rnd.layer_index}")
            if rnd.round_index != r_index:
                problems.append(f"{spot}: round_index is {rnd.round_index}")
            expected_start = layer.start_time + rounds_time
            # Older traces rounded a round end by adding its duration to
            # its already-rounded start. Their next start still came from
            # the cumulative durations, so recognize that exact pair only.
            legacy_join = (
                previous_round_has_legacy_end and rnd.start_time == expected_start
            )
            if rnd.start_time != previous_round_end and not legacy_join:
                problems.append(
                    f"{spot}: starts at {rnd.start_time}, but the rounds before it "
                    f"end at {previous_round_end}"
                )
            derived_round_end = rnd.start_time + rnd.duration
            if rnd.end_time < rnd.start_time or not close(
                rnd.end_time, derived_round_end
            ):
                problems.append(
                    f"{spot}: ends at {rnd.end_time}, not start + duration "
                    f"({derived_round_end})"
                )
            rounds_time += rnd.duration
            previous_round_end = rnd.end_time
            previous_round_has_legacy_end = (
                rnd.start_time == expected_start and rnd.end_time == derived_round_end
            )

            if len(rnd.qpu_ports_used) != n_qpus:
                problems.append(
                    f"{spot}: qpu_ports_used has {len(rnd.qpu_ports_used)} entries "
                    f"for {n_qpus} QPUs"
                )
            for qpu, used in enumerate(rnd.qpu_ports_used):
                if used > ports:
                    problems.append(
                        f"{spot}: QPU {qpu} holds {used} ports, budget is {ports}"
                    )
                peak_ports = max(peak_ports, used)
            for edge, count in rnd.link_utilization:
                if count > link_cap:
                    problems.append(
                        f"{spot}: link {edge} carries {count}, capacity is {link_cap}"
                    )
                peak_link = max(peak_link, count)

            valid_qpus = all(
                type(qpu) is int and 0 <= qpu < n_qpus
                for pair in rnd.qpu_pairs
                for qpu in pair
            )
            if not valid_qpus:
                # Checked first, for penalty rounds as well: nothing else about
                # a round can be judged once it names a QPU that does not exist.
                problems.append(
                    f"{spot}: pairs {list(rnd.qpu_pairs)} name a QPU outside the "
                    f"{n_qpus}-QPU architecture"
                )
            elif any(a == b for a, b in rnd.qpu_pairs):
                problems.append(
                    f"{spot}: pairs {list(rnd.qpu_pairs)} name one QPU twice, which "
                    "is not a remote operation"
                )
            elif rnd.unschedulable_ops:
                # A penalty round stands for one operation that could not be
                # placed, and is charged one penalty. It still lists the pair it
                # was going to serve, for diagnostics, so its operands are named
                # twice and count once.
                if not close(rnd.duration, UNSCHEDULABLE_PENALTY):
                    problems.append(
                        f"{spot}: penalty round lasts {rnd.duration}, "
                        f"not {UNSCHEDULABLE_PENALTY}"
                    )
                if rnd.unschedulable_ops != 1 or len(rnd.qpu_pairs) != 1:
                    # Folding operations into one penalty round charges one
                    # penalty for several, or hides a servable one beside an
                    # unservable one.
                    problems.append(
                        f"{spot}: names {len(rnd.qpu_pairs)} pairs for "
                        f"{rnd.unschedulable_ops} unschedulable operations; a "
                        "penalty round stands for exactly one"
                    )
                elif not nothing_serves and all(
                    sp.dist[a][b] < UNREACHABLE_DISTANCE for a, b in rnd.qpu_pairs
                ):
                    problems.append(
                        f"{spot}: is a penalty round for {list(rnd.qpu_pairs)}, which "
                        "a port, a link and a route are there to serve"
                    )
                if any(rnd.qpu_ports_used) or rnd.link_utilization:
                    problems.append(
                        f"{spot}: a penalty round places nothing, but reports ports "
                        f"{list(rnd.qpu_ports_used)} and links "
                        f"{list(rnd.link_utilization)}"
                    )
            elif not rnd.qpu_pairs:
                # The estimator only closes a round once it has placed an
                # operation, so a real round with none can only be padding.
                problems.append(f"{spot}: places no operation but lasts {rnd.duration}")
            elif any(sp.dist[a][b] >= UNREACHABLE_DISTANCE for a, b in rnd.qpu_pairs):
                # No route joins them, so no round can place the operation; the
                # estimator charges it as a penalty round instead.
                problems.append(
                    f"{spot}: places an operation between unreachable QPUs in "
                    f"{list(rnd.qpu_pairs)}; only a penalty round can stand for it"
                )
            else:
                distinct = len({tuple(sorted(pair)) for pair in rnd.qpu_pairs})
                if limits.switch_like and distinct > limits.switch_parallel_links:
                    problems.append(
                        f"{spot}: holds {distinct} distinct QPU pairs, the switch "
                        f"budget is {limits.switch_parallel_links}"
                    )
                expected_ports = [0] * n_qpus
                expected_link: dict[QpuEdge, int] = {}
                worst = 0.0
                for a, b in rnd.qpu_pairs:
                    expected_ports[a] += 1
                    expected_ports[b] += 1
                    for edge in path_edges(sp, min(a, b), max(a, b)):
                        expected_link[edge] = expected_link.get(edge, 0) + 1
                    try:
                        cost = lat.remote_cost(
                            hops=sp.dist[a][b],
                            classical_rtt=classical_eff,
                            reconfiguration=reconfig,
                        )
                    except ValueError:
                        cost = math.inf
                    worst = max(worst, cost)
                if tuple(expected_ports) != tuple(rnd.qpu_ports_used):
                    problems.append(
                        f"{spot}: reports ports {list(rnd.qpu_ports_used)}, but its "
                        f"pairs consume {expected_ports}"
                    )
                if tuple(sorted(expected_link.items())) != tuple(rnd.link_utilization):
                    problems.append(
                        f"{spot}: reports links {list(rnd.link_utilization)}, but its "
                        f"pairs consume {sorted(expected_link.items())}"
                    )
                if not close(rnd.duration, worst):
                    problems.append(
                        f"{spot}: lasts {rnd.duration}, but its slowest operation "
                        f"takes {worst}"
                    )

            if valid_qpus and mapped is not None:
                layer_pairs.update((min(a, b), max(a, b)) for a, b in rnd.qpu_pairs)
            seen_rounds += 1
            seen_remote += rnd.unschedulable_ops or len(rnd.qpu_pairs)

        expected_duration = max(layer.local_duration, rounds_time)
        legacy_layer_boundary = (
            previous_round_has_legacy_end
            and layer.end_time == layer.start_time + expected_duration
        )
        if (
            layer.remote_rounds
            and previous_round_end > layer.end_time
            and not legacy_layer_boundary
        ):
            problems.append(
                f"{where}: its last round ends at {previous_round_end}, "
                f"after the layer ends at {layer.end_time}"
            )
        if not close(layer.duration, expected_duration):
            problems.append(
                f"{where}: lasts {layer.duration}, not max(local {layer.local_duration},"
                f" rounds {rounds_time})"
            )
        counted = sum(
            rnd.unschedulable_ops or len(rnd.qpu_pairs) for rnd in layer.remote_rounds
        )
        if layer.remote_ops != counted:
            problems.append(
                f"{where}: claims {layer.remote_ops} remote ops, its rounds hold "
                f"{counted}"
            )
        elapsed += layer.duration
        previous_layer_end = layer.end_time

    if summary.layers != len(plan.layers):
        problems.append(
            f"summary: claims {summary.layers} layers, the trace has "
            f"{len(plan.layers)}"
        )
    if summary.makespan != previous_layer_end:
        problems.append(
            f"summary: makespan {summary.makespan}, but the trace ends at "
            f"{previous_layer_end}"
        )
    elif not close(summary.makespan, elapsed):
        problems.append(
            f"summary: makespan {summary.makespan}, layer durations sum to {elapsed}"
        )
    if summary.remote_ops != seen_remote:
        problems.append(
            f"summary: claims {summary.remote_ops} remote ops, the trace holds "
            f"{seen_remote}"
        )
    if summary.remote_rounds != seen_rounds:
        problems.append(
            f"summary: claims {summary.remote_rounds} rounds, the trace has "
            f"{seen_rounds}"
        )
    if summary.peak_link_util != peak_link:
        problems.append(
            f"summary: peak_link_util {summary.peak_link_util}, the trace peaks at "
            f"{peak_link}"
        )
    if summary.peak_qpu_ports_used != peak_ports:
        problems.append(
            f"summary: peak_qpu_ports_used {summary.peak_qpu_ports_used}, the trace "
            f"peaks at {peak_ports}"
        )

    if mapped is not None:
        circuit_layers = list(_dag_layer_work(mapped, arch, lat))
        actual = sum(len(pairs) for _local, pairs in circuit_layers)
        if summary.remote_ops != actual:
            problems.append(
                f"summary: accounts for {summary.remote_ops} remote ops, the circuit "
                f"has {actual} operations spanning more than one QPU"
            )
        if len(plan.layers) != len(circuit_layers):
            problems.append(
                f"trace has {len(plan.layers)} layers, the circuit has "
                f"{len(circuit_layers)} DAG layers"
            )
        for index, (layer, pairs, (local, circuit_pairs)) in enumerate(
            zip(plan.layers, traced_pairs, circuit_layers)
        ):
            if pairs != Counter(circuit_pairs):
                problems.append(
                    f"layer {index}: traces QPU pairs {sorted(pairs.elements())}, "
                    f"the circuit uses {sorted(circuit_pairs)}"
                )
            if not close(layer.local_duration, local):
                problems.append(
                    f"layer {index}: local duration is {layer.local_duration}, "
                    f"the circuit's local gates take {local}"
                )

    return tuple(problems)


def _cross_qpu_operation_indices(
    mapped: QuantumCircuit, arch: MultiQPUArchitecture
) -> set[int]:
    """Instruction indices of the operations that span more than one QPU."""
    qindex, phys_to_qpu = _qubit_qpu_indices(mapped, arch)
    indices: set[int] = set()
    for index, instruction in enumerate(mapped.data):
        if getattr(instruction.operation, "_directive", False):
            continue
        qpus = _instruction_qpus(instruction.qubits, qindex, phys_to_qpu)
        if len(qpus) >= 2 and _first_remote_partner(qpus) is not None:
            indices.add(index)
    return indices


# ---------------------------------------------------------------------------
# Entanglement-aware event-driven scheduling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntanglementScheduleSummary:
    """Makespan and resource usage under an aggregated entanglement plan.

    Attributes
    ----------
    makespan:
        End of the last activity on any qubit, comm port, or link.
    epr_pairs:
        EPR pairs the plan consumes, counting two per teleport block.
    entanglement_time:
        Total wall time links spend distributing entanglement, summed over
        links. Divided by ``makespan`` it gives average interconnect occupancy.
    unschedulable_gates:
        Cross-QPU gates that no port/link budget could serve. Each is charged
        :data:`UNSCHEDULABLE_PENALTY` so infeasible designs stay comparable
        rather than raising.
    peak_ports_in_use:
        Per QPU, the largest number of comm ports occupied at any instant. Never
        exceeds the QPU's port budget.
    port_busy_time / qpu_busy_time:
        Per QPU, total comm-port occupancy and total local gate time. Both are
        summed over transactions and gates respectively, so either can exceed the
        makespan: a QPU holds several ports at once and runs gates on disjoint
        qubits concurrently, and every one of those is counted.
    link_busy_time:
        Per inter-QPU link, total occupancy, sorted by link.
    """

    makespan: float
    blocks: int
    epr_pairs: int
    remote_gates: int
    unschedulable_gates: int
    entanglement_time: float
    peak_ports_in_use: tuple[int, ...]
    port_busy_time: tuple[float, ...]
    qpu_busy_time: tuple[float, ...]
    link_busy_time: tuple[tuple[QpuEdge, float], ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-ready representation of the summary."""
        return {
            "makespan": _json_ready_nonnegative_float(
                self.makespan, label="entanglement.makespan"
            ),
            "blocks": _json_ready_nonnegative_int(
                self.blocks, label="entanglement.blocks"
            ),
            "epr_pairs": _json_ready_nonnegative_int(
                self.epr_pairs, label="entanglement.epr_pairs"
            ),
            "remote_gates": _json_ready_nonnegative_int(
                self.remote_gates, label="entanglement.remote_gates"
            ),
            "unschedulable_gates": _json_ready_nonnegative_int(
                self.unschedulable_gates, label="entanglement.unschedulable_gates"
            ),
            "entanglement_time": _json_ready_nonnegative_float(
                self.entanglement_time, label="entanglement.entanglement_time"
            ),
            "peak_ports_in_use": [
                _json_ready_nonnegative_int(
                    value, label=f"entanglement.peak_ports_in_use[{index}]"
                )
                for index, value in enumerate(self.peak_ports_in_use)
            ],
            "port_busy_time": [
                _json_ready_nonnegative_float(
                    value, label=f"entanglement.port_busy_time[{index}]"
                )
                for index, value in enumerate(self.port_busy_time)
            ],
            "qpu_busy_time": [
                _json_ready_nonnegative_float(
                    value, label=f"entanglement.qpu_busy_time[{index}]"
                )
                for index, value in enumerate(self.qpu_busy_time)
            ],
            "link_busy_time": [
                {
                    "edge": _json_ready_pair(
                        edge, label=f"entanglement.link_busy_time[{index}].edge"
                    ),
                    "busy": _json_ready_nonnegative_float(
                        busy, label=f"entanglement.link_busy_time[{index}].busy"
                    ),
                }
                for index, (edge, busy) in enumerate(self.link_busy_time)
            ],
        }


class _ResourcePool:
    """A fixed set of interchangeable servers tracked by next-free time.

    ``acquire`` returns the earliest time any server frees up and removes it
    from the pool; ``release`` returns it with a new free time. Holding a server
    across many instructions is what lets a cat copy pin a comm port for its
    whole window.
    """

    __slots__ = ("_free", "capacity")

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._free: list[float] = [0.0] * capacity

    def available(self) -> bool:
        return bool(self._free)

    def acquire(self) -> float:
        return heapq.heappop(self._free)

    def release(self, free_at: float) -> None:
        heapq.heappush(self._free, free_at)

    def horizon(self) -> float:
        return max(self._free, default=0.0)


@dataclass
class _BlockRuntime:
    """Mutable schedule state for one in-flight communication block."""

    ready: float = 0.0
    port_start: float = 0.0
    host_available_at: float = 0.0
    hops: int = 0
    edges: tuple[QpuEdge, ...] = ()
    holds_port: bool = False
    feasible: bool = True


def estimate_entanglement_schedule(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
    *,
    plan: AggregationPlan | None = None,
    ports_per_qpu: int | Sequence[int] | None = None,
) -> EntanglementScheduleSummary:
    """Schedule a mapped circuit as an entanglement-resource-constrained system.

    How this differs from the other estimators
    ------------------------------------------
    :func:`estimate_parallel_makespan_layered` and
    :func:`estimate_parallel_makespan_topology` slice the circuit into DAG layers
    and charge each layer its slowest operation. That imposes a global barrier
    between layers, which over-serialises a machine whose QPUs only ever
    synchronise on shared qubits, and it charges one entanglement transaction per
    cross-QPU gate.

    This estimator instead runs an as-soon-as-possible list schedule in program
    order against explicit resources:

    - one timeline per physical qubit, so independent QPUs drift apart freely;
    - one per classical bit, so feedforward waits for the measurement it reads
      even when that measurement ran on another QPU;
    - a pool of ``comm_qubits_per_qpu`` ports per QPU. The host holds a port
      for the full block, while the root QPU needs one for establishment and
      for the return distribution of a teleport;
    - ``link_capacity`` channels on every inter-QPU link along the routed path;
    - hop-scaled, probabilistic entanglement distribution
      (:meth:`quport.config.LatencyModel.expected_epr_time`).

    Gates are grouped by :func:`quport.aggregation.aggregate_remote_operations`,
    so a run of gates sharing one root and one remote QPU costs a single EPR pair
    and a single protocol setup.

    Parameters
    ----------
    plan:
        A pre-computed aggregation plan. When omitted, one is built with the
        architecture's own port budget. A supplied plan must fit the budget the
        schedule uses -- as one built with that same budget always does --
        otherwise it asks for ports that do not exist and the call raises.
    ports_per_qpu:
        Override the comm-port budget, matching the parameter of
        :func:`quport.aggregation.aggregate_remote_operations`. Passing a large
        value measures the port-unconstrained makespan.

    Raises
    ------
    ValueError
        If ``plan`` needs more comm ports on some QPU at once than the
        schedule's budget allows: more live cat copies than it has ports, or no
        port left over for the entangler of a block rooted there.

    Returns
    -------
    EntanglementScheduleSummary
    """
    lat = _validate_schedule_inputs(arch, model)
    validate_epr_success_prob(model.epr_success_prob)

    cfg = arch.cfg
    n_qpus = cfg.n_qpus
    qindex, phys_to_qpu = _qubit_qpu_indices(mapped, arch)
    n_phys = len(mapped.qubits)

    ports = _normalized_port_budget(ports_per_qpu, arch)
    link_cap = _validated_nonnegative_int(
        getattr(cfg, "link_capacity", 1), label="link_capacity"
    )

    if plan is None:
        plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=ports)
    else:
        _require_schedule_plan_for(plan, mapped, arch, ports)

    sp = arch.qpu_shortest_paths()
    classical_eff = _effective_classical_rtt(cfg, lat)

    blocks = plan.blocks
    runtime = [_BlockRuntime() for _ in blocks]
    # Blocks established and not yet released, by root. A gate a block serves
    # runs on the cat copy's timeline, not the root's, so a barrier over the
    # root has to reach the copy through these.
    open_blocks: dict[int, set[int]] = {}
    starts: dict[int, list[int]] = {}
    members: dict[int, list[int]] = {}
    ends: dict[int, list[int]] = {}
    for ordinal, block in enumerate(blocks):
        starts.setdefault(block.start_index, []).append(ordinal)
        ends.setdefault(block.end_index, []).append(ordinal)
        for gate_index in block.gate_indices:
            members.setdefault(gate_index, []).append(ordinal)

    qubit_ready = [0.0] * n_phys
    classical_ready: dict[Any, float] = {}
    # A pool never serves more than two acquisitions per block: the host takes
    # one port, the source uses one per trip, and each link one per distribution.
    # A teleport makes two trips. An untouched server is always the
    # earliest free, so servers beyond that many are never reached. Capping
    # there keeps a huge budget, the documented way to remove a constraint,
    # from allocating one slot per server, and changes no result.
    pool_cap = 2 * len(blocks)
    port_pools = [_ResourcePool(min(ports[qpu], pool_cap)) for qpu in range(n_qpus)]
    link_pools: dict[QpuEdge, _ResourcePool] = {}
    link_busy: dict[QpuEdge, float] = {}
    port_intervals: list[list[tuple[float, float]]] = [[] for _ in range(n_qpus)]
    qpu_work: list[list[float]] = [[] for _ in range(n_qpus)]
    unschedulable = 0
    remote_gates = 0

    def link_pool(edge: QpuEdge) -> _ResourcePool:
        pool = link_pools.get(edge)
        if pool is None:
            pool = _ResourcePool(min(link_cap, pool_cap))
            link_pools[edge] = pool
        return pool

    def free_port(
        qpu: int, start: float, finish: float, *, available_at: float
    ) -> None:
        # An empty interval leaves the port free at its previous time, even
        # when this zero-width reservation needed to wait for a late gate.
        port_pools[qpu].release(finish if finish > start else available_at)
        port_intervals[qpu].append((start, finish))

    def reserve_links(
        edges: tuple[QpuEdge, ...], earliest: float, duration: float
    ) -> float:
        """Occupy one channel per edge for ``duration``.

        Returns the actual start, which can be later than ``earliest`` when
        a link along the path is saturated.
        """
        held: list[tuple[QpuEdge, _ResourcePool, float]] = []
        start = earliest
        for edge in edges:
            pool = link_pool(edge)
            available = pool.acquire()
            start = max(start, available)
            held.append((edge, pool, available))
        finish = start + duration
        for edge, pool, available in held:
            pool.release(finish if duration else available)
            link_busy[edge] = link_busy.get(edge, 0.0) + duration
        return start

    def establish(ordinal: int) -> None:
        block = blocks[ordinal]
        state = runtime[ordinal]
        source = block.root_qpu
        host = block.remote_qpu
        hops = sp.dist[source][host]

        if (
            hops >= UNREACHABLE_DISTANCE
            or link_cap == 0
            or not port_pools[host].available()
            or not port_pools[source].available()
        ):
            state.feasible = False
            state.ready = qubit_ready[block.root_phys]
            open_blocks.setdefault(block.root_phys, set()).add(ordinal)
            # The gates this block would have served are counted, and charged
            # the penalty, where they are reached: once per gate, as for a gate
            # the aggregator could not serve at all, so an operation gathered by
            # several blocks -- a wide gate needing one teleport per foreign
            # operand -- counts once, not once per block.
            return

        state.hops = hops
        state.edges = tuple(path_edges(sp, source, host))

        host_port = port_pools[host].acquire()
        source_port = port_pools[source].acquire()
        earliest = max(qubit_ready[block.root_phys], host_port, source_port)

        # Distribute the pair, then run the entangler (a local CX, a Z-basis
        # measurement, and one classical message) plus the protocol overhead.
        distribute = model.expected_epr_time(hops)
        start = reserve_links(state.edges, earliest, distribute)
        ready = _sum_latency_terms(
            start,
            distribute,
            classical_eff,
            lat.remote_gate_overhead,
            label="schedule makespan",
        )

        state.ready = ready
        state.port_start = start
        state.host_available_at = host_port
        state.holds_port = True
        open_blocks.setdefault(block.root_phys, set()).add(ordinal)
        free_port(source, start, ready, available_at=source_port)
        qubit_ready[block.root_phys] = ready

    def release(ordinal: int) -> None:
        block = blocks[ordinal]
        state = runtime[ordinal]
        host = block.remote_qpu
        open_blocks.get(block.root_phys, set()).discard(ordinal)

        if not state.feasible:
            qubit_ready[block.root_phys] = max(
                qubit_ready[block.root_phys], state.ready
            )
            return

        if block.protocol == "teleport":
            # Keep the host port and take a receiver port on the root QPU for
            # the second distribution, just as the outward trip needs both.
            source = block.root_qpu
            source_ready = port_pools[source].acquire()
            distribute = model.expected_epr_time(state.hops)
            start = reserve_links(
                state.edges, max(state.ready, source_ready), distribute
            )
            finish = _sum_latency_terms(
                start, distribute, classical_eff, label="schedule makespan"
            )
            free_port(source, start, finish, available_at=source_ready)
        else:
            # Cat-disentangler: an X-basis measurement plus one classical message.
            finish = state.ready + classical_eff

        qubit_ready[block.root_phys] = max(qubit_ready[block.root_phys], finish)
        if state.holds_port:
            free_port(
                host, state.port_start, finish, available_at=state.host_available_at
            )
            state.holds_port = False

    for index, instruction in enumerate(mapped.data):
        operation = instruction.operation
        qubits = [qindex[qubit] for qubit in instruction.qubits]
        wires = _classical_wires(instruction)
        after = max((classical_ready.get(wire, 0.0) for wire in wires), default=0.0)

        if not qubits and not isinstance(operation, Barrier):
            # A classical store, or a block acting on classical data only,
            # takes no time on any qubit but carries data: whatever reads what
            # it writes waits for what it read.
            for wire in wires:
                classical_ready[wire] = after
            continue

        if is_directive(operation):
            # A barrier with no qubits spans them all.
            targets = qubits if qubits else list(range(n_phys))
            copies = [
                ordinal for qubit in targets for ordinal in open_blocks.get(qubit, ())
            ]
            if targets:
                sync = max(
                    [qubit_ready[qubit] for qubit in targets]
                    + [runtime[ordinal].ready for ordinal in copies]
                )
                for qubit in targets:
                    qubit_ready[qubit] = sync
                for ordinal in copies:
                    runtime[ordinal].ready = sync
            continue

        for ordinal in starts.get(index, ()):
            establish(ordinal)

        ordinals = members.get(index)
        if ordinals is not None:
            remote_gates += 1
            host = blocks[ordinals[0]].remote_qpu
            if any(not runtime[ordinal].feasible for ordinal in ordinals):
                # Charged like a gate no block serves: the penalty, on every
                # operand, once for this gate however many blocks gather it.
                unschedulable += 1
                start = max(
                    [runtime[ordinal].ready for ordinal in ordinals]
                    + [qubit_ready[qubit] for qubit in qubits]
                    + [after]
                )
                finish = start + UNSCHEDULABLE_PENALTY
                for ordinal in ordinals:
                    runtime[ordinal].ready = finish
                for qubit in qubits:
                    qubit_ready[qubit] = finish
                for wire in wires:
                    classical_ready[wire] = finish
                for ordinal in ends.get(index, ()):
                    release(ordinal)
                continue
            roots = {blocks[ordinal].root_phys for ordinal in ordinals}
            duration = lat.swap if is_standard_gate(operation, "swap") else lat.twoq
            start = max(
                [runtime[ordinal].ready for ordinal in ordinals]
                + [qubit_ready[qubit] for qubit in qubits if qubit not in roots]
                + [after]
            )
            finish = start + duration
            for ordinal in ordinals:
                runtime[ordinal].ready = finish
            for qubit in qubits:
                if qubit not in roots:
                    qubit_ready[qubit] = finish
            for wire in wires:
                classical_ready[wire] = finish
            qpu_work[host].append(duration)

            for ordinal in ends.get(index, ()):
                release(ordinal)
            continue

        qpus = {phys_to_qpu[qubit] for qubit in qubits}
        if len(qpus) > 1:
            # A cross-QPU gate the aggregator could not serve at all.
            remote_gates += 1
            unschedulable += 1
            start = max([qubit_ready[qubit] for qubit in qubits] + [after])
            finish = start + UNSCHEDULABLE_PENALTY
            for qubit in qubits:
                qubit_ready[qubit] = finish
            for wire in wires:
                classical_ready[wire] = finish
            continue

        qpu = phys_to_qpu[qubits[0]]
        if len(qubits) == 1:
            duration = lat.oneq
        elif is_standard_gate(operation, "swap"):
            duration = lat.swap
        else:
            duration = lat.twoq
        start = max([qubit_ready[qubit] for qubit in qubits] + [after])
        finish = start + duration
        for qubit in qubits:
            qubit_ready[qubit] = finish
        for wire in wires:
            classical_ready[wire] = finish
        qpu_work[qpu].append(duration)

    # Any block still holding a port ran past the end of the instruction list.
    for ordinal, state in enumerate(runtime):
        if state.holds_port:
            release(ordinal)

    makespan = max(qubit_ready, default=0.0)
    for pool in port_pools:
        makespan = max(makespan, pool.horizon())
    for pool in link_pools.values():
        makespan = max(makespan, pool.horizon())

    return EntanglementScheduleSummary(
        makespan=validate_finite_result(makespan, label="schedule makespan"),
        blocks=len(blocks),
        epr_pairs=plan.epr_pairs,
        remote_gates=remote_gates,
        unschedulable_gates=unschedulable,
        entanglement_time=_sum_latency_terms(
            *link_busy.values(), label="entanglement time"
        ),
        peak_ports_in_use=tuple(
            _peak_overlap(intervals) for intervals in port_intervals
        ),
        port_busy_time=tuple(
            _sum_latency_terms(
                *(finish - start for start, finish in intervals), label="port busy time"
            )
            for intervals in port_intervals
        ),
        qpu_busy_time=tuple(
            _sum_latency_terms(*work, label="QPU busy time") for work in qpu_work
        ),
        link_busy_time=tuple(sorted(link_busy.items())),
    )


def _local_work(
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    lat: _ValidatedLatencyValues,
    plan: AggregationPlan,
) -> tuple[list[float], list[float], list[tuple[int, list[int]]], float]:
    """The work of the gates that stay on one QPU, and the gates that do not.

    Returns per-qubit work, per-QPU work, cross-QPU ``(index, qubits)`` pairs,
    and the longest dependency chain counting only local work. Remote gates
    propagate readiness without adding time. A live cat copy has a timeline
    separate from the root from the block's opening through its release.
    """
    qindex, phys_to_qpu = _qubit_qpu_indices(mapped, arch)
    load = [0.0] * mapped.num_qubits
    work = [0.0] * arch.cfg.n_qpus
    remote: list[tuple[int, list[int]]] = []
    ready = [0.0] * mapped.num_qubits
    copy_starts: dict[int, list[tuple[int, int]]] = {}
    copy_ends: dict[int, list[tuple[int, int]]] = {}
    copy_operands: dict[int, dict[int, int]] = {}
    for block in plan.blocks:
        if block.protocol == "cat":
            root, copy = block.root_phys, len(ready)
            ready.append(0.0)
            copy_starts.setdefault(block.start_index, []).append((root, copy))
            copy_ends.setdefault(block.end_index, []).append((root, copy))
            for gate_index in block.gate_indices:
                copy_operands.setdefault(gate_index, {})[root] = copy

    classical_ready: dict[Any, float] = {}
    for index, instruction in enumerate(mapped.data):
        operation = instruction.operation
        qubits = [qindex[qubit] for qubit in instruction.qubits]
        if is_directive(operation) and (qubits or isinstance(operation, Barrier)):
            targets = qubits if qubits else range(mapped.num_qubits)
            sync = max((ready[qubit] for qubit in targets), default=0.0)
            for qubit in targets:
                ready[qubit] = sync
            continue
        qpus = {phys_to_qpu[qubit] for qubit in qubits}
        is_remote = len(qpus) > 1
        if is_remote:
            remote.append((index, qubits))
        if is_remote or not qubits:
            duration = 0.0
        elif len(qubits) == 1:
            duration = lat.oneq
        elif is_standard_gate(operation, "swap"):
            duration = lat.swap
        else:
            duration = lat.twoq

        for root, copy in copy_starts.get(index, ()):
            ready[copy] = ready[root]
        substitutions = copy_operands.get(index)
        operands = (
            [substitutions.get(qubit, qubit) for qubit in qubits]
            if substitutions is not None
            else qubits
        )
        wires = _classical_wires(instruction)
        after = max((classical_ready.get(wire, 0.0) for wire in wires), default=0.0)
        after_qubits = max((ready[qubit] for qubit in operands), default=0.0)
        finish = max(after_qubits, after) + duration
        for qubit in operands:
            ready[qubit] = finish
        for wire in wires:
            classical_ready[wire] = finish
        if not is_remote and qpus:
            for qubit in qubits:
                load[qubit] += duration
            work[qpus.pop()] += duration
        for root, copy in copy_ends.get(index, ()):
            ready[root] = max(ready[root], ready[copy])
    return load, work, remote, max(ready, default=0.0)


def _budget_over(count: int, makespan: float) -> float:
    """``count * makespan``: the busy time ``count`` channels can accrue.

    A budget beyond float range -- the documented way to lift a constraint is
    a large one -- allows unbounded busy time.
    """
    if makespan == 0.0:
        return 0.0
    try:
        return float(count) * makespan
    except OverflowError:
        return math.inf


def audit_entanglement_schedule(
    summary: EntanglementScheduleSummary,
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
    *,
    plan: AggregationPlan | None = None,
    ports_per_qpu: int | Sequence[int] | None = None,
) -> tuple[str, ...]:
    """Check an entanglement schedule against the properties it must satisfy.

    :func:`estimate_entanglement_schedule` returns aggregates and no trace, so
    unlike :func:`audit_topology_schedule_plan` there is no event log to replay.
    What can still be checked from the outside is what the aggregates must
    satisfy whatever the timing:

    - a QPU cannot hold more ports at once than its budget or accrue more than
      its peak port count times the makespan in port-busy time; a link with
      ``C`` channels cannot accrue more than ``C * makespan``;
    - ``entanglement_time`` is by definition the total link occupancy, so it
      equals the sum of ``link_busy_time``;
    - gates, barriers, and classical accesses form dependency chains whose
      local work is a lower bound on the makespan. The bound follows the
      separately tracked cat copies and treats remote gate time as zero;
    - ``remote_gates`` is the number of operations in the circuit that span more
      than one QPU, counted as :func:`quport.distributed.split_into_qpus` counts
      them, and no more gates can be unschedulable than there are remote ones;
    - every unschedulable gate is charged :data:`UNSCHEDULABLE_PENALTY`, so a
      summary with any cannot finish sooner;
    - times and counts are finite and non-negative, links are links of the
      interconnect, listed once each, and a QPU accrues port-busy time exactly
      when it holds a port at some instant;
    - the summary describes the plan: its blocks and EPR pairs, the gates it
      leaves unserved or routes through a block no link can serve, the traffic
      its blocks put on every link, the gate time on each QPU, and at least the
      port time its blocks hold -- a host's port from the entangler through
      every gate its copy serves, in turn, to the disentangler -- which no
      makespan can be shorter than either, nor than the gates and penalties
      the plan serialises on any one qubit. These floors allow for what the
      estimator's absolute times lose to rounding far out on a timeline.

    ``plan`` and ``ports_per_qpu`` must be whatever the schedule was produced
    with; the defaults rebuild the plan and read the architecture's own port
    budget, as the estimator does.

    A caller who wants monotonicity instead -- that widening a resource never
    lengthens a schedule -- can get it by scheduling one fixed ``plan`` twice and
    comparing, which is a property of the estimator rather than of one result.

    Returns
    -------
    tuple[str, ...]
        One description per violated property, in the order found. Empty means
        the summary is consistent and feasible.
    """
    lat = _validate_schedule_inputs(arch, model)
    # A summary rebuilt from entanglement_plan.json holds each edge as a list.
    if not _is_pair_sequence(summary.link_busy_time):
        return ("each link_busy_time entry must contain an edge and busy time",)
    links = tuple(
        (tuple(edge) if isinstance(edge, list) else edge, busy)
        for edge, busy in summary.link_busy_time
    )
    if links != tuple(summary.link_busy_time):
        summary = replace(summary, link_busy_time=links)
    n_qpus = arch.cfg.n_qpus
    ports = _normalized_port_budget(ports_per_qpu, arch)
    link_cap = _validated_nonnegative_int(
        getattr(arch.cfg, "link_capacity", 1), label="link_capacity"
    )
    makespan = summary.makespan
    problems = _entanglement_scalar_problems(summary)
    if problems:
        return tuple(problems)

    for label, values in (
        ("peak_ports_in_use", summary.peak_ports_in_use),
        ("port_busy_time", summary.port_busy_time),
        ("qpu_busy_time", summary.qpu_busy_time),
    ):
        if len(values) != n_qpus:
            problems.append(f"{label} has {len(values)} entries for {n_qpus} QPUs")

    for qpu, peak in enumerate(summary.peak_ports_in_use[:n_qpus]):
        if peak > ports[qpu]:
            problems.append(
                f"QPU {qpu} holds {peak} cat copies at once, budget is {ports[qpu]}"
            )
    # Busy times are sums of intervals between absolute times, each addition
    # rounding at the makespan's magnitude.
    steps = 4 * len(mapped.data)
    for qpu, busy in enumerate(summary.port_busy_time[:n_qpus]):
        simultaneous = ports[qpu]
        if qpu < len(summary.peak_ports_in_use):
            simultaneous = min(simultaneous, summary.peak_ports_in_use[qpu])
        allowed = _budget_over(simultaneous, makespan)
        if busy > allowed + _rounding_slack(max(allowed, busy), steps):
            problems.append(
                f"QPU {qpu} accrues {busy} port-busy time, but {simultaneous} "
                f"simultaneously occupied ports over a {makespan} makespan "
                f"allow at most {allowed}"
            )
    for edge, busy in summary.link_busy_time:
        allowed = _budget_over(link_cap, makespan)
        if busy > allowed + _rounding_slack(max(allowed, busy), steps):
            problems.append(
                f"link {edge} accrues {busy} busy time, but {link_cap} channels "
                f"over a {makespan} makespan allow at most {allowed}"
            )

    try:
        total_link = math.fsum(busy for _edge, busy in summary.link_busy_time)
    except OverflowError:
        total_link = math.inf
    if not math.isclose(summary.entanglement_time, total_link, rel_tol=1e-9):
        problems.append(
            f"entanglement_time is {summary.entanglement_time}, but the per-link "
            f"busy times sum to {total_link}"
        )

    if plan is None:
        plan = aggregate_remote_operations(mapped, arch, ports_per_qpu=ports)
    else:
        try:
            _require_schedule_plan_for(plan, mapped, arch, ports)
        except ValueError as error:
            problems.append(str(error))
            return tuple(problems)

    load, local_work, remote, dependency_floor = _local_work(mapped, arch, lat, plan)
    floor = max(load, default=0.0)
    if makespan < floor - _rounding_slack(max(makespan, floor), len(mapped.data)):
        problems.append(
            f"makespan is {makespan}, below the {floor} of work serialised on the "
            f"busiest single qubit"
        )
    if not math.isfinite(dependency_floor):
        problems.append(
            "work along a local dependency chain exceeds finite makespan range"
        )
    elif dependency_floor > floor and makespan < dependency_floor - _rounding_slack(
        max(makespan, dependency_floor), len(mapped.data)
    ):
        problems.append(
            f"makespan is {makespan}, below the {dependency_floor} of work "
            "along a local dependency chain"
        )

    if summary.unschedulable_gates > summary.remote_gates:
        problems.append(
            f"{summary.unschedulable_gates} gates unschedulable, but only "
            f"{summary.remote_gates} are remote"
        )
    if summary.unschedulable_gates > 0 and makespan < UNSCHEDULABLE_PENALTY:
        problems.append(
            f"{summary.unschedulable_gates} gates unschedulable, each charged "
            f"{UNSCHEDULABLE_PENALTY}, but the makespan is {makespan}"
        )

    actual = len(remote)
    if summary.remote_gates != actual:
        problems.append(
            f"accounts for {summary.remote_gates} remote gates, the circuit has "
            f"{actual} operations spanning more than one QPU"
        )

    problems.extend(_entanglement_field_problems(summary, arch))

    if summary.blocks != len(plan.blocks):
        problems.append(
            f"reports {summary.blocks} blocks, the plan has {len(plan.blocks)}"
        )
    if summary.epr_pairs != plan.epr_pairs:
        problems.append(
            f"reports {summary.epr_pairs} EPR pairs, the plan spends "
            f"{plan.epr_pairs}"
        )
    problems.extend(
        _plan_derived_problems(
            summary,
            mapped,
            arch,
            model,
            lat,
            plan,
            link_cap,
            (load, local_work, remote),
        )
    )

    return tuple(problems)


def _entanglement_scalar_problems(summary: EntanglementScheduleSummary) -> list[str]:
    """Check the numeric types and ranges before using them in calculations."""
    problems: list[str] = []
    counts = [
        ("blocks", summary.blocks),
        ("epr_pairs", summary.epr_pairs),
        ("remote_gates", summary.remote_gates),
        ("unschedulable_gates", summary.unschedulable_gates),
    ]
    counts.extend(
        (f"peak_ports_in_use[{index}]", peak)
        for index, peak in enumerate(summary.peak_ports_in_use)
    )
    durations = [
        ("makespan", summary.makespan),
        ("entanglement_time", summary.entanglement_time),
    ]
    for label, values in (
        ("port_busy_time", summary.port_busy_time),
        ("qpu_busy_time", summary.qpu_busy_time),
    ):
        durations.extend(
            (f"{label}[{index}]", value) for index, value in enumerate(values)
        )
    for edge, busy in summary.link_busy_time:
        if (
            not isinstance(edge, tuple)
            or len(edge) != 2
            or any(type(qpu) is not int for qpu in edge)
        ):
            problems.append(f"link {edge!r} must contain two integer QPU indices")
        durations.append((f"link {edge}", busy))
    problems.extend(_audit_numeric_problems(counts, durations))
    return problems


def _entanglement_field_problems(
    summary: EntanglementScheduleSummary, arch: MultiQPUArchitecture
) -> list[str]:
    """Check that links and port holds describe the known architecture."""
    problems: list[str] = []
    graph = arch.qpu_graph()
    links = {(u, v) for u, neighbours in enumerate(graph) for v in neighbours if u < v}
    seen: set[QpuEdge] = set()
    for edge, _busy in summary.link_busy_time:
        if edge in seen:
            problems.append(f"link {edge} is listed more than once")
        elif edge not in links:
            problems.append(f"link {edge} is not a link of the interconnect")
        seen.add(edge)

    for qpu, (peak, busy) in enumerate(
        zip(summary.peak_ports_in_use, summary.port_busy_time)
    ):
        # A port held for any time is in use at some instant, and one in use at
        # some instant is held for a positive time.
        if (busy > 0) != (peak > 0):
            problems.append(
                f"QPU {qpu} accrues {busy} port-busy time but holds at most "
                f"{peak} ports at once"
            )
    return problems


def _rounding_slack(scale: float, steps: int) -> float:
    """How far below an exact sum of durations an honest figure can fall.

    The estimator works in absolute times, so each of the ``steps`` additions
    and subtractions behind a figure can lose half an ulp of a time no larger
    than ``scale``: a latency far below the makespan can vanish altogether
    once penalties have pushed a timeline far out. A small relative margin
    covers the rest and scales down with the measured times.
    """
    spacing = math.ulp(scale)
    if spacing == math.ulp(0.0):
        # These sums and differences are exact while the spacing between
        # floats is the least positive float.
        return 0.0
    return 1e-9 * scale + steps * spacing


def _plan_derived_problems(
    summary: EntanglementScheduleSummary,
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    model: LatencyModel,
    lat: _ValidatedLatencyValues,
    plan: AggregationPlan,
    link_cap: int,
    serialised: tuple[list[float], list[float], list[tuple[int, list[int]]]],
) -> list[str]:
    """Check what the plan fixes whatever the timing: traffic, gate time, holds.

    A block runs when its two QPUs are connected and links have channels; it
    then puts one distribution on every link of its path (two for a teleport,
    whose return trip is a second pair). Its root's QPU holds a port for the
    entangler and any teleport return. Its host holds one from the entangler
    through every gate the copy serves, one after another, to the disentangler,
    so no schedule ends before that hold does. A gate is unschedulable if no
    block serves it or a block it needs cannot run, and is then charged the
    penalty on every operand. Otherwise it runs on its first block's host,
    where it occupies every operand but the roots whose cat copies stand in
    for them. A root waits for each of its blocks' entanglers and the complete
    round trip when its state is physically absent during a teleport.
    """
    load, local_work, remote = serialised
    n_qpus = arch.cfg.n_qpus
    sp = arch.qpu_shortest_paths()
    classical = _effective_classical_rtt(arch.cfg, lat)
    failed: set[int] = set()
    host_of: dict[int, int] = {}
    for block in plan.blocks:
        for gate_index in block.gate_indices:
            host_of.setdefault(gate_index, block.remote_qpu)
        hops = sp.dist[block.root_qpu][block.remote_qpu]
        if hops >= UNREACHABLE_DISTANCE or link_cap == 0:
            failed.update(block.gate_indices)

    def gate_duration(gate_index: int) -> float:
        operation = mapped.data[gate_index].operation
        return lat.swap if is_standard_gate(operation, "swap") else lat.twoq

    links: dict[QpuEdge, float] = {}
    port_floor = [0.0] * n_qpus
    port_steps = [0] * n_qpus
    port_acquisitions = [0] * n_qpus
    root_work = [0.0] * len(load)
    longest_hold = (0.0, 0)
    for block in plan.blocks:
        hops = sp.dist[block.root_qpu][block.remote_qpu]
        if hops >= UNREACHABLE_DISTANCE or link_cap == 0:
            continue
        distribute = model.expected_epr_time(hops)
        teleport = block.protocol == "teleport"
        for edge in path_edges(sp, block.root_qpu, block.remote_qpu):
            links[edge] = links.get(edge, 0.0) + distribute * (2 if teleport else 1)
        entangler = distribute + classical + lat.remote_gate_overhead
        served = sum(
            UNSCHEDULABLE_PENALTY if gate in failed else gate_duration(gate)
            for gate in block.gate_indices
        )
        return_time = classical + (distribute if teleport else 0.0)
        hold = entangler + served + return_time
        steps = len(block.gate_indices) + 6
        source_hold = entangler + (return_time if teleport else 0.0)
        port_acquisitions[block.root_qpu] += 2 if teleport else 1
        port_acquisitions[block.remote_qpu] += 1
        port_floor[block.root_qpu] += source_hold
        root_work[block.root_phys] += source_hold
        port_steps[block.root_qpu] += 8 if teleport else 4
        port_floor[block.remote_qpu] += hold
        port_steps[block.remote_qpu] += steps
        longest_hold = max(longest_hold, (hold, steps))

    problems: list[str] = []
    expected = len(remote) - len(host_of) + len(failed)
    if summary.unschedulable_gates != expected:
        problems.append(
            f"reports {summary.unschedulable_gates} unschedulable gates, the plan "
            f"leaves {expected} unserved"
        )

    def close(left: float, right: float) -> bool:
        return math.isclose(left, right, rel_tol=1e-9)

    reported = dict(summary.link_busy_time)
    for edge in sorted(links.keys() | reported.keys()):
        if (
            edge not in links
            or edge not in reported
            or not close(reported[edge], links[edge])
        ):
            problems.append(
                f"link {edge} accrues {reported.get(edge, 0.0)} busy time, the "
                f"plan's blocks put {links.get(edge, 0.0)} on it"
            )

    gate_time = list(local_work)
    for gate_index, host in host_of.items():
        if gate_index not in failed:
            gate_time[host] += gate_duration(gate_index)
    for qpu, (busy, work) in enumerate(zip(summary.qpu_busy_time, gate_time)):
        if not close(busy, work):
            problems.append(
                f"QPU {qpu} accrues {busy} gate time, its gates take {work}"
            )

    makespan = summary.makespan
    for qpu, (peak, acquisitions) in enumerate(
        zip(summary.peak_ports_in_use, port_acquisitions)
    ):
        if peak > acquisitions:
            problems.append(
                f"QPU {qpu} reports a peak of {peak} ports, but its plan has "
                f"only {acquisitions} port acquisitions"
            )
    for qpu, (busy, held) in enumerate(zip(summary.port_busy_time, port_floor)):
        scale = max(makespan, busy, held)
        if busy < held - _rounding_slack(scale, port_steps[qpu]):
            problems.append(
                f"QPU {qpu} accrues {busy} port-busy time, its blocks hold ports "
                f"for at least {held}"
            )
    hold, steps = longest_hold
    if makespan < hold - _rounding_slack(max(makespan, hold), steps):
        problems.append(
            f"makespan is {makespan}, shorter than the {hold} one block holds its "
            "host's port for"
        )

    cat_roots_of: dict[int, set[int]] = {}
    for block in plan.blocks:
        if block.protocol == "cat":
            for gate_index in block.gate_indices:
                cat_roots_of.setdefault(gate_index, set()).add(block.root_phys)
    chain = [work + held for work, held in zip(load, root_work)]
    for gate_index, qubits in remote:
        if gate_index not in host_of or gate_index in failed:
            for qubit in qubits:
                chain[qubit] += UNSCHEDULABLE_PENALTY
            continue
        duration = gate_duration(gate_index)
        cat_roots = cat_roots_of.get(gate_index, ())
        for qubit in qubits:
            if qubit not in cat_roots:
                chain[qubit] += duration
    busiest = max(chain, default=0.0)
    steps = len(mapped.data) + 8 * len(plan.blocks)
    if makespan < busiest - _rounding_slack(max(makespan, busiest), steps):
        problems.append(
            f"makespan is {makespan}, below the {busiest} of gates, entanglers, "
            "teleport returns and penalties the plan serialises on one qubit"
        )
    return problems


def _normalized_port_budget(
    ports_per_qpu: int | Sequence[int] | None, arch: MultiQPUArchitecture
) -> list[int]:
    """Resolve the comm-port budget to one non-negative integer per QPU."""
    n_qpus = arch.cfg.n_qpus
    if ports_per_qpu is None:
        return [
            _validated_nonnegative_int(
                arch.cfg.comm_qubits_per_qpu, label="comm_qubits_per_qpu"
            )
        ] * n_qpus
    if not isinstance(ports_per_qpu, bool) and isinstance(ports_per_qpu, Integral):
        return [
            _validated_nonnegative_int(ports_per_qpu, label="ports_per_qpu")
        ] * n_qpus
    if isinstance(ports_per_qpu, str | bytes | bytearray) or not isinstance(
        ports_per_qpu, Sequence
    ):
        raise ValueError("ports_per_qpu must be an integer or a sequence of integers")
    if len(ports_per_qpu) != n_qpus:
        raise ValueError("ports_per_qpu length must match n_qpus")
    return [
        _validated_nonnegative_int(value, label=f"ports_per_qpu[{index}]")
        for index, value in enumerate(ports_per_qpu)
    ]


def _require_schedule_plan_for(
    plan: AggregationPlan,
    mapped: QuantumCircuit,
    arch: MultiQPUArchitecture,
    ports: Sequence[int],
) -> None:
    """Validate a supplied plan before scheduling or auditing its blocks."""
    if not isinstance(plan, AggregationPlan):
        raise ValueError("plan must be an AggregationPlan")
    _require_plan_for(plan, mapped, arch)
    _require_cat_copy_semantics(plan, mapped)
    if not isinstance(plan.peak_cat_copies, Sequence) or len(
        plan.peak_cat_copies
    ) != len(ports):
        raise ValueError("plan.peak_cat_copies must contain one count per QPU")
    for qpu, peak in enumerate(plan.peak_cat_copies):
        peak = _validated_nonnegative_int(peak, label=f"plan.peak_cat_copies[{qpu}]")
        if peak > ports[qpu]:
            raise ValueError(
                "aggregation plan exceeds the schedule's comm-port budget "
                f"(QPU {qpu} holds {peak} cat copies, budget is {ports[qpu]}); "
                "build the plan with the same ports_per_qpu"
            )
    shortfall = _plan_port_shortfall(plan, ports)
    if shortfall is not None:
        raise ValueError(
            "aggregation plan exceeds the schedule's comm-port budget "
            f"({shortfall}); build the plan with the same ports_per_qpu"
        )


def _plan_port_shortfall(plan: AggregationPlan, ports: Sequence[int]) -> str | None:
    """Replay a plan's port holds in the order the scheduler takes them.

    :func:`estimate_entanglement_schedule` establishes every block starting at
    an instruction before running it, and releases the blocks ending there
    after. Establishing needs a free port on both ends: the host keeps its port
    until the block is released. A one-gate teleport also takes a port back on
    its root QPU before releasing the host; the source can use the same port
    it used for the outward trip.
    A plan that ever asks for a port when none is free would drain a pool and be
    reported as unschedulable gates, so it is described here instead.

    A port is counted for every block, including ones the scheduler later finds
    unreachable and never actually acquires for. That never rejects a plan built
    with the same budget: :func:`quport.aggregation.aggregate_remote_operations`
    reserves those ports the same way, without knowing about reachability, and
    keeps a copy live at least until its last gate, which is when the scheduler
    releases it.

    Returns ``None`` when the plan fits, otherwise a description of the first
    shortfall.
    """
    starts: dict[int, list[RemoteBlock]] = {}
    ends: dict[int, list[RemoteBlock]] = {}
    for block in plan.blocks:
        starts.setdefault(block.start_index, []).append(block)
        ends.setdefault(block.end_index, []).append(block)

    held = [0] * len(ports)
    for index in sorted(starts.keys() | ends.keys()):
        for block in starts.get(index, ()):
            for qpu, role in ((block.remote_qpu, "host"), (block.root_qpu, "root")):
                if held[qpu] >= ports[qpu]:
                    return (
                        f"instruction {index} needs a {role} port on QPU {qpu}, "
                        f"which has all {ports[qpu]} in use"
                    )
            held[block.remote_qpu] += 1
        for block in ends.get(index, ()):
            held[block.remote_qpu] -= 1
    return None


def _peak_overlap(intervals: Sequence[tuple[float, float]]) -> int:
    """Return the largest number of intervals that overlap at one instant.

    A half-open convention is used: an interval that ends exactly when another
    begins does not count as concurrent, which matches a port being handed
    straight from one block to the next.
    """
    if not intervals:
        return 0
    events: list[tuple[float, int]] = []
    for start, end in intervals:
        if end <= start:
            continue
        events.append((start, 1))
        events.append((end, -1))
    if not events:
        return 0
    # Releases at a shared timestamp are applied before acquisitions.
    events.sort(key=lambda event: (event[0], event[1]))
    live = 0
    peak = 0
    for _time, delta in events:
        live += delta
        if live > peak:
            peak = live
    return peak
