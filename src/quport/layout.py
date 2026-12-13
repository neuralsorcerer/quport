# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain

from qiskit import QuantumCircuit

from quport._validation import _is_integral_index
from quport.architecture import MultiQPUArchitecture
from quport.interaction import _iter_validated_weights, extract_twoq_weights
from quport.partition import _validate_nonnegative_coefficient

_DEFAULT_DIVERSITY_PENALTY = 0.6


def _validate_nonnegative_int(value: object, *, label: str) -> int:
    """Return a non-negative integer, rejecting booleans and non-integral values."""
    if not _is_integral_index(value):
        raise ValueError(f"{label} must be an integer")
    out = int(value)
    if out < 0:
        raise ValueError(f"{label} must be non-negative")
    return out


def _validate_positive_int(value: object, *, label: str) -> int:
    """Return a positive integer, rejecting booleans and non-integral values."""
    out = _validate_nonnegative_int(value, label=label)
    if out <= 0:
        raise ValueError(f"{label} must be positive")
    return out


def _validate_layout_inputs(
    n_logical: int,
    qpu_of_logical: list[int],
    n_qpus: int,
    comm_logicals: set[int] | None = None,
) -> list[int]:
    """Validate and normalize logical-to-QPU assignments for layout construction."""
    n_logical_value = _validate_nonnegative_int(n_logical, label="n_logical")
    n_qpus_value = _validate_positive_int(n_qpus, label="n_qpus")
    if not isinstance(qpu_of_logical, list):
        raise ValueError("qpu_of_logical must be a list of integer QPU indices")
    if len(qpu_of_logical) != n_logical_value:
        raise ValueError("qpu_of_logical length must match n_logical")

    assignments = []
    for logical_index, raw_qpu in enumerate(qpu_of_logical):
        if not _is_integral_index(raw_qpu):
            raise ValueError(
                f"qpu_of_logical[{logical_index}] must be an integer QPU index"
            )
        qpu = int(raw_qpu)
        if qpu < 0 or qpu >= n_qpus_value:
            raise ValueError(
                f"qpu_of_logical[{logical_index}] is outside the valid QPU range"
            )
        assignments.append(qpu)

    if comm_logicals is not None:
        if not isinstance(comm_logicals, set):
            raise ValueError("comm_logicals must be a set of logical indices")
        for raw_logical in comm_logicals:
            if not _is_integral_index(raw_logical):
                raise ValueError("comm_logicals must contain integer logical indices")
            logical_index = int(raw_logical)
            if logical_index < 0 or logical_index >= n_logical_value:
                raise ValueError("comm_logicals contains an out-of-range logical index")

    return assignments


def _require_finite_external_weight(total: Fraction) -> None:
    """Keep the finite traffic range of the layout APIs."""
    try:
        float(total)
    except OverflowError:
        raise ValueError("external traffic weight must be finite") from None


@dataclass(frozen=True)
class LayoutHints:
    qpu_of_logical: list[int]
    comm_logicals: set[int]
    initial_layout: list[int]


def choose_comm_logicals(
    n_logical: int,
    qpu_of_logical: list[int],
    weights: Mapping[tuple[int, int], float],
    n_qpus: int,
    comm_slots_per_qpu: int,
) -> set[int]:
    """Choose logical qubits to place on communication qubits (ports).

    Heuristic: for each logical qubit, compute the total interaction weight to qubits
    assigned to *other* QPUs ("external score"). In each QPU, select top-K logicals.
    """
    assignments = _validate_layout_inputs(n_logical, qpu_of_logical, n_qpus)
    slots = _validate_nonnegative_int(comm_slots_per_qpu, label="comm_slots_per_qpu")
    return _select_comm_logicals(
        assignments, weights, dict.fromkeys(assignments, slots)
    )


def choose_comm_logicals_diverse(
    n_logical: int,
    qpu_of_logical: list[int],
    weights: Mapping[tuple[int, int], float],
    n_qpus: int,
    comm_slots_per_qpu: int,
    diversity_penalty: float = _DEFAULT_DIVERSITY_PENALTY,
) -> set[int]:
    """Choose comm/port logicals with *neighbor diversity*.

    Baseline :func:`choose_comm_logicals` picks the top-K boundary qubits by total
    external traffic. That can create a pathological situation where all selected
    comm logicals primarily talk to the *same* remote QPU, causing port contention.

    This diverse variant greedily selects comm logicals while encouraging coverage
    across *different* remote QPUs.

    Implementation
    --------------
    For each logical qubit i, compute external weights to each remote QPU:
        ext[i][q] = sum_w over edges (i,j) where qpu(j)==q and q!=qpu(i).

    Then for each local QPU, select comm_slots_per_qpu logical qubits by maximizing:
        score(i) = total_external(i) - diversity_penalty * overlap(i)

    where overlap(i) is the maximum ext[i][q] over remote QPUs already covered by
    previously selected comm logicals in the same QPU. Integer penalties retain
    their exact value when comparing candidates.

    This is a heuristic, and not a measured improvement: on random circuits
    mapped globally with two or three ports per QPU it does not consistently
    beat :func:`choose_comm_logicals`.
    """
    assignments = _validate_layout_inputs(n_logical, qpu_of_logical, n_qpus)
    slots = _validate_nonnegative_int(comm_slots_per_qpu, label="comm_slots_per_qpu")
    penalty = Fraction(
        _validate_nonnegative_coefficient(diversity_penalty, label="diversity_penalty")
    )
    return _select_comm_logicals(
        assignments, weights, dict.fromkeys(assignments, slots), penalty
    )


def _select_comm_logicals(
    qpu_of_logical: list[int],
    weights: Mapping[tuple[int, int], float],
    slots_by_qpu: Mapping[int, int],
    penalty: Fraction | None = None,
) -> set[int]:
    n_logical = len(qpu_of_logical)
    if not any(slots_by_qpu.values()):
        # Still validate weights so invalid public inputs are rejected consistently.
        list(_iter_validated_weights(weights, n_logical))
        return set()

    total_ext = [Fraction()] * n_logical
    ext_by_qpu: list[dict[int, Fraction]] = []
    if penalty is not None:
        ext_by_qpu = [defaultdict(Fraction) for _ in qpu_of_logical]
    for i, j, weight in _iter_validated_weights(weights, n_logical):
        qi, qj = qpu_of_logical[i], qpu_of_logical[j]
        if qi != qj:
            exact = Fraction(weight)
            total_ext[i] += exact
            total_ext[j] += exact
            if penalty is not None:
                ext_by_qpu[i][qj] += exact
                ext_by_qpu[j][qi] += exact

    for total in total_ext:
        _require_finite_external_weight(total)

    per_qpu: dict[int, list[int]] = defaultdict(list)
    for i, q in enumerate(qpu_of_logical):
        per_qpu[q].append(i)

    comm: set[int] = set()
    for qpu, nodes in per_qpu.items():
        slots = slots_by_qpu[qpu]
        if not slots:
            continue
        if penalty is None:
            nodes.sort(key=lambda i: (total_ext[i], -i), reverse=True)
            comm.update(nodes[:slots])
            continue
        selected: list[int] = []
        covered_remote: set[int] = set()

        for _ in range(slots):
            best = None
            best_score = None
            for i in nodes:
                if i in selected:
                    continue
                if total_ext[i] <= 0.0:
                    continue

                overlap = max(
                    (
                        value
                        for remote, value in ext_by_qpu[i].items()
                        if remote in covered_remote
                    ),
                    default=0,
                )
                # Cancel the overlapping traffic exactly. An ordinary float
                # subtraction can erase small traffic to an uncovered QPU.
                score = total_ext[i] - penalty * overlap
                # `nodes` is built in ascending logical order, so a tie is always
                # reached with i > best. Requiring a strict improvement therefore
                # already resolves ties toward the lowest logical index.
                if best_score is None or score > best_score:
                    best_score = score
                    best = i

            if best is None:
                break
            selected.append(best)
            # mark the strongest remote neighbor as covered, with deterministic ties
            best_logical = best
            if ext_by_qpu[best_logical]:
                remote_best = max(
                    ext_by_qpu[best_logical],
                    key=lambda r: (ext_by_qpu[best_logical][r], -r),
                )
                covered_remote.add(remote_best)

        if len(selected) < slots:
            # Communication ports are part of the physical capacity advertised by
            # MultiQPUConfig.capacity_per_qpu().  Even when there is no external
            # traffic (or all candidates have zero external score), fill the
            # remaining port slots deterministically so dense local partitions do
            # not overflow the compute-only region during initial-layout creation.
            remaining = [i for i in nodes if i not in selected]
            remaining.sort(key=lambda i: (total_ext[i], -i), reverse=True)
            selected.extend(remaining[: slots - len(selected)])

        for i in selected:
            comm.add(i)

    return comm


def _uses_standard_blocks(arch: MultiQPUArchitecture) -> bool:
    return (
        getattr(arch.block_of_qpu, "__func__", None)
        is MultiQPUArchitecture.block_of_qpu
    )


def build_initial_layout(
    arch: MultiQPUArchitecture,
    n_logical: int,
    qpu_of_logical: list[int],
    comm_logicals: set[int],
) -> list[int]:
    """Map logical qubits to physical qubits given partition + comm selections."""
    # The shared validator reads ``None`` as "no comm selection"; here one is
    # required.
    if not isinstance(comm_logicals, set):
        raise ValueError("comm_logicals must be a set of logical indices")
    assignments = _validate_layout_inputs(
        n_logical, qpu_of_logical, arch.cfg.n_qpus, comm_logicals=comm_logicals
    )
    layout = [-1] * len(assignments)
    per_qpu: dict[int, list[int]] = defaultdict(list)
    for logical_index, qpu in enumerate(assignments):
        per_qpu[qpu].append(logical_index)

    # Use the lazy ranges only for the standard block implementation. A custom
    # block can choose different wire numbers or port positions.
    standard_blocks = _uses_standard_blocks(arch)

    for qpu_id, logicals in per_qpu.items():
        comp_phys: Sequence[int]
        comm_phys: Sequence[int]
        if standard_blocks:
            comp_phys, comm_phys = arch._block_ranges(qpu_id)
            capacity = arch.block
            comm_slots = arch.cfg.comm_qubits_per_qpu
        else:
            block = arch.block_of_qpu(qpu_id)
            comp_phys, comm_phys = block.compute, block.comm
            comm_slots = len(comm_phys)
            capacity = len(comp_phys) + comm_slots

        if len(logicals) > capacity:
            raise RuntimeError(
                f"QPU {qpu_id} overflow: {len(logicals)} logicals > "
                f"{capacity} qubits"
            )

        # truncate if needed
        comm_l = [logical for logical in logicals if logical in comm_logicals][
            :comm_slots
        ]
        # ensure the rest are compute logicals
        used_comm = set(comm_l)
        comp_l = [logical for logical in logicals if logical not in used_comm]

        # Communication ports count toward MultiQPUConfig.capacity_per_qpu(), so a
        # port left over by the comm selection is still a valid home for a compute
        # logical.  Spilling into those ports keeps this function total for every
        # partition the partitioners can produce: without it, a caller supplying
        # fewer comm logicals than there are ports would see a feasible QPU
        # rejected while its ports sat empty.
        spare_comm_phys = comm_phys[len(comm_l) :]
        available_phys = chain(comp_phys, spare_comm_phys)

        for logical, physical in zip(comm_l, comm_phys, strict=False):
            layout[logical] = physical
        for logical, physical in zip(comp_l, available_phys, strict=False):
            layout[logical] = physical

    if any(x < 0 for x in layout):
        raise RuntimeError("Initial layout incomplete")

    return layout


def naive_layout(n_logical: int) -> list[int]:
    """Trivial initial layout: logical i -> physical i."""
    return list(range(n_logical))


def compute_layout_hints(
    qc: QuantumCircuit,
    arch: MultiQPUArchitecture,
    qpu_of_logical: list[int],
    comm_mode: str = "topk",
    *,
    block_operands: bool = False,
) -> LayoutHints:
    """Compute partition-aware layout hints.

    The returned hints keep their own copy of the QPU assignments. Each QPU's
    actual number of communication positions determines how many it selects.

    Parameters
    ----------
    comm_mode:
        - "topk": pick comm logicals by total external traffic (baseline)
        - "diverse": diversity-aware comm selection to reduce port contention
    block_operands:
        Include the operand links used to gather whole control-flow blocks for
        distributed execution.
    """
    if not isinstance(comm_mode, str) or comm_mode not in ("topk", "diverse"):
        raise ValueError("comm_mode must be one of: topk, diverse")
    assignments = _validate_layout_inputs(
        qc.num_qubits, qpu_of_logical, arch.cfg.n_qpus
    )
    if _uses_standard_blocks(arch):
        slots = _validate_nonnegative_int(
            arch.cfg.comm_qubits_per_qpu, label="comm_slots_per_qpu"
        )
        ports = dict.fromkeys(assignments, slots)
    else:
        ports = {
            qpu: len(arch.block_of_qpu(qpu).comm) for qpu in dict.fromkeys(assignments)
        }
    penalty = Fraction(_DEFAULT_DIVERSITY_PENALTY) if comm_mode == "diverse" else None
    weights = extract_twoq_weights(qc, block_operands=block_operands)
    comm = _select_comm_logicals(assignments, weights, ports, penalty)

    init_layout = build_initial_layout(arch, qc.num_qubits, assignments, comm)
    return LayoutHints(
        qpu_of_logical=assignments,
        comm_logicals=comm,
        initial_layout=init_layout,
    )
