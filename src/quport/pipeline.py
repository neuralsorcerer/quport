# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import csv
import os
import random
import stat
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cache, partial
from math import atan2, cos, frexp, fsum, isfinite, ldexp, prod, sin, sqrt, tau, ulp
from operator import index
from pathlib import Path
from sys import float_info
from typing import Any, Literal, TypeAlias, TypeVar, cast, get_args

import qiskit
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import (
    AnnotatedOperation,
    Barrier,
    BoxOp,
    BreakLoopOp,
    ContinueLoopOp,
    ControlFlowOp,
    ControlledGate,
    ControlModifier,
    Delay,
    ForLoopOp,
    Gate,
    IfElseOp,
    Instruction,
    InverseModifier,
    Parameter,
    ParameterExpression,
    PowerModifier,
    Store,
    SwitchCaseOp,
    WhileLoopOp,
)
from qiskit.circuit.controlflow import CONTROL_FLOW_OP_NAMES
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.circuit.library import (
    CPhaseGate,
    CRXGate,
    CRYGate,
    CRZGate,
    CU1Gate,
    CU3Gate,
    CUGate,
    DiagonalGate,
    GlobalPhaseGate,
    HamiltonianGate,
    HGate,
    LinearFunction,
    MCPhaseGate,
    PauliEvolutionGate,
    PhaseGate,
    QFTGate,
    RGate,
    RXGate,
    RXXGate,
    RYGate,
    RYYGate,
    RZGate,
    RZXGate,
    RZZGate,
    SGate,
    SXdgGate,
    SXGate,
    U1Gate,
    U2Gate,
    U3Gate,
    UGate,
    UnitaryGate,
    XXMinusYYGate,
    XXPlusYYGate,
    ZGate,
)
from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
from qiskit.circuit.random import random_circuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import (
    Clifford,
    Operator,
    Pauli,
    PauliList,
    SparseObservable,
    SparsePauliOp,
)
from qiskit.synthesis import (
    LieTrotter,
    MatrixExponential,
    ProductFormula,
    QDrift,
    SuzukiTrotter,
)
from qiskit.transpiler import CouplingMap, Layout, PassManager, TranspileLayout
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import HighLevelSynthesis
from qiskit.transpiler.preset_passmanagers.plugin import list_stage_plugins

from quport._artifacts import is_windows_null, open_text_output
from quport._phase import (
    _DeferredControlledPhaseGate,
    _DeferredScalarPhaseGate,
    finite_phase_angle,
    split_numeric_phase,
)
from quport._qiskit_compat import (
    _is_inactive_control,
    _is_rust_panic,
    _legacy_mcx_synthesis,
    _may_exit_control_scope,
    _reachable_control_blocks,
    _rename_shadowing_scope_identifiers,
    _scope_until_loop_exit,
    _transpile_preserving_delay_precision,
    _transpile_preserving_unused_uint_declarations,
    _widen_control_scope_exit,
    _written_scope_vars,
)
from quport._validation import _decimal_work_context, validate_nonnegative_integral
from quport.architecture import MultiQPUArchitecture
from quport.config import InterTopology, IntraTopology, LatencyModel, MultiQPUConfig
from quport.cost import CostBreakdown, estimate_cost
from quport.distributed import (
    _TINY_ROTATION_ANGLE_LIMIT,
    _carry_unused_uint_loop_declaration,
    _fresh_register_name,
    _hold_measurement_order,
    _inline_definition,
    _is_loop_exit_tail_leaf,
    _loop_control_target,
    _packed_operand_view,
    _qasm3_padding_offsets,
    _release_order_barriers,
    _route_keeping_order,
    _transpile_preserving_residual_phases,
)
from quport.entanglement import (
    _MAX_UNITARY_QUBITS,
    _has_custom_matrix,
    _standard_gate_array_overridden,
    _uses_stored_unitary,
    is_standard_gate,
    is_standard_namesake,
)
from quport.hypergraph import build_distributable_packets
from quport.interaction import (
    extract_temporal_twoq_weights,
    extract_twoq_weights,
    validate_temporal_decay,
)
from quport.layout import compute_layout_hints, naive_layout
from quport.metrics import CircuitMetrics, compute_metrics
from quport.partition import (
    PartitionDiagnostics,
    PartitionResult,
    balanced_greedy_partition,
    ebit_partition,
    heavy_edge_clustering_partition,
    tpccap_partition,
    tpccap_sa_partition,
)

BenchmarkRow: TypeAlias = dict[str, int | float | str]
SweepSummaryRow: TypeAlias = dict[str, float | str]
_StringT = TypeVar("_StringT", bound=str)
_BENCHMARK_METHOD_IDS = {
    "baseline": 0.0,
    "balanced": 1.0,
    "tpccap": 2.0,
    "tpccap_sa": 3.0,
    "cluster": 4.0,
    "ebit": 5.0,
}
_BENCHMARK_METHOD_LABELS = {
    method_id: strategy for strategy, method_id in _BENCHMARK_METHOD_IDS.items()
}
_MAPPING_STRATEGIES = tuple(
    name for name in _BENCHMARK_METHOD_IDS if name != "baseline"
)
_TOPOLOGY_AWARE_STRATEGIES = ("tpccap", "tpccap_sa", "ebit")


class _SmallQDrift(ProductFormula):
    """Defer sampling an exactly zero- or one-step QDrift evolution."""

    def __init__(self, synthesis: QDrift, angle: Fraction) -> None:
        super().__init__(**synthesis.settings)
        self._angle = angle
        self._rng = synthesis.rng

    def expand(
        self, evolution: PauliEvolutionGate
    ) -> list[tuple[str, list[int], float]]:
        if not self._angle:
            return []
        operator = evolution.operator
        groups = operator if isinstance(operator, list) else [operator]
        atoms = [atom for group in groups for atom in group.to_sparse_list()]
        weights = [Fraction(abs(complex(coeff).real)) for _, _, coeff in atoms]
        total = sum(weights)
        sample = self._rng.choice(
            len(atoms), p=[float(weight / total) for weight in weights]
        )
        label, qubits, coefficient = atoms[sample]
        rotation = float(2 * self._angle)
        return [
            (label, qubits, rotation if complex(coefficient).real > 0 else -rotation)
        ]


_BUILTIN_EVOLUTION_SYNTHESIS = (
    LieTrotter,
    MatrixExponential,
    QDrift,
    SuzukiTrotter,
    _SmallQDrift,
)
_LARGE_DENSE_ANGLE = 1 / sqrt(float_info.epsilon)
_MAX_JOINT_SPECTRUM_QUBITS = 6
_PAULI_PROJECTORS = {
    "+": ("X", 1),
    "-": ("X", -1),
    "r": ("Y", 1),
    "l": ("Y", -1),
    "0": ("Z", 1),
    "1": ("Z", -1),
}
_PAULI_ROTATIONS = (
    RXGate,
    RYGate,
    RZGate,
    RXXGate,
    RYYGate,
    RZZGate,
    RZXGate,
    CRXGate,
    CRYGate,
    CRZGate,
)
_PHASE_ROTATIONS = (PhaseGate, U1Gate, CPhaseGate, CU1Gate)
_ROTATION_PERIOD_FACTORS = {
    **dict.fromkeys(_PAULI_ROTATIONS, (2,)),
    **dict.fromkeys(_PHASE_ROTATIONS, (1,)),
    RGate: (2, 1),
    UGate: (2, 1, 1),
    U2Gate: (1, 1),
    U3Gate: (2, 1, 1),
    CUGate: (2, 1, 1, 1),
    CU3Gate: (2, 1, 1),
    MCPhaseGate: (1,),
    XXMinusYYGate: (2, 1),
    XXPlusYYGate: (2, 1),
}
_PARAMETERIZED_ROTATIONS = (
    RXGate,
    RYGate,
    RZGate,
    RGate,
    PhaseGate,
    U1Gate,
    UGate,
    U2Gate,
    U3Gate,
)
_PARAMETERIZED_PAIR_ROTATIONS = (
    RXXGate,
    RYYGate,
    RZZGate,
    RZXGate,
    XXPlusYYGate,
    XXMinusYYGate,
)
_PARAMETERIZED_CONTROLLED_ROTATIONS = {
    CPhaseGate: PhaseGate,
    CRXGate: RXGate,
    CRYGate: RYGate,
    CRZGate: RZGate,
    CU1Gate: U1Gate,
    CUGate: UGate,
    CU3Gate: U3Gate,
    MCPhaseGate: PhaseGate,
}
_NATIVE_SINGLE_CONTROL_ROTATIONS = {
    RXGate: CRXGate,
    RYGate: CRYGate,
    RZGate: CRZGate,
    PhaseGate: CPhaseGate,
    U1Gate: CU1Gate,
}
_AXIS_EULER_ROTATIONS: dict[type[Gate], tuple[str, type[Gate]]] = {
    RGate: ("r", RXGate),
    UGate: ("u", RYGate),
    U3Gate: ("u3", RYGate),
    CUGate: ("cu", CRYGate),
    CU3Gate: ("cu3", CRYGate),
}
_ZYZ_UNROLLED_GATES = (
    HGate,
    type(HGate()),
    SXGate,
    type(SXGate()),
    SXdgGate,
    type(SXdgGate()),
)
_FULL_TURN = Fraction(tau)
_UNCONDITIONAL_DEFINITIONS = (Gate, Instruction)


def _names_a_directory(name: str) -> bool:
    """Whether a path ends in a directory's name, such as ``new/`` or ``new/.``."""
    return os.path.basename(name) in ("", ".", "..")


def _lstat_if_present(path: Path) -> os.stat_result | None:
    """Read entry metadata, allowing only ordinary missing-file errors."""
    try:
        return path.lstat()
    except FileNotFoundError as exc:
        if getattr(exc, "winerror", None) not in (None, 2, 3):
            raise
        return None


def _link_target_unwritable(link: Path) -> bool:
    """Whether a file output cannot be created through a dangling symlink."""
    # Check every directory in the stored target. A parent like 'missing/..'
    # can pass is_dir() on Windows even though opening the link fails.
    for _ in range(40):
        name = os.readlink(link)
        if _names_a_directory(name):
            return True
        link = link.parent / name
        if any(not parent.is_dir() for parent in link.parents):
            return True
        target = _lstat_if_present(link)
        if target is None:
            return False
        if not stat.S_ISLNK(target.st_mode):
            return stat.S_ISDIR(target.st_mode)
    return True


def _validate_out_csv(out_csv: object, *, label: str = "out_csv") -> str:
    """Check an output path before a run spends minutes on the results.

    The file is only opened once every trial has run, so a path that can never
    be written -- not a path at all, empty, holding a NUL, an existing
    directory, or under a file where its directory should be -- would
    otherwise throw the whole run away at the end.
    """
    if not isinstance(out_csv, str | os.PathLike):
        raise ValueError(f"{label} must be a filesystem path")
    path = os.fspath(out_csv)
    if not isinstance(path, str) or not path:
        raise ValueError(f"{label} must be a non-empty path")
    if "\x00" in path:
        raise ValueError(f"{label} must not contain a NUL character")
    if is_windows_null(path):
        return path
    # Path() drops a trailing separator and a final ".", so look at the text:
    # either names a directory however the rest of the path turns out.
    if _names_a_directory(path):
        raise ValueError(f"{label} {path!r} names a directory, not a file")
    target = Path(path)
    try:
        if target.is_dir():
            raise ValueError(f"{label} {path!r} names a directory, not a file")
        # The directory is created when the file is written, which works only
        # if the nearest part of the path that already exists is a directory.
        # A symbolic link counts as existing even when broken or looping: the
        # directory cannot be created in its place.
        for ancestor in target.parents:
            if ancestor.is_symlink() or ancestor.exists():
                if not ancestor.is_dir():
                    raise ValueError(
                        f"{label} {path!r} cannot be created: {str(ancestor)!r} "
                        "is not a directory"
                    )
                break
        if (
            target.is_symlink()
            and not target.exists()
            and _link_target_unwritable(target)
        ):
            # Writing follows the link, so its own target must be creatable.
            raise ValueError(
                f"{label} {path!r} cannot be created: it is a broken " "symbolic link"
            )
        # Path predicates may hide filesystem errors, including an overlong
        # filename. A new output can be missing, so probe the entry and allow
        # only ordinary file-not-found or path-not-found errors.
        _lstat_if_present(target)
    except OSError as exc:  # a name too long for the filesystem, for one
        raise ValueError(f"{label} {path!r} cannot be used: {exc}") from None
    return path


def benchmark_method_labels() -> dict[float, str]:
    """Return a copy of the stable numeric benchmark-method label map."""
    return dict(_BENCHMARK_METHOD_LABELS)


def _validate_positive_int(value: object, *, label: str) -> int:
    """Return a positive integer, rejecting bools and non-integral values."""
    out = validate_nonnegative_integral(value, label=label)
    if out <= 0:
        raise ValueError(f"{label} must be positive")
    return out


def _validate_string_sequence(
    values: Sequence[_StringT],
    *,
    label: str,
    allowed: Sequence[str] | None = None,
) -> tuple[_StringT, ...]:
    """Validate an API sequence of strings without treating a bare string as a sequence."""
    if isinstance(values, str | bytes | bytearray):
        raise ValueError(f"{label} must be a sequence of strings, not a string")
    if not isinstance(values, Sequence):
        raise ValueError(f"{label} must be a sequence of strings")
    out = tuple(values)
    for idx, value in enumerate(out):
        if not isinstance(value, str):
            raise ValueError(f"{label}[{idx}] must be a string")
        if allowed is not None and value not in allowed:
            raise ValueError(
                f"Unknown {label}[{idx}] {value!r}. Choose one of {', '.join(allowed)}."
            )
    return out


def _validate_strategy_sequence(
    values: Sequence[str],
    *,
    label: str,
) -> tuple[str, ...]:
    """Validate benchmark/sweep strategy names, preserving caller order."""
    selected = _validate_string_sequence(values, label=label)
    if not selected:
        raise ValueError(f"{label} must contain at least one strategy")

    seen: set[str] = set()
    duplicates: list[str] = []
    for strategy in selected:
        if strategy in seen and strategy not in duplicates:
            duplicates.append(strategy)
        seen.add(strategy)
    if duplicates:
        duplicate_list = ", ".join(duplicates)
        raise ValueError(f"{label} contains duplicate strategies: {duplicate_list}")

    unknown = sorted(set(selected) - set(_BENCHMARK_METHOD_IDS))
    if unknown:
        allowed = ", ".join(_BENCHMARK_METHOD_IDS)
        raise ValueError(
            f"Unknown {label}: {', '.join(unknown)}. Use any of: {allowed}."
        )
    return selected


def _validate_nonnegative_int_sequence(
    values: Sequence[int],
    *,
    label: str,
) -> tuple[int, ...]:
    """Validate a non-string sequence of non-negative integers."""
    if isinstance(values, str | bytes | bytearray) or not isinstance(values, Sequence):
        raise ValueError(f"{label} must be a sequence of non-negative integers")
    return tuple(
        validate_nonnegative_integral(value, label=f"{label}[{idx}]")
        for idx, value in enumerate(values)
    )


@dataclass(frozen=True)
class MapResult:
    """Outputs of a mapping+transpilation run."""

    mapped_circuit: QuantumCircuit
    cfg: MultiQPUConfig
    partition: list[int]
    partition_cut: float
    strategy: str
    partition_diagnostics: PartitionDiagnostics | None
    mapping_time_s: float
    transpile_time_s: float
    metrics: CircuitMetrics
    cost: CostBreakdown


def _transpiler_seed(seed: int | None) -> int | None:
    """Provide a reproducible seed that also fits Qiskit's unsigned 64-bit RNG."""
    if seed is None or seed < 2**64:
        return seed
    return random.Random(seed).getrandbits(64)


def _require_circuit_capacity(logical_qubits: int, arch: MultiQPUArchitecture) -> None:
    if logical_qubits > arch.n_phys:
        raise ValueError(
            f"Logical qubits={logical_qubits} exceed physical qubits={arch.n_phys} in config."
        )


def _require_mapping_strategy(strategy: object) -> None:
    if not isinstance(strategy, str) or strategy not in _MAPPING_STRATEGIES:
        choices = ", ".join(repr(name) for name in _MAPPING_STRATEGIES)
        raise ValueError(f"Unknown strategy {strategy!r}. Choose one of {choices}.")


def _translate_to_basis(
    qc: QuantumCircuit, basis_gates: Sequence[str], seed: int | None
) -> QuantumCircuit:
    """Translate the circuit into a safe basis before routing.

    This avoids direction-fixing errors for gates that cannot be auto-flipped by the transpiler.
    Preserve the circuit's behavior on arbitrary input states.
    """
    basis = list(basis_gates)
    box_basis = set(basis) | {"global_phase"}
    native = partial(
        transpile,
        optimization_level=0,
        seed_transpiler=_transpiler_seed(seed),
        qubits_initially_zero=False,
    )

    def translate(circuit: QuantumCircuit, **options: Any) -> QuantumCircuit:
        return _transpile_preserving_delay_precision(
            circuit, partial(native, **options)
        )

    def translate_box(box: QuantumCircuit) -> QuantumCircuit:
        if all(item.operation.name in box_basis for item in box.data):
            return box
        return _transpile_preserving_residual_phases(
            box, partial(translate, basis_gates=basis)
        )

    def compile_basis(circuit: QuantumCircuit) -> QuantumCircuit:
        circuit = _normalize_basis_input(
            _packed_operand_view(circuit), basis_gates=basis_gates
        )
        circuit = _preserve_loop_exit_operands(circuit)
        target = _loop_control_target(circuit, basis_gates)
        return _transpile_preserving_residual_phases(
            circuit,
            partial(
                translate,
                basis_gates=basis if target is None else None,
                target=target,
            ),
            translate_box=translate_box,
        )

    with _legacy_mcx_synthesis():
        return _transpile_preserving_unused_uint_declarations(qc, compile_basis)


def _preserve_loop_exit_operands(
    circuit: QuantumCircuit, *, loop_body: bool = False, standalone_only: bool = False
) -> QuantumCircuit:
    """Order a jump against the operations it can skip in the nearest loop."""
    variables = _written_scope_vars(circuit) if loop_body else ()
    repair_scope = loop_body and (
        not standalone_only
        or bool(variables)
        or bool(_written_scope_vars(circuit, include_open_locals=True))
    )
    instructions = []
    changed = False
    for index, instruction in enumerate(circuit.data):
        item = instruction
        operation = item.operation
        if isinstance(operation, ControlFlowOp):
            blocks = operation.blocks
            updated = tuple(
                _preserve_loop_exit_operands(
                    block,
                    loop_body=isinstance(operation, ForLoopOp | WhileLoopOp),
                    standalone_only=standalone_only,
                )
                for block in blocks
            )
            if any(old is not new for old, new in zip(blocks, updated, strict=True)):
                rebound = operation.replace_blocks(updated)
                rebound.label = operation.label
                if isinstance(operation, ForLoopOp):
                    _carry_unused_uint_loop_declaration(operation, rebound)
                operation = rebound
                item = item.replace(operation=operation)
        if (
            repair_scope
            and isinstance(operation, ControlFlowOp | BreakLoopOp | ContinueLoopOp)
            and _may_exit_control_scope(operation)
        ):
            used_qubits = set(item.qubits)
            used_clbits = set(item.clbits)
            item = item.replace(
                operation=_widen_control_scope_exit(
                    operation,
                    circuit.num_qubits,
                    circuit.num_clbits,
                    variables=variables,
                ),
                qubits=(
                    *item.qubits,
                    *(q for q in circuit.qubits if q not in used_qubits),
                ),
                clbits=(
                    *item.clbits,
                    *(c for c in circuit.clbits if c not in used_clbits),
                ),
            )
        instructions.append(item)
        changed |= item is not instruction
        if repair_scope and isinstance(operation, BreakLoopOp | ContinueLoopOp):
            tail = circuit.data[index + 1 :]
            retained = []
            padding = _qasm3_padding_offsets((circuit,)) if standalone_only else set()
            if standalone_only and all(
                offset in padding or _is_loop_exit_tail_leaf(child)
                for offset, child in enumerate(tail, start=index + 1)
            ):
                # Keep saved marker offsets. The widened jump orders every
                # retained barrier even when other dead leaf work is removed.
                jump_qubits = set(item.qubits)
                retained = [
                    child
                    for child in tail
                    if isinstance(child.operation, Barrier)
                    and jump_qubits.issuperset(child.qubits)
                ]
            instructions.extend(retained)
            changed |= len(retained) != len(tail)
            break
    if not changed:
        return circuit
    out = circuit.copy_empty_like()
    out.data = instructions
    return out


def _normalize_basis_input(
    circuit: QuantumCircuit,
    *,
    basis_gates: Sequence[str] = ("u", "cx"),
    in_definition: bool = False,
    in_control_flow: bool = False,
    phase_terms: list[float] | None = None,
) -> QuantumCircuit:
    """Inline standard namesakes and give global barriers explicit operands.

    Qiskit's basis translation finds a gate's decomposition by its name, so a
    custom ``swap`` defined as a single CX is translated as a real SWAP, and a
    parameterless custom ``rzz`` as Qiskit's ``rzz(theta)`` with ``theta``
    left unbound -- neither computes the circuit. Inlining the definition
    first keeps what the circuit says; an OpenQASM 2 program that defines its
    own ``swap`` loads as exactly such a gate. A zero-operand barrier needs
    explicit wires for Qiskit's dependency graph and physical-address QASM,
    so it names every wire of its containing circuit. Omit barriers from
    zero-wire control bodies and inlined definitions so they cannot become
    barriers on the caller's wires. Inlining defined custom instructions in
    control blocks also covers Qiskit releases that leave those definitions
    intact and keeps their phases at the call site. Inlining timed definitions
    exposes their delays to the duration guard before native conversion.
    When an unconditional scope would lose definition phases during unrolling,
    collect their numeric terms before native translation folds them.
    """
    owns_phase_terms = (
        phase_terms is None and not in_control_flow and _loses_definition_phase(circuit)
    )
    if owns_phase_terms:
        phase_terms = []
    if phase_terms is None and not _needs_basis_normalization(
        circuit,
        basis_gates=basis_gates,
        in_definition=in_definition,
        in_control_flow=in_control_flow,
    ):
        return circuit
    out = circuit.copy_empty_like()
    if phase_terms is not None and isinstance(out.global_phase, (int, float)):
        phase_terms.append(out.global_phase)
        out.global_phase = 0.0
    for instruction in circuit.data:
        if (
            (in_definition or in_control_flow)
            and not circuit.num_qubits
            and isinstance(instruction.operation, Barrier)
        ):
            continue
        _append_expanded(
            out,
            instruction.operation,
            list(instruction.qubits),
            list(instruction.clbits),
            basis_gates=basis_gates,
            in_control_flow=in_control_flow,
            phase_terms=phase_terms,
        )
    if owns_phase_terms and phase_terms is not None:
        # Native translation can add phases of its own. Keep the exact
        # authored sum separate from that calculation.
        phase, corrections = split_numeric_phase(
            sum(map(Fraction, phase_terms), Fraction())
        )
        for term in (phase, *corrections):
            if term:
                out.append(GlobalPhaseGate(term), [])
    return out


def _has_unconditional_definition(operation: Any) -> bool:
    """Recognize authored instruction families that execute their definition."""
    kind = type(operation)
    return kind in _UNCONDITIONAL_DEFINITIONS or (
        isinstance(operation, Instruction)
        and not (kind.__module__ or "").startswith("qiskit.")
        and not isinstance(
            operation,
            (
                ControlFlowOp,
                ControlledGate,
                HamiltonianGate,
                LinearFunction,
                PauliEvolutionGate,
                _DeferredControlledPhaseGate,
                _DeferredScalarPhaseGate,
            ),
        )
        and not is_standard_gate(operation)
        and not _reads_custom_matrix(operation, bare=False)
    )


def _scope_phase_terms(
    circuit: QuantumCircuit, active: frozenset[int] = frozenset()
) -> Iterator[float | ParameterExpression]:
    """Read phases that native unrolling can add to this unconditional scope."""
    phase = circuit.global_phase
    if isinstance(phase, ParameterExpression) or phase:
        yield phase
    inside_definition = bool(active)
    active = active | {id(circuit)}
    for instruction in circuit.data:
        operation = instruction.operation
        if _has_unconditional_definition(operation):
            definition = _user_definition(operation)
            if definition is not None and id(definition) not in active:
                yield from _scope_phase_terms(definition, active)
        elif (
            inside_definition
            and type(operation) is GlobalPhaseGate
            and isinstance(operation.params[0], ParameterExpression)
        ):
            # Track symbolic scalar leaves before authored bodies are exposed
            # to the scope's phase preservation pass.
            yield operation.params[0]


def _loses_definition_phase(circuit: QuantumCircuit) -> bool:
    """Check whether native numeric folding loses a definition phase."""
    accumulated: float | ParameterExpression = 0.0
    numeric_phase = 0.0
    exact = Fraction()
    loses_phase = False
    for term in _scope_phase_terms(circuit):
        if isinstance(term, (int, float)):
            if not isfinite(term):
                return False
            # Numeric terms can lose part of their sum even when an earlier
            # symbolic phase prevents their sum from being inspected directly.
            numeric_phase = (numeric_phase + term) % tau
            exact += Fraction(term)
        combined = accumulated + term
        loses_phase = loses_phase or (
            _loses_numeric_phase(term, accumulated)
            or _loses_numeric_phase(accumulated, term)
        )
        accumulated = combined % tau if isinstance(combined, (int, float)) else combined
    return loses_phase or numeric_phase != float(exact % _FULL_TURN)


def _needs_basis_normalization(
    circuit: QuantumCircuit,
    *,
    basis_gates: Sequence[str] = (),
    in_definition: bool = False,
    in_control_flow: bool = False,
) -> bool:
    if in_definition and circuit.num_stretches:
        # Native unrolling does not carry stretch declarations into the caller.
        return True
    return any(
        (
            isinstance(instruction.operation, Barrier)
            and not instruction.qubits
            and (circuit.num_qubits > 0 or in_definition or in_control_flow)
        )
        or (
            in_definition
            and isinstance(instruction.operation, (ControlFlowOp, Delay, Store))
        )
        or (in_control_flow and _requires_scoped_synthesis(instruction.operation))
        or (
            not isinstance(instruction.operation, PauliEvolutionGate)
            and _reads_custom_matrix(instruction.operation, bare=False)
        )
        or _needs_operation_expansion(
            instruction.operation,
            basis_gates=basis_gates,
            in_control_flow=in_control_flow,
            global_phase=circuit.global_phase,
        )
        for instruction in circuit.data
    )


def _needs_operation_expansion(
    operation: Any,
    *,
    basis_gates: Sequence[str] = (),
    in_control_flow: bool = False,
    global_phase: float | ParameterExpression = 0.0,
    collect_definition_phases: bool = False,
    matrix_base: bool = False,
) -> bool:
    """Whether an operation is a namesake or has a definition requiring normalization.

    Qiskit unrolls a custom gate before translating what it contains, so a
    namesake used inside another custom gate reaches the name-keyed lookup
    just as surely as one written at the top level.
    """
    if isinstance(operation, (_DeferredControlledPhaseGate, _DeferredScalarPhaseGate)):
        # Keep the raw phase gates out of native definition-phase folding.
        return True
    if is_standard_namesake(operation) or _bounded_rotation(operation) is not operation:
        return True
    if not matrix_base and (
        _needs_parameterized_rotation(operation)
        or _is_diagonal_euler_rotation(operation)
        or _can_lower_numeric_euler_to_zyz(operation, basis_gates)
        or _can_unroll_fixed_gate_to_zyz(operation, basis_gates)
        or _axis_euler_kind(operation) is not None
        or _rotation_angle_to_lower(operation, basis_gates) is not None
    ):
        return True
    if isinstance(operation, ControlFlowOp):
        return any(
            _needs_basis_normalization(
                block, basis_gates=basis_gates, in_control_flow=True
            )
            for block in operation.blocks
        )
    if isinstance(operation, AnnotatedOperation):
        # Synthesis builds the controlled or powered base from its name too.
        base = operation.base_op
        uses_base_matrix = _uses_sdk_annotation_matrix(operation)
        return (
            in_control_flow
            or _parameterized_rotation_parts(operation) is not None
            or _native_rotation_square(operation, basis_gates) is not None
            or _parameterized_composite_parts(operation) is not None
            or (uses_base_matrix and _reads_custom_matrix(base, bare=True))
            or _structured_gate_power_parts(operation) is not None
            or _integer_rotation_power(operation) is not None
            or _fractional_rotation(operation) is not None
            or _ordered_principal_powers(operation) is not None
            or _scalar_annotation_parts(operation) is not None
            or _needs_operation_expansion(base, matrix_base=uses_base_matrix)
            or _normalize_annotation_phases(
                base,
                matrix_context="base" if uses_base_matrix else None,
            )
            is not base
        )
    if isinstance(operation, PauliEvolutionGate):
        synthesis = operation.synthesis
        # A supplied synthesis can emit arbitrary gates, including namesakes.
        # Normalize that result before Qiskit translates by gate name.
        if (
            (
                not matrix_base
                and _symbolic_z_evolution_parts(operation, basis_gates) is not None
            )
            or (
                _is_identity_native_evolution(operation)
                and (
                    not matrix_base
                    or type(operation).to_matrix is not Gate.to_matrix
                    or operation._definition is None
                )
            )
            or type(synthesis) not in _BUILTIN_EVOLUTION_SYNTHESIS
            or getattr(synthesis, "atomic_evolution", None) is not None
            or _pauli_formula_scale(operation) is not None
            or _local_exponential_angles(operation) is not None
            or _pauli_exponential_plan(operation) is not None
            or _qdrift_adjustment(operation) is not None
        ):
            return True
    if type(operation) is HamiltonianGate:
        if (
            _diagonal_hamiltonian_spectrum(operation, respect_definition=True)
            is not None
            or _paired_hamiltonian_angles(operation, respect_definition=True)
            is not None
        ):
            return True
        # Ordinary basis translation executes the cached definition. A bare
        # annotation operand can instead provide its native matrix.
        cached = operation._definition
        return (
            not matrix_base
            and isinstance(cached, QuantumCircuit)
            and _needs_basis_normalization(
                cached, basis_gates=basis_gates, in_definition=True
            )
        )
    # Qiskit's transpiler also reserves instruction and control-flow names
    # outside its standard gate mapping.
    if (
        operation.name in CONTROL_FLOW_OP_NAMES
        or (operation.name == "barrier" and not isinstance(operation, Barrier))
        or (operation.name == "break_loop" and not isinstance(operation, BreakLoopOp))
        or (
            operation.name == "continue_loop"
            and not isinstance(operation, ContinueLoopOp)
        )
        or (operation.name == "store" and not isinstance(operation, Store))
        or (operation.name == "unitary" and not isinstance(operation, UnitaryGate))
        or operation.name == "snapshot"
    ):
        return True
    definition = _user_definition(operation)
    if definition is None:
        return False
    if type(operation) is LinearFunction:
        import numpy as np

        matrix = _linear_definition_matrix(definition, operation.num_qubits)
        return matrix is None or not np.array_equal(matrix, operation.linear)
    unconditional = _has_unconditional_definition(operation)
    if unconditional and any(
        type(item.operation) is GlobalPhaseGate
        and (
            isinstance(item.operation.params[0], ParameterExpression)
            or finite_phase_angle(item.operation.params[0]) is not None
        )
        for item in definition.data
    ):
        # Expose explicit scalar steps before native unrolling can fold them
        # into a rounded circuit header. The scoped phase pass keeps them raw.
        return True
    if (
        collect_definition_phases
        and unconditional
        and any(
            isinstance(phase, (int, float)) and phase
            for phase in _scope_phase_terms(definition)
        )
    ):
        return True
    if unconditional or type(operation) is ControlledGate:
        phase = definition.global_phase
        if (
            in_control_flow
            or _loses_numeric_phase(phase, global_phase)
            or (_loses_numeric_phase(global_phase, phase))
        ):
            return True
    return _needs_basis_normalization(
        definition, basis_gates=basis_gates, in_definition=True
    )


def _user_definition(operation: Any) -> QuantumCircuit | None:
    """Read an authored definition that basis translation may need to inspect.

    Reuse existing bodies of definition-driven library gates and let Qiskit
    synthesize their defaults lazily. Their definitions can be costly to build.
    """
    if (
        is_standard_gate(operation)
        or isinstance(operation, ControlFlowOp)
        or _uses_stored_unitary(operation)
    ):
        return None
    if type(operation) is LinearFunction:
        return operation._definition
    if type(operation) is MCPhaseGate:
        # The public getter applies open controls to the cached closed body.
        return operation.definition if operation._definition is not None else None
    # Qiskit's singleton classes are made at runtime and carry no module.
    module = type(operation).__module__ or ""
    if module.startswith("qiskit.circuit.library"):
        return None
    definition = getattr(operation, "definition", None)
    return definition if isinstance(definition, QuantumCircuit) else None


def _requires_scoped_synthesis(operation: Any) -> bool:
    """Recognize operations that need synthesis before recursive translation."""
    if _uses_stored_unitary(operation):
        return True
    if isinstance(operation, ControlledGate) and (
        operation.ctrl_state != (1 << operation.num_ctrl_qubits) - 1
        or (
            operation.num_qubits > 2
            and not SessionEquivalenceLibrary.has_entry(operation)
        )
    ):
        return True
    # Qiskit 2.0 can skip high-level synthesis inside control-flow blocks.
    return str(qiskit.__version__).startswith("2.0.") and (
        isinstance(operation, (Clifford, Pauli))
        or (
            (type(operation).__module__ or "").startswith("qiskit.circuit.library")
            and not is_standard_gate(operation)
        )
    )


def _synthesize_scoped_operation(
    operation: Any,
    basis_gates: Sequence[str],
    *,
    use_universal_basis: bool = False,
) -> QuantumCircuit:
    """Unroll a gate before it enters a control-flow block."""
    fragment = QuantumCircuit(operation.num_qubits, operation.num_clbits)
    fragment.append(operation, fragment.qubits, fragment.clbits)
    synthesis = HighLevelSynthesis(
        basis_gates=["u", "cx"] if use_universal_basis else list(basis_gates),
        equivalence_library=None if use_universal_basis else SessionEquivalenceLibrary,
        qubits_initially_zero=False,
    )
    return PassManager(synthesis).run(fragment)


def _uses_native_mcphase_definition(operation: MCPhaseGate) -> bool:
    cached = operation._definition
    return cached is None or bool(
        cached == MCPhaseGate(operation.params[0], operation.num_ctrl_qubits).definition
    )


def _needs_parameterized_rotation(operation: Any) -> bool:
    kind = type(operation)
    return (
        (
            kind in _PARAMETERIZED_ROTATIONS
            or kind in _PARAMETERIZED_PAIR_ROTATIONS
            or kind in _PARAMETERIZED_CONTROLLED_ROTATIONS
        )
        and any(
            isinstance(parameter, ParameterExpression) and parameter.parameters
            for parameter in operation.params
        )
        and (kind is not MCPhaseGate or _uses_native_mcphase_definition(operation))
    )


def _rotation_angle_to_lower(
    operation: Any, basis_gates: Sequence[str] = ()
) -> float | None:
    kind = type(operation)
    if kind not in (
        *_PHASE_ROTATIONS,
        *_PARAMETERIZED_PAIR_ROTATIONS,
        RZGate,
        CRXGate,
        CRYGate,
        CRZGate,
    ):
        return None
    angle = finite_phase_angle(operation.params[0])
    if angle is not None and (
        0 < abs(angle) < float_info.min
        or kind in (RXXGate, RYYGate, RZXGate)
        or (kind in (CPhaseGate, CU1Gate, CRZGate) and not operation.ctrl_state)
        or (
            (
                0 < abs(angle) < _TINY_ROTATION_ANGLE_LIMIT
                or _can_lower_exchange_to_crx(operation, basis_gates)
                or (
                    kind in (CRXGate, CRYGate)
                    and "cx" not in basis_gates
                    and "cz" in basis_gates
                    and ("rx" if kind is CRXGate else "ry") in basis_gates
                    and 2 * (angle / 4) == angle / 2
                )
            )
            and _has_native_rotation_definition(operation)
        )
    ):
        return angle
    return None


def _numeric_rotation_definition(
    operation: Gate, angle: float, basis_gates: Sequence[str]
) -> QuantumCircuit | None:
    """Lower open phases, small rotations and native Pauli pairs explicitly."""
    if operation.name in basis_gates:
        return None
    native = _native_open_rotation_definition(operation, basis_gates)
    if native is not None:
        return native
    kind = type(operation)
    if kind in _PARAMETERIZED_PAIR_ROTATIONS:
        return _direct_pauli_pair_definition(operation, basis_gates)
    if (
        kind in (CPhaseGate, CU1Gate, CRZGate)
        and not 0 < abs(angle) < float_info.min
        and "cx" not in basis_gates
    ):
        return None
    if kind in (PhaseGate, U1Gate):
        if "p" in basis_gates:
            body = QuantumCircuit(1)
            body.p(angle, 0)
            return body
        if "u" in basis_gates or "u3" in basis_gates:
            body = QuantumCircuit(1)
            body.u(0, 0, angle, 0)
            return body
        return _parameterized_rotation_definition(operation, basis_gates)

    phase_basis = {"p", "rz", "u", "u3"}.intersection(basis_gates)
    if kind is RZGate:
        if not phase_basis:
            return None
        half = angle / 2
        body = QuantumCircuit(1)
        body.append(GlobalPhaseGate(-half), [])
        body.p(2 * half, 0)
    elif kind in (CPhaseGate, CU1Gate):
        if not phase_basis:
            return None
        body = _two_control_phase_parity(
            angle / 2, 2 | operation.ctrl_state, scalar_phases=(angle,)
        )
    elif kind is CRXGate:
        half = angle / 2
        if 2 * (half / 2) != half or not _has_native_rotation_definition(operation):
            return None
        return _single_control_rx_definition(half, operation.ctrl_state, basis_gates)
    elif kind is CRYGate:
        if not {"ry", "u", "u3"}.intersection(basis_gates):
            return None
        half = angle / 2
        # CRY rounds its half-angle first. Each RY must halve that rounded value exactly.
        use_cz = "cz" in basis_gates and 2 * (half / 2) == half
        body = QuantumCircuit(2)
        # Both Z and X reverse an RY rotation's angle.
        toggle = body.cz if use_cz else body.cx
        body.ry(half, 1)
        toggle(0, 1)
        body.ry(-half if operation.ctrl_state else half, 1)
        toggle(0, 1)
    elif phase_basis:
        body = _single_control_rz_definition(
            angle / 2, operation.ctrl_state, use_rz=phase_basis == {"rz"}
        )
    else:
        return None
    return _normalize_basis_input(body, basis_gates=basis_gates)


def _native_open_rotation_definition(
    operation: Gate, basis_gates: Sequence[str]
) -> QuantumCircuit | None:
    """Keep the authored angle if the basis has the closed control gate."""
    if (
        type(operation) not in (CPhaseGate, CU1Gate, CRXGate, CRYGate, CRZGate)
        or operation.ctrl_state
        or not operation.name.endswith("_o0")
        or not {"x", operation.name.removesuffix("_o0")}.issubset(basis_gates)
        or not _has_native_rotation_definition(operation)
    ):
        return None
    body = QuantumCircuit(2)
    body.x(0)
    body.append(type(operation)(*operation.params, label=operation.label), [0, 1])
    body.x(0)
    return body


def _native_controlled_rotation_definition(
    operation: Gate, ctrl_state: int, basis_gates: Sequence[str], *, inverse: bool
) -> QuantumCircuit | None:
    """Use a selected native controlled gate without splitting its angle."""
    constructor = _NATIVE_SINGLE_CONTROL_ROTATIONS.get(type(operation))
    if constructor is None or not _has_native_rotation_definition(operation):
        return None
    angle = operation.params[0]
    controlled = constructor(
        -angle if inverse else angle, label=operation.label, ctrl_state=ctrl_state
    )
    if not ctrl_state:
        return _native_open_rotation_definition(controlled, basis_gates)
    if controlled.name not in basis_gates:
        return None
    body = QuantumCircuit(2)
    body.append(controlled, body.qubits)
    return body


def _native_euler_needs_phase_split(operation: Gate) -> bool:
    """Whether a native Euler matrix could add an unbound phase to another."""
    kind = type(operation)
    if kind not in (UGate, U2Gate, U3Gate, CUGate, CU3Gate):
        return False
    phases = operation.params if kind is U2Gate else operation.params[1:]
    return (
        any(
            isinstance(parameter, ParameterExpression) and parameter.parameters
            for parameter in phases
        )
        and sum(finite_phase_angle(phase) != 0.0 for phase in phases) > 1
    )


def _is_diagonal_euler_rotation(operation: Any) -> bool:
    return (
        type(operation) in (UGate, U3Gate, CUGate, CU3Gate)
        and finite_phase_angle(operation.params[0]) == 0.0
        and _has_native_rotation_definition(operation)
    )


def _can_lower_numeric_euler_to_zyz(operation: Any, basis_gates: Sequence[str]) -> bool:
    """Recognize native Euler gates that need explicit RY and Z-axis gates."""
    kind = type(operation)
    use_p = "p" in basis_gates
    if (
        "ry" not in basis_gates
        or (not use_p and "rz" not in basis_gates)
        or kind not in (UGate, U2Gate, U3Gate)
        or operation.name in basis_gates
    ):
        return False
    angles = tuple(map(finite_phase_angle, operation.params))
    phases = angles if kind is U2Gate else angles[1:]
    # Splitting very large phases can disagree with the native matrix's
    # rounded phi + lambda. RZ synthesis also needs exactly representable halves.
    return (
        all(angle is not None for angle in angles)
        and all(
            phase is not None
            and abs(phase) < tau
            and (use_p or 2 * (phase / 2) == phase)
            for phase in phases
        )
        and _has_native_rotation_definition(operation)
    )


def _can_unroll_fixed_gate_to_zyz(operation: Any, basis_gates: Sequence[str]) -> bool:
    # H exposes a numeric Euler gate. SX and its inverse use H and phase gates.
    return (
        type(operation) in _ZYZ_UNROLLED_GATES
        and operation.name not in basis_gates
        and "ry" in basis_gates
        and ("p" in basis_gates or "rz" in basis_gates)
        and is_standard_gate(operation)
        and _has_native_rotation_definition(operation)
    )


def _axis_euler_kind(operation: Any) -> type[Gate] | None:
    """Recognize native Euler gates with every phase fixed at zero."""
    candidate = _AXIS_EULER_ROTATIONS.get(type(operation))
    if candidate is None:
        return None
    name, axis = candidate
    if isinstance(operation, ControlledGate) and not operation.ctrl_state:
        name += "_o0"
    if (
        operation.name != name
        or any(finite_phase_angle(angle) != 0.0 for angle in operation.params[1:])
        or not _has_native_rotation_definition(operation)
    ):
        return None
    return axis


def _axis_euler_definition(
    operation: Gate, axis: type[Gate], basis_gates: Sequence[str]
) -> QuantumCircuit | None:
    """Replace the Euler gate with a selected axis gate at the original angle."""
    if operation.name in basis_gates:
        return None
    rotation = axis(operation.params[0], label=operation.label)
    open_control = isinstance(operation, ControlledGate) and not operation.ctrl_state
    if rotation.name not in basis_gates or (open_control and "x" not in basis_gates):
        return None
    body = QuantumCircuit(operation.num_qubits)
    if open_control:
        body.x(0)
    body.append(rotation, body.qubits)
    if open_control:
        body.x(0)
    return body


def _numeric_diagonal_euler_phases(operation: Gate) -> tuple[float, float] | None:
    """Read the native binary64 sums before reducing or splitting phases."""
    phi, lam = map(finite_phase_angle, operation.params[1:3])
    gamma = (
        finite_phase_angle(operation.params[3]) if type(operation) is CUGate else 0.0
    )
    if phi is None or lam is None or gamma is None:
        return None
    diagonal = (gamma + phi) + lam
    return (gamma, diagonal) if isfinite(diagonal) else None


def _can_lower_diagonal_euler(target: int, basis_gates: Sequence[str]) -> bool:
    return (
        target <= 1
        and not {"p", "rz", "u", "u3"}.isdisjoint(basis_gates)
        and (target == 0 or "cx" in basis_gates)
    )


def _diagonal_euler_definition(
    operation: Gate,
    target: int,
    ctrl_state: int,
    basis_gates: Sequence[str],
    *,
    inverse: bool,
) -> QuantumCircuit:
    body = QuantumCircuit(target + 1)
    numeric = _numeric_diagonal_euler_phases(operation)
    if numeric is not None:
        gamma, phase = (
            atan2(sin(angle), cos(angle)) if abs(angle) >= tau else angle
            for angle in numeric
        )
        if not target:
            if phase:
                body.p(phase, 0)
        else:
            relative = phase - gamma
            if Fraction(gamma) + Fraction(relative) == Fraction(phase):
                if gamma:
                    _append_single_control_phase(body, gamma, ctrl_state)
                if relative:
                    body.append(CPhaseGate(relative, ctrl_state=ctrl_state), [0, 1])
            else:
                # A rounded difference can change at least one eigenphase.
                for angle, state in ((gamma, ctrl_state), (phase, 2 | ctrl_state)):
                    if angle:
                        body.compose(
                            _two_control_phase_parity(
                                angle / 2, state, scalar_phases=(angle,)
                            ),
                            inplace=True,
                        )
    else:
        # Keep symbolic authored phases separate until the caller binds.
        for angle in operation.params[1:3]:
            if finite_phase_angle(angle) != 0.0:
                if target:
                    body.append(CPhaseGate(angle, ctrl_state=ctrl_state), [0, 1])
                else:
                    body.p(angle, 0)
        if type(operation) is CUGate:
            gamma_parameter = operation.params[3]
            if finite_phase_angle(gamma_parameter) != 0.0:
                _append_single_control_phase(body, gamma_parameter, ctrl_state)
    if inverse:
        body = body.inverse()
    return _translate_phase_primitives(body, basis_gates)


def _mcx_for_ry_basis(controls: int) -> QuantumCircuit:
    """Lower Qiskit's ancilla-free MCX to CX and fixed RY/RZ gates."""
    from qiskit.synthesis.multi_controlled import synth_mcx_noaux_v24

    universal = transpile(
        synth_mcx_noaux_v24(controls),
        basis_gates=["u", "cx"],
        optimization_level=0,
        qubits_initially_zero=False,
    )
    converted = universal.copy_empty_like()
    converted.global_phase = 0.0
    phases = [float(universal.global_phase)]
    for item in universal.data:
        if type(item.operation) is UGate:
            (wire,) = item.qubits
            theta, phi, lam = item.operation.params
            converted.rz(lam, wire)
            converted.ry(theta, wire)
            converted.rz(phi, wire)
            phases.append((phi + lam) / 2)
        else:
            converted.append(item)
    phase = fsum(phases)
    if phase:
        converted.append(GlobalPhaseGate(phase), [])
    return converted


def _control_pattern(controls: Sequence[ControlModifier]) -> tuple[int, int]:
    """Read the number and active state of controls prepended by annotations."""
    count = state = 0
    for control in controls:
        # Outer modifiers prepend their wires, including open controls.
        state = (state << control.num_ctrl_qubits) | control.ctrl_state
        count += control.num_ctrl_qubits
    return count, state


def _parameter_binary_attenuation(
    angle: ParameterExpression,
) -> tuple[Parameter, int] | None:
    """Recognize a negated or power-of-two attenuated authored parameter."""
    # QPY replay distinguishes an authored integer division from the
    # mathematically equivalent floating multiplication that binds differently.
    replay = getattr(angle, "_qpy_replay", None)
    if not isinstance(replay, (list, tuple)) or len(replay) not in (1, 2):
        return None
    parameter = getattr(replay[0], "lhs", None)
    if not isinstance(parameter, Parameter) or set(angle.parameters) != {parameter}:
        return None
    divisor = 1
    for index, instruction in enumerate(replay):
        if index and getattr(instruction, "lhs", ...) is not None:
            return None
        opcode = getattr(instruction, "op", None)
        name = getattr(opcode, "name", None) or str(opcode).rpartition(".")[2]
        operand = getattr(instruction, "rhs", None)
        if type(operand) is not int:
            return None
        if name == "MUL" and operand == -1:
            divisor = -divisor
        elif (
            name == "DIV"
            and abs(divisor) == 1
            and 1 < abs(operand) <= 1 << 62
            and abs(operand).bit_count() == 1
        ):
            divisor *= operand
        else:
            return None
    if divisor == 1 or angle != parameter / divisor:
        return None
    return parameter, divisor


def _parameterized_two_control_phase_parity(
    angle: float | ParameterExpression, state: int, *, inverse: bool
) -> QuantumCircuit | None:
    if isinstance(angle, Parameter) or not isinstance(angle, ParameterExpression):
        half = angle / 2
    else:
        attenuation = _parameter_binary_attenuation(angle)
        if attenuation is None:
            return None
        parameter, denominator = attenuation
        if abs(denominator) > 1 << 61:
            return None
        # When the selected phase has a representable half, dividing
        # the original input once gives that same component angle.
        half = parameter / (2 * denominator)
    if inverse:
        angle, half = -angle, -half
    return _two_control_phase_parity(half, state, scalar_phases=(angle,))


def _rotation_angle_divided(angle: Any, divisor: int) -> Any:
    if divisor == 1:
        return angle
    if isinstance(angle, ParameterExpression) and not isinstance(angle, Parameter):
        attenuation = _parameter_binary_attenuation(angle)
        if attenuation is not None:
            angle, denominator = attenuation
            divisor *= denominator
    # The SDK's symbolic evaluator accepts only signed 64-bit integer
    # divisors. Wide controls can require a larger power of two.
    limit = 1 << 62
    while abs(divisor) > limit and isinstance(angle, ParameterExpression):
        angle /= limit
        divisor //= limit
    return angle / divisor


def _single_control_rz_definition(
    half: float | ParameterExpression, state: int, *, use_rz: bool
) -> QuantumCircuit:
    """Use angle signs to select the control state without auxiliary X gates."""
    body = QuantumCircuit(2)
    if use_rz:
        rotation = body.rz
    else:
        rotation = body.p
        if not state:
            body.append(GlobalPhaseGate(-half), [])
    rotation(half, 1)
    body.cx(0, 1)
    rotation(-half if state else half, 1)
    body.cx(0, 1)
    return body


def _quarter_z_rotation(basis_gates: Sequence[str]) -> Gate | None:
    """Select a native quarter-turn and its native inverse for conjugation."""
    if {"s", "sdg"}.issubset(basis_gates):
        return SGate()
    angle = tau / 4
    if "p" in basis_gates:
        return PhaseGate(angle)
    if "u" in basis_gates:
        return UGate(0, 0, angle)
    if "u3" in basis_gates:
        return U3Gate(0, 0, angle)
    if "rz" in basis_gates:
        return RZGate(angle)
    return None


def _native_xy_rotation(
    angle: float | ParameterExpression, basis_gates: Sequence[str], *, about_x: bool
) -> Gate | None:
    native = RXGate if about_x else RYGate
    if ("rx" if about_x else "ry") in basis_gates:
        return native(angle)
    if {"u", "u3"}.isdisjoint(basis_gates):
        return None
    rotation = UGate if "u" in basis_gates else U3Gate
    quarter = tau / 4 if about_x else 0
    return rotation(angle, -quarter, quarter)


def _single_control_rx_definition(
    half: float, state: int, basis_gates: Sequence[str]
) -> QuantumCircuit | None:
    """Select the control branch by adding or cancelling two rotations."""
    body = QuantumCircuit(2)
    rotation = _native_xy_rotation(half, basis_gates, about_x=True)
    shift = None
    if "cz" in basis_gates and rotation is not None:
        toggle = body.cz
    else:
        shift = _quarter_z_rotation(basis_gates)
        rotation = _native_xy_rotation(half, basis_gates, about_x=False)
        if "cx" not in basis_gates or shift is None or rotation is None:
            return None
        toggle = body.cx
        # S† Y S = X. Rotate in the Y basis so that CX toggles the sign.
        body.append(shift, [1])
    body.append(rotation, [1])
    toggle(0, 1)
    body.append(rotation.inverse() if state else rotation, [1])
    toggle(0, 1)
    if shift is not None:
        body.append(shift.inverse(), [1])
    return body


def _direct_ryy_definition(
    angle: float | ParameterExpression, basis_gates: Sequence[str]
) -> QuantumCircuit | None:
    """Use CX conjugation and native quarter-turns to rotate about YY."""
    shift = _quarter_z_rotation(basis_gates)
    if shift is None:
        return None
    rotation = _native_xy_rotation(angle, basis_gates, about_x=False)
    phase_wires: tuple[int, ...] = (1,)
    if rotation is None:
        rotation = _native_xy_rotation(angle, basis_gates, about_x=True)
        if rotation is None:
            return None
        phase_wires = (0, 1)
    body = QuantumCircuit(2)
    inverse = shift.inverse()
    for wire in phase_wires:
        body.append(inverse, [wire])
    # CX conjugates control Y to Y⊗X and control X to X⊗X.
    body.cx(0, 1)
    body.append(rotation, [0])
    body.cx(0, 1)
    for wire in phase_wires:
        body.append(shift, [wire])
    return body


def _direct_rzx_with_cx(
    angle: float | ParameterExpression, basis_gates: Sequence[str]
) -> QuantumCircuit | None:
    """Rotate about ZX by conjugating a target RY with CX and phase gates."""
    if "cx" not in basis_gates:
        return None
    shift = _quarter_z_rotation(basis_gates)
    rotation = _native_xy_rotation(angle, basis_gates, about_x=False)
    # RZ's two nontrivial diagonal coefficients can round a subnormal
    # amplitude at each multiplication. Use a native phase quarter-turn.
    if shift is None or shift.name == "rz" or rotation is None:
        return None
    body = QuantumCircuit(2)
    body.append(shift, [1])
    # CX conjugates target Y to Z⊗Y, and S† Y S = X.
    body.cx(0, 1)
    body.append(rotation, [1])
    body.cx(0, 1)
    body.append(shift.inverse(), [1])
    return body


def _has_native_rotation_definition(operation: Gate) -> bool:
    """Keep authored replacements with phases or gates the native body lacks."""
    cached = operation._definition
    if cached is None:
        return True
    native = type(operation)(*operation.params).definition
    return bool(
        native is not None
        and cached.global_phase == native.global_phase
        and cached.data == native.data
    )


def _symbolic_rz_half_angle(angle: Any) -> ParameterExpression | None:
    if isinstance(angle, Parameter):
        return angle / 2
    if not isinstance(angle, ParameterExpression):
        return None
    attenuation = _parameter_binary_attenuation(angle)
    if attenuation is None:
        return None
    parameter, divisor = attenuation
    if divisor == -1:
        return parameter / -2
    if abs(divisor) != 2:
        return None
    # An inexact first halving rounds a subnormal midpoint to an even
    # quantum, so the second halving is exact and agrees with division by four.
    return parameter / (2 * divisor)


def _phase_gate_for_basis(
    angle: float | ParameterExpression, basis_gates: Sequence[str]
) -> Gate:
    if "p" in basis_gates:
        return PhaseGate(angle)
    if "u" in basis_gates:
        return UGate(0, 0, angle)
    return U3Gate(0, 0, angle)


def _append_symbolic_rz_on_phase_basis(
    body: QuantumCircuit,
    wire: int,
    half: ParameterExpression,
    basis_gates: Sequence[str],
) -> None:
    # Two phase gates keep both eigenphases symmetric even when an odd number
    # of subnormal quanta rounds during division by two. The explicit scalar
    # phase also avoids wrapping large values in the circuit header on binding.
    body.append(GlobalPhaseGate(-half), [])
    phase = _phase_gate_for_basis(half, basis_gates)
    body.append(phase, [wire])
    body.append(phase, [wire])


def _can_lower_exchange_to_crx(operation: Gate, basis_gates: Sequence[str]) -> bool:
    kind = type(operation)
    return (
        kind in (XXPlusYYGate, XXMinusYYGate)
        and {"crx", "cx"}.issubset(basis_gates)
        and (kind is XXPlusYYGate or "x" in basis_gates)
        and (
            finite_phase_angle(operation.params[1]) == 0.0
            or not {"p", "u", "u3"}.isdisjoint(basis_gates)
        )
    )


def _direct_pauli_pair_definition(
    operation: Gate, basis_gates: Sequence[str]
) -> QuantumCircuit | None:
    """Conjugate a single rotation by a native two-qubit gate."""
    kind = type(operation)
    if kind not in _PARAMETERIZED_PAIR_ROTATIONS:
        return None
    if not _has_native_rotation_definition(operation):
        return None
    angle = operation.params[0]
    half = None
    if kind is RZZGate and isinstance(angle, ParameterExpression):
        half = _symbolic_rz_half_angle(angle)
        if half is None:
            return None
    if kind in (XXPlusYYGate, XXMinusYYGate):
        if not _can_lower_exchange_to_crx(operation, basis_gates):
            return None
        open_control = kind is XXMinusYYGate
        beta = operation.params[1]
        body = QuantumCircuit(2)
        # CX maps the pair's parity onto the second wire. Keep the original
        # angle in a native CRX so its half-angle is rounded only once.
        body.cx(0, 1)
        if open_control:
            body.x(1)
        phase = None
        if finite_phase_angle(beta) != 0.0:
            # Within the odd sector, the computational basis orders the
            # target states oppositely to the order within the even sector.
            phase = _phase_gate_for_basis(beta if open_control else -beta, basis_gates)
            body.append(phase.inverse(), [0])
        body.append(CRXGate(angle, label=operation.label), [1, 0])
        if phase is not None:
            body.append(phase, [0])
        if open_control:
            body.x(1)
        body.cx(0, 1)
        return body
    entangler = "cz" if kind is RZXGate else "cx"
    axis = "rz" if kind is RZZGate else "rx"
    rotation_basis = {axis, "u", "u3"}
    if kind is RZZGate:
        rotation_basis.add("p")
    elif kind is RYYGate:
        rotation_basis.add("ry")
    if entangler not in basis_gates or rotation_basis.isdisjoint(basis_gates):
        if kind is RZXGate:
            return _direct_rzx_with_cx(angle, basis_gates)
        return None

    if kind is RYYGate:
        return _direct_ryy_definition(angle, basis_gates)
    body = QuantumCircuit(2)
    toggle = body.cz if entangler == "cz" else body.cx
    toggle(0, 1)
    if kind is RZZGate:
        if half is not None and "rz" not in basis_gates:
            _append_symbolic_rz_on_phase_basis(body, 1, half, basis_gates)
        else:
            body.rz(angle, 1)
    else:
        wire = 0 if kind is RXXGate else 1
        xy_rotation = _native_xy_rotation(angle, basis_gates, about_x=True)
        assert xy_rotation is not None
        body.append(xy_rotation, [wire])
    toggle(0, 1)
    return _normalize_basis_input(body, basis_gates=basis_gates)


def _parameterized_rotation_definition(
    operation: Gate,
    basis_gates: Sequence[str],
    *,
    controls: Sequence[ControlModifier] = (),
    inverse: bool = False,
    in_control_flow: bool = False,
) -> QuantumCircuit | None:
    """Keep symbolic gate angles separate until the caller binds them."""
    if not controls and not inverse:
        native = _native_open_rotation_definition(operation, basis_gates)
        if native is not None:
            return native
    use_rz = "rz" in basis_gates
    use_ry = use_rz and "ry" in basis_gates
    use_u = "u" in basis_gates or "u3" in basis_gates
    use_p = "p" in basis_gates
    controlled = bool(controls)
    if (
        not controlled
        and not inverse
        and operation.name in basis_gates
        and not _native_euler_needs_phase_split(operation)
    ):
        return None
    native_kind = type(operation)
    kind = _PARAMETERIZED_CONTROLLED_ROTATIONS.get(native_kind, native_kind)
    if kind is not native_kind:
        intrinsic_control = ControlModifier(
            operation.num_ctrl_qubits, operation.ctrl_state
        )
        controls = (intrinsic_control, *controls)
    target, ctrl_state = _control_pattern(controls)
    if target == 1:
        native = _native_controlled_rotation_definition(
            operation, ctrl_state, basis_gates, inverse=inverse
        )
        if native is not None:
            return native
    if _can_lower_diagonal_euler(target, basis_gates) and _is_diagonal_euler_rotation(
        operation
    ):
        return _diagonal_euler_definition(
            operation, target, ctrl_state, basis_gates, inverse=inverse
        )
    if (
        not target
        and not inverse
        and native_kind in (UGate, U2Gate, U3Gate)
        and use_p
        and "ry" in basis_gates
        and _has_native_rotation_definition(operation)
    ):
        theta, phi, lam = (
            [tau / 4, *operation.params] if native_kind is U2Gate else operation.params
        )
        body = QuantumCircuit(1)
        body.p(lam, 0)
        body.ry(theta, 0)
        body.p(phi, 0)
        return body
    if (
        not target
        and not inverse
        and native_kind is RGate
        and use_p
        and ("rx" in basis_gates or "ry" in basis_gates)
        and _has_native_rotation_definition(operation)
    ):
        theta, phi = operation.params
        body = QuantumCircuit(1)
        # Keep the azimuth separate from the fixed quarter turns so binding
        # a large angle cannot round away either basis change.
        body.p(-phi, 0)
        if "rx" in basis_gates:
            body.rx(theta, 0)
        else:
            body.p(tau / 4, 0)
            body.ry(theta, 0)
            body.p(-tau / 4, 0)
        body.p(phi, 0)
        return body
    if (
        target == 1
        and "cx" in basis_gates
        and (use_p or (not ctrl_state and (use_rz or use_u)))
    ):
        diagonal = None
        if kind in (PhaseGate, U1Gate):
            diagonal = _parameterized_two_control_phase_parity(
                operation.params[0], 2 | ctrl_state, inverse=inverse
            )
        elif kind is RZGate:
            half = _rotation_angle_divided(operation.params[0], -2 if inverse else 2)
            diagonal = _single_control_rz_definition(
                half, ctrl_state, use_rz=use_rz and not (use_p or use_u)
            )
        if diagonal is not None:
            return _normalize_basis_input(diagonal, basis_gates=basis_gates)
    if (
        not target
        and native_kind is RZGate
        and not use_rz
        and (use_p or use_u)
        and (half := _symbolic_rz_half_angle(operation.params[0])) is not None
        and _has_native_rotation_definition(operation)
    ):
        body = QuantumCircuit(1)
        _append_symbolic_rz_on_phase_basis(
            body, 0, -half if inverse else half, basis_gates
        )
        return body
    if not controls and native_kind in _PARAMETERIZED_PAIR_ROTATIONS:
        direct_pair = _direct_pauli_pair_definition(operation, basis_gates)
        if direct_pair is not None:
            return direct_pair.inverse() if inverse else direct_pair
    if not (use_rz or use_u):
        return None
    if native_kind in _PARAMETERIZED_PAIR_ROTATIONS:
        # The native pair definition uses separate one-qubit rotations, which
        # can be lowered without introducing offsets into unbound angles.
        definition = operation.definition
        if controls:
            definition = _apply_symbolic_modifiers(definition, controls, inverse)
        elif inverse:
            definition = definition.inverse()
        return _normalize_basis_input(
            definition, basis_gates=basis_gates, in_control_flow=in_control_flow
        )
    controlled = target > 0

    body = QuantumCircuit(target + 1)
    open_controls = [wire for wire in range(target) if not ctrl_state & (1 << wire)]
    for wire in open_controls:
        body.x(wire)

    def phase(angle: Any, wire: int, divisor: int = 1) -> None:
        scaled_angle = _rotation_angle_divided(angle, divisor)
        if use_rz:
            # Binding a circuit header wraps its phase using binary64 tau.
            # An explicit scalar retains the full phase of a large input.
            body.append(
                GlobalPhaseGate(_rotation_angle_divided(angle, 2 * divisor)), []
            )
            body.rz(scaled_angle, wire)
        else:
            body.u(0, scaled_angle, 0, wire)

    def plain_z(angle: Any, wire: int, divisor: int = 1) -> None:
        scaled_angle = _rotation_angle_divided(angle, divisor)
        if use_rz:
            body.rz(scaled_angle, wire)
        else:
            body.append(
                GlobalPhaseGate(_rotation_angle_divided(-angle, 2 * divisor)), []
            )
            body.u(0, scaled_angle, 0, wire)

    converted_mcx: dict[int, tuple[QuantumCircuit, QuantumCircuit]] = {}

    def controlled_rotation(
        rotation: Callable[[Any, int, int], Any],
        angle: Any,
        wire: int,
        divisor: int = 1,
    ) -> None:
        # Conjugating by X changes the sign of either an RY or RZ angle.
        # Combine the integer divisors before dividing the original angle.
        # Qiskit can rewrite nested divisions as floating multipliers and
        # discard those multipliers when binding a tiny numeric value.
        divisor *= 2
        if wire == 1:
            rotation(angle, wire, divisor)
            body.cx(0, wire)
            rotation(-angle, wire, divisor)
            body.cx(0, wire)
            return
        control_wires = list(range(wire))
        rotation(angle, wire, divisor)
        if use_ry:
            if wire not in converted_mcx:
                mcx = _mcx_for_ry_basis(wire)
                converted_mcx[wire] = mcx, mcx.inverse()
            mcx, uncompute = converted_mcx[wire]
            operands = [*control_wires, wire]
            body.compose(mcx, qubits=operands, inplace=True)
        else:
            body.mcx(control_wires, wire)
        rotation(-angle, wire, divisor)
        if use_ry:
            body.compose(uncompute, qubits=operands, inplace=True)
        else:
            body.mcx(control_wires, wire)

    def target_phase(angle: Any, wire: int = target) -> None:
        # A controlled phase is a controlled RZ plus a phase of half the
        # angle on the last control, conditioned on the remaining controls.
        divisor = 1
        for control_target in reversed(range(1, wire + 1)):
            controlled_rotation(plain_z, angle, control_target, divisor)
            divisor *= 2
        phase(angle, 0, divisor)

    def z_rotation(angle: Any) -> None:
        if controlled:
            controlled_rotation(plain_z, angle, target)
        else:
            plain_z(angle, target)

    def z_basis_change(angle: Any) -> None:
        if use_rz:
            body.rz(angle, target)
        else:
            phase(angle, target)

    def axis(angle: Any, *, about_y: bool = False) -> None:
        if use_ry:

            def plain_y(value: Any, wire: int, divisor: int) -> None:
                body.ry(_rotation_angle_divided(value, divisor), wire)

            # Conjugate with fixed Z rotations for an X axis without H.
            if not about_y:
                body.rz(tau / 4, target)
            if controlled:
                controlled_rotation(plain_y, angle, target)
            else:
                body.ry(angle, target)
            if not about_y:
                body.rz(-tau / 4, target)
        elif use_rz or controlled:
            if about_y:
                body.sdg(target)
            body.h(target)
            z_rotation(angle)
            body.h(target)
            if about_y:
                body.s(target)
        elif about_y:
            body.u(angle, 0, 0, target)
        else:
            body.u(angle, -tau / 4, tau / 4, target)

    if kind in (RXGate, RYGate):
        axis(operation.params[0], about_y=kind is RYGate)
    elif kind is RZGate:
        z_rotation(operation.params[0])
    elif kind in (PhaseGate, U1Gate):
        target_phase(operation.params[0])
    elif kind is RGate:
        theta, phi = operation.params
        # The unconditional changes of basis cancel on the inactive branch.
        z_basis_change(-phi)
        axis(theta)
        z_basis_change(phi)
    else:
        theta, phi, lam = (
            [tau / 4, *operation.params] if kind is U2Gate else operation.params[:3]
        )
        target_phase(lam)
        axis(theta, about_y=True)
        target_phase(phi)
        if native_kind is CUGate:
            target_phase(operation.params[3], target - 1)
    for wire in open_controls:
        body.x(wire)
    return body.inverse() if inverse else body


def _parameterized_rotation_parts(
    operation: Any,
) -> tuple[Gate, list[ControlModifier], bool] | None:
    """Read a rotation and modifiers that need angle-preserving synthesis."""
    if not isinstance(operation, AnnotatedOperation):
        if _needs_parameterized_rotation(operation) or _is_diagonal_euler_rotation(
            operation
        ):
            return operation, [], False
        return None
    parts = _symbolic_rotation_modifiers(operation)
    if parts is None:
        return None
    base, controls, inverse = parts
    if not isinstance(base, Gate):
        return None
    if type(base) is CUGate and all(
        finite_phase_angle(parameter) is not None for parameter in base.params
    ):
        return _bounded_rotation(base), controls, inverse
    if not _needs_parameterized_rotation(base):
        return None
    kind = type(base)
    if kind in _PARAMETERIZED_PAIR_ROTATIONS:
        # The SDK annotation uses the base's native matrix. Reconstruct its
        # standard definition when the caller supplied a cached replacement.
        base = kind(*base.params, label=base.label)
    return base, controls, inverse


def _native_rotation_square(
    operation: AnnotatedOperation, basis_gates: Sequence[str]
) -> QuantumCircuit | None:
    """Repeat a selected native rotation at its original angle."""
    parts = _annotation_power_parts(operation)
    if parts is None:
        return None
    base, powers, controls = parts
    if (
        type(base) not in _NATIVE_SINGLE_CONTROL_ROTATIONS
        or not _needs_parameterized_rotation(base)
        or len(powers) != 1
        or not isinstance(powers[0], PowerModifier)
        or powers[0].power not in (-2, 2)
        or len(controls) > 1
        or (controls and controls[0].num_ctrl_qubits != 1)
    ):
        return None
    if controls:
        native = _native_controlled_rotation_definition(
            base, controls[0].ctrl_state, basis_gates, inverse=powers[0].power < 0
        )
        if native is None:
            return None
    else:
        if (
            powers[0].power != -2
            or base.name not in basis_gates
            or not _has_native_rotation_definition(base)
        ):
            return None
        native = QuantumCircuit(1)
        native.append(base.inverse(), [0])
    # Squaring the selected unitary only needs two applications. Scaling
    # the angle ahead of binding can round differently or overflow.
    return native.compose(native)


def _symbolic_rotation_modifiers(
    operation: AnnotatedOperation,
) -> tuple[Instruction, list[ControlModifier], bool] | None:
    """Read inverse and control modifiers of a gate or authored instruction."""
    parts = _annotation_power_parts(operation)
    if parts is None:
        return None
    base, powers, controls = parts
    if (
        (not isinstance(base, Gate) and (type(base) is not Instruction or controls))
        or not all(isinstance(power, InverseModifier) for power in powers)
        or any(control.num_ctrl_qubits <= 0 for control in controls)
        or not (powers or controls)
    ):
        return None
    return base, controls, bool(len(powers) % 2)


def _parameterized_composite_parts(
    operation: AnnotatedOperation,
) -> tuple[QuantumCircuit, list[ControlModifier], bool] | None:
    """Find an authored symbolic definition that can be lowered gate by gate."""
    parts = _symbolic_rotation_modifiers(operation)
    if parts is None:
        return None
    base, controls, inverse = parts
    authored_instruction = type(base) is Instruction and not controls
    if (
        (type(base) is not Gate and not authored_instruction)
        or base.num_qubits == 0
        or not base.is_parameterized()
    ):
        return None
    definition = base.definition
    if (
        definition is None
        or definition.num_qubits != base.num_qubits
        or definition.num_clbits
        or not _definition_has_symbolic_rotation_or_phase(
            definition, include_instructions=authored_instruction
        )
    ):
        return None
    if authored_instruction:
        if not _has_unitary_instruction_definition(definition):
            return None
        return definition, controls, inverse
    if any(
        type(item.operation) is not GlobalPhaseGate
        and (
            item.operation.num_qubits == 0
            or not (
                is_standard_gate(item.operation)
                or type(item.operation) is Gate
                or _needs_parameterized_rotation(item.operation)
            )
        )
        for item in definition.data
    ):
        return None
    return definition, controls, inverse


def _has_unitary_instruction_definition(
    definition: QuantumCircuit, active: frozenset[int] = frozenset()
) -> bool:
    """Recognize a plain authored instruction with only unitary leaves."""
    if definition.num_clbits or id(definition) in active:
        return False
    active = active | {id(definition)}
    for item in definition.data:
        gate = item.operation
        if type(gate) in _UNCONDITIONAL_DEFINITIONS:
            child = gate.definition
            if (
                child is None
                or child.num_qubits != gate.num_qubits
                or not _has_unitary_instruction_definition(child, active)
            ):
                return False
        elif not isinstance(gate, Gate) or not (
            is_standard_gate(gate)
            or type(gate) is GlobalPhaseGate
            or _needs_parameterized_rotation(gate)
        ):
            return False
    return True


def _parameterized_composite_definition(
    operation: AnnotatedOperation,
    basis_gates: Sequence[str],
    *,
    in_control_flow: bool,
) -> QuantumCircuit | None:
    """Apply the modifiers to each gate before translating a symbolic definition."""
    parts = _parameterized_composite_parts(operation)
    if parts is None:
        return None
    definition, controls, inverse = parts
    # Only adding controls requires a basis that can express wired phases.
    if controls and {"rz", "u", "u3"}.isdisjoint(basis_gates):
        if "p" not in basis_gates or _control_pattern(controls)[0] != 1:
            return None
        if any(type(item.operation) is not GlobalPhaseGate for item in definition.data):
            if "cx" not in basis_gates or definition.num_qubits != 1:
                return None
            definition = _normalize_basis_input(
                definition, basis_gates=basis_gates, in_definition=True
            )
            return _controlled_symbolic_phase_z(definition, controls, inverse)
    body = _apply_symbolic_modifiers(definition, controls, inverse)
    return _normalize_basis_input(
        body, basis_gates=basis_gates, in_control_flow=in_control_flow
    )


def _controlled_symbolic_phase_z(
    definition: QuantumCircuit, controls: Sequence[ControlModifier], inverse: bool
) -> QuantumCircuit | None:
    """Keep an authored control phase inside a native CX parity decomposition."""
    phases = definition.copy_empty_like()
    z_count = 0
    for item in definition.data:
        gate = item.operation
        if type(gate) is GlobalPhaseGate:
            phases.append(item)
        elif type(gate) in (ZGate, type(ZGate())) and is_standard_gate(gate, "z"):
            z_count += 1
        else:
            return None
    if z_count != 1 or not phases.parameters:
        return None
    conditional_phase = _apply_symbolic_modifiers(phases, controls, inverse)
    _, state = _control_pattern(controls)
    quarter = tau / 4
    body = QuantumCircuit(2)
    body.p(quarter if state else -quarter, 0)
    body.p(quarter, 1)
    body.cx(0, 1)
    body.p(-quarter if state else quarter, 1)
    # The control is unchanged by the first CX, so its authored phase can
    # execute here without merging the symbolic angle with a fixed offset.
    body.compose(conditional_phase, inplace=True)
    body.cx(0, 1)
    return body


def _definition_has_symbolic_rotation_or_phase(
    definition: QuantumCircuit, *, include_instructions: bool = False
) -> bool:
    """Find an unbound rotation or explicit scalar phase in a definition tree."""
    containers = _UNCONDITIONAL_DEFINITIONS if include_instructions else (Gate,)
    pending = [definition]
    seen = set()
    while pending:
        body = pending.pop()
        if id(body) in seen:
            continue
        seen.add(id(body))
        for item in body.data:
            gate = item.operation
            if _needs_parameterized_rotation(gate) or (
                type(gate) is GlobalPhaseGate and gate.is_parameterized()
            ):
                return True
            if type(gate) in containers and gate.definition is not None:
                pending.append(gate.definition)
    return False


def _append_single_control_phase(
    circuit: QuantumCircuit, angle: float | ParameterExpression, state: int
) -> None:
    if state == 0:
        # Complement the phase with an explicit scalar. Synthesizing X
        # gates to open the control can swamp an otherwise tiny phase.
        circuit.append(GlobalPhaseGate(angle), [])
        angle = -angle
    circuit.p(angle, 0)


def _apply_symbolic_modifiers(
    definition: QuantumCircuit, controls: Sequence[ControlModifier], inverse: bool
) -> QuantumCircuit:
    """Distribute modifiers across a definition, including its scalar phase."""
    control_count, state = _control_pattern(controls)
    body = QuantumCircuit(definition.num_qubits + control_count)
    control_wires = list(range(control_count))
    open_controls = [wire for wire in control_wires if not state & (1 << wire)]
    modifiers: list[ControlModifier | InverseModifier] = list(controls)
    if inverse:
        modifiers.append(InverseModifier())

    def append_scalar(angle: Any) -> None:
        if inverse:
            angle = -angle
        if control_count == 0:
            body.append(GlobalPhaseGate(angle), [])
        elif control_count == 1:
            _append_single_control_phase(body, angle, state)
        else:
            for wire in open_controls:
                body.x(wire)
            body.mcp(angle, control_wires[:-1], control_wires[-1])
            for wire in open_controls:
                body.x(wire)

    phase = definition.global_phase
    if isinstance(phase, ParameterExpression) or phase:
        append_scalar(phase)
    items = reversed(definition.data) if inverse else iter(definition.data)
    for item in items:
        gate = item.operation
        if type(gate) is GlobalPhaseGate:
            append_scalar(gate.params[0])
        else:
            modified = AnnotatedOperation(gate, modifiers) if modifiers else gate
            wires = [
                definition.find_bit(wire).index + control_count for wire in item.qubits
            ]
            body.append(modified, [*control_wires, *wires])
    return body


def _bound_wide_phase_parity(
    operation: _DeferredControlledPhaseGate, basis_gates: Sequence[str]
) -> QuantumCircuit | None:
    """Keep small bound phases away from unrelated fixed rotations."""
    width = operation.num_qubits
    if not 3 <= width <= 6 or "cx" not in basis_gates:
        return None
    use_phase = not {"p", "u", "u3"}.isdisjoint(basis_gates)
    use_rz = not use_phase and "rz" in basis_gates
    if not (use_phase or use_rz):
        return None
    angle = fsum(operation._phase_terms())
    if not 0 < abs(angle) < 8 * ulp(1.0):
        return None
    # RZ parity also needs an unconditional phase of angle / 2**width.
    halvings = width if use_rz else width - 1
    if ldexp(ldexp(angle, -halvings), halvings) != angle:
        return None
    return operation._parity_definition((angle,), use_rz=use_rz)


def _deferred_controlled_phase_definition(
    operation: _DeferredControlledPhaseGate, basis_gates: Sequence[str]
) -> QuantumCircuit:
    """Lower native phase primitives while retaining their scalar terms."""
    if operation.is_parameterized():
        phase_basis = [gate for gate in ("p", "u", "u3") if gate in basis_gates]
        width = operation.num_qubits
        halved = operation._symbolic_two_halvings()
        if halved is not None:
            if width == 1 and phase_basis:
                return _translate_phase_primitives(
                    operation._control_definition((halved,)), phase_basis
                )
            if width == 2 and operation.ctrl_state == 3 and "cp" in basis_gates:
                return operation._control_definition((halved,))
        if phase_basis and (width == 1 or (width == 2 and "cx" in basis_gates)):
            half = operation._symbolic_doubled_attenuation()
            if half is not None:
                if width == 1:
                    native = operation._control_definition((half, half))
                else:
                    native = _two_control_phase_parity(
                        half, operation.ctrl_state, scalar_phases=(half, half)
                    )
                # Keep the first-stage angle in P or U. Rewriting these
                # primitives as RZ would require an additional halving.
                return _translate_phase_primitives(native, phase_basis)
        native = operation._symbolic_repetition_definition()
        attenuation = operation._symbolic_attenuation() if native is None else None
        if operation.num_qubits == 2 and {"p", "cx"}.issubset(basis_gates):
            if native is not None:
                repetitions = abs(operation.scale)
                angle = operation.params[0]
                if operation.scale < 0:
                    angle = -angle
                # For a doubled phase, use the original angle on the parity
                # gates instead of taking halves that can underflow.
                half = angle if repetitions == 2 else angle / 2
                return _two_control_phase_parity(
                    half, operation.ctrl_state, scalar_phases=(angle,) * repetitions
                )
            if attenuation is not None:
                angle, divisor = attenuation
                if divisor <= 1 << 61:
                    return _two_control_phase_parity(
                        angle / (2 * divisor),
                        operation.ctrl_state,
                        scalar_phases=(angle / divisor,),
                    )
        if native is None:
            if attenuation is None:
                return _definition_to_expand(operation)
            angle, divisor = attenuation
            native = operation._control_definition((angle / divisor,))
    elif (
        operation.num_qubits == 2
        and "cp" not in basis_gates
        and {"p", "rz", "u", "u3"}.intersection(basis_gates)
    ):
        native = QuantumCircuit(2)
        for term in operation._phase_terms():
            native.compose(
                _two_control_phase_parity(
                    term / 2, operation.ctrl_state, scalar_phases=(term,)
                ),
                inplace=True,
            )
    else:
        native = _bound_wide_phase_parity(operation, basis_gates)
        if native is None:
            native = _definition_to_expand(operation)
    return _translate_phase_primitives(native, basis_gates)


def _translate_phase_primitives(
    native: QuantumCircuit, basis_gates: Sequence[str]
) -> QuantumCircuit:
    """Translate diagonal phases while keeping explicit scalar terms."""
    body = native.copy_empty_like()
    for item in native.data:
        gate = item.operation
        angle = _rotation_angle_to_lower(gate)
        if angle is not None:
            expanded = _numeric_rotation_definition(gate, angle, basis_gates)
        elif type(gate) in (PhaseGate, CPhaseGate, MCPhaseGate):
            expanded = _parameterized_rotation_definition(gate, basis_gates)
        else:
            expanded = None
        if expanded is None:
            body.append(item)
        else:
            _inline_definition(body, expanded, list(item.qubits), [])
    return body


def _append_expanded(
    out: QuantumCircuit,
    operation: Any,
    qubits: list[Any],
    clbits: list[Any],
    *,
    basis_gates: Sequence[str],
    in_control_flow: bool,
    phase_terms: list[float] | None,
) -> None:
    """Append an operation after normalizing its definition and global barriers."""
    if isinstance(operation, Barrier) and not qubits and out.num_qubits:
        out.barrier(*out.qubits, label=operation.label)
        return
    axis = _axis_euler_kind(operation)
    numeric_euler_zyz = _can_lower_numeric_euler_to_zyz(operation, basis_gates)
    keeps_native_euler_sum = (
        _is_diagonal_euler_rotation(operation)
        and (
            operation.name in basis_gates
            or _can_lower_diagonal_euler(operation.num_qubits - 1, basis_gates)
        )
        and _numeric_diagonal_euler_phases(operation) is not None
    )
    if not keeps_native_euler_sum:
        operation = _bounded_rotation(operation)
    numeric_angle = _rotation_angle_to_lower(operation, basis_gates)
    definition = None
    if isinstance(operation, PauliEvolutionGate):
        z_evolution = _symbolic_z_evolution_parts(operation, basis_gates)
        if z_evolution is None:
            operation = _balance_qdrift(operation)
        else:
            exponent, wires = z_evolution
            definition = _symbolic_z_evolution_definition(
                operation, basis_gates, exponent, wires
            )
    elif type(operation) is _DeferredControlledPhaseGate:
        definition = _deferred_controlled_phase_definition(operation, basis_gates)
    else:
        stored = _custom_gate_unitary(operation, bare=False)
        if stored is not None:
            operation = stored
        elif axis is not None:
            definition = _axis_euler_definition(operation, axis, basis_gates)
        elif numeric_angle is not None:
            definition = _numeric_rotation_definition(
                operation, numeric_angle, basis_gates
            )
    rotation = (
        (operation, [], False)
        if numeric_euler_zyz
        else _parameterized_rotation_parts(operation)
    )
    if definition is None and rotation is not None:
        base_gate, rotation_controls, inverse = rotation
        definition = _parameterized_rotation_definition(
            base_gate,
            basis_gates,
            controls=rotation_controls,
            inverse=inverse,
            in_control_flow=in_control_flow,
        )
    elif isinstance(operation, AnnotatedOperation):
        definition = _scalar_evolution_inverse_definition(operation)
    if definition is None and isinstance(operation, ControlFlowOp):
        original_blocks = operation.blocks
        blocks = [
            _normalize_basis_input(block, basis_gates=basis_gates, in_control_flow=True)
            for block in original_blocks
        ]
        if any(
            previous is not current
            for previous, current in zip(original_blocks, blocks)
        ):
            label = operation.label
            operation = operation.replace_blocks(blocks)
            operation.label = label
    elif (
        definition is None
        and isinstance(operation, AnnotatedOperation)
        and (definition := _native_rotation_square(operation, basis_gates)) is None
        and (
            definition := _parameterized_composite_definition(
                operation, basis_gates, in_control_flow=in_control_flow
            )
        )
        is None
    ):
        scaled = _range_reduce_rotation_annotation(operation, respect_definition=True)
        ordered = _ordered_principal_powers(operation) if scaled is None else None
        if scaled is not None:
            operation = scaled
        elif ordered is None:
            base = _normalize_annotation_base(
                operation.base_op,
                annotation_base=_uses_sdk_annotation_matrix(operation),
            )
            if base is not operation.base_op:
                operation = AnnotatedOperation(base, operation.modifiers)
        else:
            base, powers, controls = ordered
            if (
                type(base) is PauliEvolutionGate
                and type(base).to_matrix is not Gate.to_matrix
            ):
                base = _dense_pauli_evolution(base)
            else:
                base = _normalize_annotation_base(base)
            matrix = AnnotatedOperation(base, powers).to_matrix()
            if base.num_qubits:
                powered: Gate = UnitaryGate(matrix)
            else:
                phase = matrix.data[0, 0]
                powered = GlobalPhaseGate(atan2(phase.imag, phase.real))
            operation = AnnotatedOperation(powered, controls) if controls else powered
        if isinstance(operation, AnnotatedOperation):
            definition = _scalar_control_definition(
                operation, basis_gates, in_control_flow=in_control_flow
            )
        if definition is None and in_control_flow:
            # Older Qiskit leaves unsupported instructions inside control-flow
            # blocks unless synthesis knows which definitions it must unroll.
            parts = _annotation_power_parts(operation)
            has_matrix_or_scalar_base = parts is not None and (
                isinstance(parts[0], UnitaryGate) or type(parts[0]) is GlobalPhaseGate
            )
            synthesized = _synthesize_scoped_operation(
                operation,
                basis_gates,
                use_universal_basis=(
                    ordered is not None
                    or scaled is not None
                    or has_matrix_or_scalar_base
                ),
            )
            if any(
                isinstance(item.operation, AnnotatedOperation)
                for item in synthesized.data
            ):
                raise TranspilerError("Unable to synthesize annotation")
            definition = _normalize_basis_input(
                synthesized, basis_gates=basis_gates, in_control_flow=True
            )
    elif (
        definition is None
        and rotation is None
        and axis is None
        and numeric_angle is None
        and _needs_operation_expansion(
            operation,
            basis_gates=basis_gates,
            in_control_flow=in_control_flow,
            global_phase=out.global_phase,
            collect_definition_phases=phase_terms is not None,
        )
    ):
        definition = _normalize_basis_input(
            _definition_to_expand(operation),
            basis_gates=basis_gates,
            in_definition=True,
            in_control_flow=in_control_flow,
            phase_terms=(
                phase_terms if _has_unconditional_definition(operation) else None
            ),
        )
    elif (
        definition is None
        and in_control_flow
        and operation.name not in basis_gates
        and _requires_scoped_synthesis(operation)
    ):
        definition = _synthesize_scoped_operation(operation, basis_gates)
        if len(definition.data) != 1 or definition.data[0].operation != operation:
            definition = _normalize_basis_input(
                definition, basis_gates=basis_gates, in_control_flow=True
            )
    if definition is None:
        out.append(operation, qubits, clbits)
        return
    phase = definition.global_phase
    current = out.global_phase
    if (
        in_control_flow and (isinstance(phase, ParameterExpression) or phase)
    ) or _loses_numeric_phase(phase, current):
        # A definition's phase must run at its call site in a block. In
        # particular, a preceding break or continue can skip that call.
        out.append(GlobalPhaseGate(phase), [])
        definition = definition.copy()
        definition.global_phase = 0.0
    elif _loses_numeric_phase(current, phase):
        out.append(GlobalPhaseGate(current), [])
        out.global_phase = 0.0
    if out.num_vars or out.num_stretches:
        # Custom instructions own their declarations. Inlining a definition
        # must preserve that isolation even when the caller uses its name.
        definition = _rename_shadowing_scope_identifiers(
            definition, (*out.iter_vars(), *out.iter_stretches())
        )
    _inline_definition(out, definition, qubits, clbits)


def _loses_numeric_phase(
    value: float | ParameterExpression, other: float | ParameterExpression
) -> bool:
    return isinstance(value, (int, float)) and bool(value) and other + value == other


def _definition_to_expand(operation: Any) -> QuantumCircuit:
    """The definition a namesake, or a gate holding one, is replaced by."""
    if type(operation) is _DeferredControlledPhaseGate and operation.is_parameterized():
        raise ValueError("bind the deferred controlled phase angle before compilation")
    if type(operation) is _DeferredScalarPhaseGate and operation.is_parameterized():
        attenuation = operation._symbolic_attenuation()
        terms: tuple[ParameterExpression, ...]
        if attenuation is not None:
            angle, divisor = attenuation
            terms = (angle / divisor,)
        elif (halved := operation._symbolic_two_halvings()) is not None:
            terms = (halved,)
        elif (half := operation._symbolic_doubled_attenuation()) is not None:
            terms = (half, half)
        else:
            raise ValueError("bind the deferred scalar phase angle before compilation")
        definition = QuantumCircuit()
        for term in terms:
            definition.append(GlobalPhaseGate(term), [])
        return definition
    if isinstance(operation, PauliEvolutionGate):
        if _is_identity_native_evolution(operation):
            return QuantumCircuit(operation.num_qubits)
        # Match Qiskit's high-level synthesis. The definition property can
        # still hold a circuit built before the public time or synthesis changed.
        evolution = operation.copy()
        definition = _range_reduced_evolution(evolution)
        if definition is None:
            definition = evolution.synthesis.synthesize(evolution)
    elif type(operation) is HamiltonianGate:
        definition = _range_reduced_hamiltonian_evolution(
            operation, respect_definition=True
        )
        if definition is None:
            definition = operation.definition
    else:
        definition = getattr(operation, "definition", None)
    if definition is None:
        raise ValueError(
            f"operation {operation.name!r} uses a name reserved by Qiskit and has "
            "no definition for basis translation. Supply a definition or rename it."
        )
    return definition


def _is_identity_native_evolution(operation: PauliEvolutionGate) -> bool:
    """Recognize identity evolution before stock synthesis reads its terms."""
    if (
        type(operation) is not PauliEvolutionGate
        or type(operation.synthesis) not in (MatrixExponential, SuzukiTrotter)
        or getattr(operation.synthesis, "_atomic_evolution", None) is not None
        or getattr(operation.synthesis, "atomic_evolution", None) is not None
    ):
        return False
    generator = operation.operator
    groups = generator if isinstance(generator, list) else [generator]
    if not any(len(group) for group in groups):
        return True
    if (
        type(operation.synthesis) is MatrixExponential
        and finite_phase_angle(operation.time) == 0.0
    ):
        coefficients = (complex(value) for group in groups for value in group.coeffs)
        return all(not value.imag and isfinite(value.real) for value in coefficients)
    return False


def _symbolic_z_evolution_parts(
    operation: PauliEvolutionGate, basis_gates: Sequence[str]
) -> tuple[ParameterExpression, tuple[int, ...]] | None:
    """Recognize a stock signed Z product whose eigenphases use the bare time."""
    if (
        type(operation) is not PauliEvolutionGate
        or not {"p", "u", "u3"}.intersection(basis_gates)
        or not isinstance(operation.time, Parameter)
    ):
        return None
    synthesis = operation.synthesis
    pauli = operation.operator
    if (
        type(synthesis) is not LieTrotter
        or synthesis.reps != 1
        or synthesis.insert_barriers
        or synthesis._wrap
        or synthesis._cx_structure not in ("chain", "fountain")
        or synthesis.atomic_evolution is not None
        or getattr(synthesis, "_atomic_evolution", None) is not None
        or type(pauli) is not SparsePauliOp
        or len(pauli) != 1
        or pauli.paulis.phase[0] != 0
        or pauli.paulis.x[0].any()
        or pauli.coeffs[0] not in (-1, 1)
    ):
        return None
    wires = tuple(wire for wire, has_z in enumerate(pauli.paulis.z[0]) if has_z)
    if not wires or (len(wires) > 1 and "cx" not in basis_gates):
        return None
    cached = operation._definition
    if cached is not None and cached != synthesis.synthesize(operation):
        return None
    exponent = operation.time if pauli.coeffs[0] == 1 else -operation.time
    return exponent, wires


def _symbolic_z_evolution_definition(
    operation: PauliEvolutionGate,
    basis_gates: Sequence[str],
    exponent: ParameterExpression,
    wires: tuple[int, ...],
) -> QuantumCircuit:
    """Compute Z parity, apply the two eigenphases, and uncompute parity."""
    body = QuantumCircuit(operation.num_qubits)
    targets = (
        wires[:-1]
        if operation.synthesis._cx_structure == "chain"
        else (wires[0],) * (len(wires) - 1)
    )
    parity = tuple(zip(wires[1:], targets, strict=True))
    for control, target in reversed(parity):
        body.cx(control, target)
    _append_symbolic_rz_on_phase_basis(body, wires[0], exponent, basis_gates)
    for control, target in parity:
        body.cx(control, target)
    return body


def _diagonal_hamiltonian_spectrum(
    operation: HamiltonianGate,
    *,
    respect_definition: bool = False,
    large_only: bool = True,
) -> tuple[float, tuple[float, ...]] | None:
    """Read finite eigenvalues for scalar, large or explicitly powered evolution."""
    import numpy as np

    time = finite_phase_angle(operation.params[1])
    if time is None:
        return None
    matrix = operation.params[0]
    size = 1 << operation.num_qubits
    if not isinstance(matrix, np.ndarray) or matrix.shape != (size, size):
        return None
    diagonal = matrix.diagonal()
    if (
        np.any(diagonal.imag)
        or not np.all(np.isfinite(diagonal.real))
        or (
            large_only
            and not np.all(diagonal == diagonal[0])
            and abs(time) * float(np.max(np.abs(diagonal.real))) < _LARGE_DENSE_ANGLE
        )
        or np.count_nonzero(matrix) != np.count_nonzero(diagonal)
    ):
        return None
    if respect_definition and not _matches_native_diagonal_definition(
        operation, diagonal, time
    ):
        return None
    return time, tuple(map(float, diagonal.real))


def _matches_native_diagonal_definition(
    operation: HamiltonianGate, diagonal: Any, time: float
) -> bool:
    """Recognize the SDK's cached diagonal exponential without rebuilding it."""
    import numpy as np

    definition = operation._definition
    if definition is None:
        return True
    if definition.global_phase or len(definition.data) != 1:
        return False
    (item,) = definition.data
    if type(item.operation) is not UnitaryGate or item.qubits != tuple(
        definition.qubits
    ):
        return False
    matrix = item.operation.params[0]
    if (
        not isinstance(matrix, np.ndarray)
        or matrix.shape != (diagonal.size, diagonal.size)
        or np.count_nonzero(matrix) != diagonal.size
    ):
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.exp(-1j * diagonal * time)
    return bool(np.array_equal(matrix.diagonal(), rounded))


def _range_reduced_diagonal_evolution(
    operation: HamiltonianGate, *, respect_definition: bool = False, power: int = 1
) -> QuantumCircuit | None:
    """Exponentiate diagonal entries without rounding their large products."""
    spectrum = _diagonal_hamiltonian_spectrum(
        operation, respect_definition=respect_definition, large_only=power == 1
    )
    if spectrum is None:
        return None
    time, eigenvalues = spectrum
    duration = Fraction(time) * power
    first = eigenvalues[0]
    if all(value == first for value in eigenvalues):
        # Keeping this scalar explicit also preserves it under an annotation.
        circuit = QuantumCircuit(operation.num_qubits)
        with _decimal_exponential_angles(duration * Fraction(first), ()) as (
            phase,
            _,
            _,
        ):
            if phase:
                circuit.append(GlobalPhaseGate(phase), [])
        return circuit

    vector = tuple(duration * Fraction(value) for value in eigenvalues)
    with _decimal_exponential_angles(Fraction(), vector) as (_, angles, turn):
        reduced = [float(-angle.remainder_near(turn)) for angle in angles]
    return DiagonalGate(
        [complex(cos(angle), sin(angle)) for angle in reduced]
    ).definition


_HamiltonianPairs: TypeAlias = dict[
    tuple[int, int], tuple[Fraction, tuple[Fraction, ...]]
]


def _paired_hamiltonian_angles(
    operation: HamiltonianGate,
    *,
    respect_definition: bool = False,
    power: int = 1,
    large_only: bool = True,
) -> tuple[dict[int, Fraction], _HamiltonianPairs] | None:
    """Read exact angles for independent pairs and isolated basis states."""
    import numpy as np

    if respect_definition and operation._definition is not None:
        return None
    time = finite_phase_angle(operation.params[1])
    matrix = operation.params[0]
    size = 1 << operation.num_qubits
    if (
        time is None
        or (large_only and power == 1 and not time)
        or not isinstance(matrix, np.ndarray)
        or matrix.shape != (size, size)
    ):
        return None
    diagonal = matrix.diagonal()
    off_diagonal_counts = np.count_nonzero(matrix, axis=1) - (diagonal != 0)
    if (
        not np.any(off_diagonal_counts)
        or np.any(off_diagonal_counts > 1)
        or not np.all(np.isfinite(matrix))
        or not np.array_equal(matrix, matrix.conj().T)
    ):
        return None
    duration = Fraction(time) * power
    singletons = {
        basis: Fraction(float(value)) * duration
        for basis, value in enumerate(diagonal.real)
    }
    peak = Fraction()
    pairs: _HamiltonianPairs = {}
    rows, columns = np.nonzero(matrix)
    for left, right in zip(map(int, rows), map(int, columns), strict=True):
        if left >= right:
            continue
        first, second = singletons.pop(left), singletons.pop(right)
        upper = complex(matrix[left, right])
        scalar = (first + second) / 2
        vector = (
            Fraction(upper.real) * duration,
            -Fraction(upper.imag) * duration,
            (first - second) / 2,
        )
        pairs[left, right] = (scalar, vector)
        peak = max(peak, abs(scalar), *map(abs, vector))
    singleton_peak = max(map(abs, singletons.values()), default=Fraction())
    if large_only and power == 1 and max(peak, singleton_peak) < _LARGE_DENSE_ANGLE:
        return None
    return singletons, pairs


def _range_reduced_hamiltonian_evolution(
    operation: HamiltonianGate, *, respect_definition: bool = False, power: int = 1
) -> QuantumCircuit | None:
    """Reduce matrix evolutions with known diagonal or independent pair structure."""
    diagonal = _range_reduced_diagonal_evolution(
        operation, respect_definition=respect_definition, power=power
    )
    if diagonal is not None:
        return diagonal
    angles = _paired_hamiltonian_angles(
        operation, respect_definition=respect_definition, power=power
    )
    if angles is None:
        return None
    singletons, pairs = angles
    if operation.num_qubits == 1:
        scalar, vector = pairs[0, 1]
        return _local_exponential(1, scalar, {0: vector} if any(vector) else {})
    return _paired_hamiltonian_circuit(operation.num_qubits, singletons, pairs)


def _scalar_evolution_inverse_definition(
    operation: AnnotatedOperation,
) -> QuantumCircuit | None:
    """Keep an inverse scalar evolution's exact phase out of SDK folding."""
    parts = _symbolic_rotation_modifiers(operation)
    if parts is None:
        return None
    base, controls, inverse = parts
    if controls:
        return None
    if type(base) is HamiltonianGate:
        spectrum = _diagonal_hamiltonian_spectrum(base, large_only=False)
        if spectrum is None:
            return None
        time, values = spectrum
        first = values[0]
        if any(value != first for value in values):
            return None
        scalar = Fraction(time) * Fraction(first)
    elif type(base) is PauliEvolutionGate:
        if type(base).to_matrix is Gate.to_matrix and base._definition is not None:
            return None
        angles = _local_exponential_angles(base)
        if angles is None or angles[1]:
            return None
        scalar = angles[0]
    else:
        return None
    return _local_exponential(base.num_qubits, -scalar if inverse else scalar, {})


def _paired_hamiltonian_circuit(
    width: int,
    singletons: Mapping[int, Fraction],
    pairs: _HamiltonianPairs,
    *,
    powers: Sequence[Fraction] = (),
    amplification: Fraction = Fraction(1),
) -> QuantumCircuit:
    """Build a unitary from independent one- and two-dimensional subspaces."""
    import numpy as np

    circuit = QuantumCircuit(width)
    dimension = 1 << width
    unitary = np.zeros((dimension, dimension), dtype=complex)
    if powers and singletons:
        phases = _principal_rotation_phases(
            tuple(-scalar for scalar in singletons.values()), powers, amplification
        )
        for basis, reduced in zip(singletons, phases, strict=True):
            phase = float(reduced)
            unitary[basis, basis] = complex(cos(phase), sin(phase))
    else:
        for basis, scalar in singletons.items():
            with _decimal_exponential_angles(scalar, ()) as (phase, _, _):
                unitary[basis, basis] = complex(cos(phase), sin(phase))
    for pair, (scalar, vector) in pairs.items():
        unitary[np.ix_(pair, pair)] = _pauli_axis_matrix(
            vector, scalar, powers=powers, amplification=amplification
        )
    circuit.unitary(unitary, circuit.qubits)
    return circuit


def _range_reduced_evolution(
    operation: PauliEvolutionGate, *, power: int = 1
) -> QuantumCircuit | None:
    """Return a stable large-angle expansion when one is supported."""
    angles = _local_exponential_angles(operation, power=power)
    if angles is not None:
        return _local_exponential(operation.num_qubits, *angles)
    scale = _pauli_formula_scale(operation) if power == 1 else None
    if scale is not None:
        return _range_reduce_pauli_formula(operation, scale)
    # Dense synthesis needs the exact products of time and coefficients even
    # for commuting terms. Rounding those angles before reduction can change
    # the unitary while all the products are still finite.
    plan = _pauli_exponential_plan(operation, power=power)
    if isinstance(plan, _PauliSymmetrySectors):
        return _pauli_symmetry_exponential(operation.num_qubits, plan)
    if isinstance(plan, _CommutingProjectorProduct):
        return _projector_product_exponential(operation.num_qubits, plan)
    if plan is not None:
        scalar, product = plan
        return _pauli_component_exponential(operation.num_qubits, scalar, *product)
    return None


def _pauli_formula_scale(operation: PauliEvolutionGate) -> int | None:
    """Find a binary downscale for a built-in product formula with large atoms."""
    synthesis = operation.synthesis
    if (
        type(operation) is not PauliEvolutionGate
        or type(synthesis) not in (LieTrotter, SuzukiTrotter)
        or getattr(synthesis, "atomic_evolution", None) is not None
    ):
        return None
    reps = synthesis.reps
    time = finite_phase_angle(operation.time)
    if time is None or reps < 1:
        return None
    operator = operation.operator
    groups = operator if isinstance(operator, list) else [operator]
    try:
        peak = max(
            (abs(complex(coeff).real) for group in groups for coeff in group.coeffs),
            default=0.0,
        )
    except (TypeError, ValueError, OverflowError):
        return None
    if not isfinite(peak) or abs(time) / reps * peak < tau:
        return None
    # Bound the coefficient × time × 2 intermediate in Qiskit's expansion.
    exponent = frexp(time)[1] + frexp(peak)[1] + 1
    return max(0, exponent - float_info.max_exp)


def _local_exponential_angles(
    evolution: PauliEvolutionGate, *, power: int = 1
) -> tuple[Fraction, dict[int, tuple[Fraction, ...]]] | None:
    """Return time-scaled coefficients when the generator separates by qubit."""
    if (
        type(evolution) is not PauliEvolutionGate
        or type(evolution.synthesis) is not MatrixExponential
    ):
        return None
    time = finite_phase_angle(evolution.time)
    if time is None:
        return None
    generator = evolution.operator
    groups = generator if isinstance(generator, list) else [generator]
    scalar = Fraction()
    largest_term = Fraction()
    sites: dict[int, dict[str, Fraction]] = {}
    for group in groups:
        for label, qubits, coeff in group.to_sparse_list():
            try:
                coefficient = complex(coeff)
            except (TypeError, ValueError, OverflowError):
                return None
            if coefficient.imag or not isfinite(coefficient.real):
                return None
            if not coefficient.real:
                continue
            value = Fraction(coefficient.real)
            largest_term = max(largest_term, abs(value))
            if label in ("", "I"):
                scalar += value
                continue
            if len(qubits) != 1:
                return None
            if label in _PAULI_PROJECTORS:
                label, sign = _PAULI_PROJECTORS[label]
                scalar += value / 2
                value *= Fraction(sign, 2)
            elif label not in ("X", "Y", "Z"):
                return None
            axes = sites.setdefault(qubits[0], {})
            axes[label] = axes.get(label, Fraction()) + value

    duration = Fraction(time) * power
    scalar *= duration
    vectors = {
        qubit: tuple(axes.get(axis, Fraction()) * duration for axis in "XYZ")
        for qubit, axes in sites.items()
        if duration and any(axes.values())
    }
    largest_axis = max(
        (abs(angle) for vector in vectors.values() for angle in vector),
        default=Fraction(),
    )
    # Retain native synthesis at ordinary angles when the SDK has its matrix method.
    if (
        power == 1
        and vectors
        and max(abs(duration) * largest_term, abs(scalar), largest_axis)
        < _LARGE_DENSE_ANGLE
        and all(hasattr(group, "to_matrix") for group in groups)
    ):
        return None
    return scalar, vectors


@cache
def _decimal_full_turn(precision: int) -> Decimal:
    """Compute 2π with guard digits for reducing large Decimal angles."""
    with localcontext(_decimal_work_context(precision + 8)):

        def arctangent(inverse: int) -> Decimal:
            term = Decimal(1) / inverse
            ratio = -(term**2)
            partial = term
            denominator = 3
            while True:
                term *= ratio
                updated = partial + term / denominator
                if updated == partial:
                    return partial
                partial = updated
                denominator += 2

        # Machin's identity: π = 16 atan(1/5) − 4 atan(1/239).
        return 32 * arctangent(5) - 8 * arctangent(239)


@contextmanager
def _decimal_exponential_angles(
    scalar: Fraction, vector: tuple[Fraction, ...], *, precision: int | None = None
) -> Iterator[tuple[float, tuple[Decimal, ...], Decimal]]:
    """Supply the phase, coefficients and turn in a high-precision context."""
    # In a large-angle exponential, even the rounding of sqrt(x²+y²+z²)
    # before range reduction would change the answer. Retain extra decimal
    # digits beyond the integer part and round only the reduced angles.
    if precision is None:
        peak = max(map(abs, (scalar, *vector)))
        digits = len(str(peak.numerator)) - len(str(peak.denominator))
        precision = ((max(64, digits + 48) + 31) // 32) * 32
    turn = _decimal_full_turn(precision)
    with localcontext(_decimal_work_context(precision)):
        phase = -Decimal(scalar.numerator) / Decimal(scalar.denominator)
        axes = tuple(Decimal(value.numerator) / value.denominator for value in vector)
        yield float(phase.remainder_near(turn)), axes, turn


def _local_exponential(
    width: int, scalar: Fraction, vectors: Mapping[int, tuple[Fraction, ...]]
) -> QuantumCircuit:
    """Exponentiate each independent one-qubit generator in closed form."""
    body = QuantumCircuit(width)
    if scalar:
        with _decimal_exponential_angles(scalar, ()) as (phase, _, _):
            if phase:
                body.append(GlobalPhaseGate(phase), [])
    for target, vector in vectors.items():
        body.unitary(_pauli_axis_matrix(vector), [target])
    return body


def _pauli_axis_matrix(
    vector: tuple[Fraction, ...],
    scalar: Fraction = Fraction(),
    *,
    powers: Sequence[Fraction] = (),
    amplification: Fraction = Fraction(1),
) -> tuple[tuple[complex, complex], tuple[complex, complex]]:
    """Exponentiate a two-level generator, applying any subsequent powers."""
    precision = None
    if powers:
        peak = max(Fraction(8), abs(scalar) + sum(map(abs, vector))) * amplification
        precision = _principal_phase_precision(peak)
    with _decimal_exponential_angles(scalar, vector, precision=precision) as (
        phase,
        axes,
        turn,
    ):
        radius = sum((value**2 for value in axes), Decimal()).sqrt()
        if powers:
            positive, negative = _principal_rotation_phases(
                (-scalar - Fraction(radius), -scalar + Fraction(radius)),
                powers,
                amplification,
            )
            phase = float((positive + negative) / 2)
            angle = float((negative - positive) / 2)
        else:
            angle = float(radius.remainder_near(turn))
        factor = complex(cos(phase), sin(phase))
        if not radius:
            return ((factor, 0j), (0j, factor))
        sine = sin(angle)
        x, y, z = (sine * float(value / radius) for value in axes)
        # The SU(2) entries use sin(angle) times the unit rotation axis.
        a, b = complex(cos(angle), -z), complex(-y, -x)
        return (
            (factor * a, factor * b),
            (-factor * b.conjugate(), factor * a.conjugate()),
        )


_PauliWord: TypeAlias = tuple[str, tuple[int, ...]]
_PauliProduct: TypeAlias = tuple[
    tuple[Pauli, ...], tuple[Fraction, ...], list[list[int]]
]


@dataclass(frozen=True)
class _PauliSymmetrySectors:
    wire: int
    basis: QuantumCircuit
    scalar: Fraction
    relative_scalar: Fraction
    positive: _PauliProduct
    negative: _PauliProduct


@dataclass(frozen=True)
class _CommutingProjectorProduct:
    scalar: Fraction
    terms: dict[_PauliWord, Fraction]
    pauli: _PauliProduct | _PauliSymmetrySectors | None = None


def _pauli_exponential_plan(
    evolution: PauliEvolutionGate, *, power: int = 1, large_only: bool = True
) -> (
    tuple[Fraction, _PauliProduct]
    | _PauliSymmetrySectors
    | _CommutingProjectorProduct
    | None
):
    """Find an exact product, optionally conditioned on a conserved Pauli."""
    if (
        type(evolution) is not PauliEvolutionGate
        or type(evolution.synthesis) is not MatrixExponential
    ):
        return None
    time = finite_phase_angle(evolution.time)
    if time is None:
        return None
    generator = evolution.operator
    groups = generator if isinstance(generator, list) else [generator]
    duration = Fraction(time) * power
    scalar = Fraction()
    largest = Fraction()
    terms: dict[_PauliWord, Fraction] = {}
    for group in groups:
        for label, indices, coeff in group.to_sparse_list():
            try:
                coefficient = complex(coeff)
            except (TypeError, ValueError, OverflowError):
                return None
            if coefficient.imag or not isfinite(coefficient.real):
                return None
            if not coefficient.real:
                continue
            angle = duration * Fraction(coefficient.real)
            largest = max(largest, abs(angle))
            if label in ("", "I"):
                scalar += angle
            elif set(label) <= {"X", "Y", "Z", *_PAULI_PROJECTORS}:
                word = (label, tuple(indices))
                terms[word] = terms.get(word, Fraction()) + angle
            else:
                return None
    active = {word: angle for word, angle in terms.items() if angle}
    total_peak = max(map(abs, active.values()), default=Fraction())
    if (
        large_only
        and power == 1
        and max(largest, abs(scalar), total_peak) < _LARGE_DENSE_ANGLE
        and all(hasattr(group, "to_matrix") for group in groups)
    ):
        return None
    width = evolution.num_qubits
    if any(not _PAULI_PROJECTORS.keys().isdisjoint(label) for label, _ in active):
        projector_product = _commuting_projector_product(width, scalar, active)
        if projector_product is not None:
            return projector_product
        projector_sectors = _pauli_symmetry_sectors(width, scalar, active)
        if projector_sectors is not None:
            return projector_sectors
        expanded = _expand_single_projector_terms(scalar, active)
        if expanded is None:
            return None
        scalar, active = expanded
    product = _pauli_product(width, active)
    if product is not None:
        return scalar, product
    return _pauli_symmetry_sectors(width, scalar, active)


def _expand_single_projector_terms(
    scalar: Fraction, terms: Mapping[_PauliWord, Fraction]
) -> tuple[Fraction, dict[_PauliWord, Fraction]] | None:
    """Use the exact two-term Pauli expansion of one projector per word."""
    expanded: dict[_PauliWord, Fraction] = {}
    for word, angle in terms.items():
        label, indices = word
        projectors = [
            position
            for position, symbol in enumerate(label)
            if symbol in _PAULI_PROJECTORS
        ]
        if not projectors:
            expanded[word] = expanded.get(word, Fraction()) + angle
            continue
        if len(projectors) != 1:
            return None
        (position,) = projectors
        axis, sign = _PAULI_PROJECTORS[label[position]]
        before, after = label[:position], label[position + 1 :]
        half = angle / 2
        if before or after:
            identity_word = (
                before + after,
                indices[:position] + indices[position + 1 :],
            )
            expanded[identity_word] = expanded.get(identity_word, Fraction()) + half
        else:
            scalar += half
        pauli_word = (before + axis + after, indices)
        expanded[pauli_word] = expanded.get(pauli_word, Fraction()) + sign * half
    return scalar, {word: angle for word, angle in expanded.items() if angle}


def _commuting_projector_product(
    width: int, scalar: Fraction, active: dict[_PauliWord, Fraction]
) -> _CommutingProjectorProduct | None:
    """Separate commuting projector terms from a solvable pure Pauli sum."""
    axes: dict[int, str] = {}
    shared_axes = True
    for label, indices in active:
        for symbol, wire in zip(label, indices, strict=True):
            axis, _ = _PAULI_PROJECTORS.get(symbol, (symbol, 1))
            shared_axes &= axes.setdefault(wire, axis) == axis
    if shared_axes:
        return _CommutingProjectorProduct(scalar, active)

    projector_terms: dict[_PauliWord, Fraction] = {}
    pauli_terms: dict[_PauliWord, Fraction] = {}
    for word, angle in active.items():
        target = (
            pauli_terms
            if _PAULI_PROJECTORS.keys().isdisjoint(word[0])
            else projector_terms
        )
        target[word] = angle
    supports = [
        dict(zip(indices, label, strict=True))
        for label, indices in (*projector_terms, *pauli_terms)
    ]
    if any(
        not _commutes_on_projector_support(supports[first], supports[second])
        for first in range(len(projector_terms))
        for second in range(first + 1, len(supports))
    ):
        return None
    companion: _PauliProduct | _PauliSymmetrySectors | None = _pauli_product(
        width, pauli_terms
    )
    if companion is None:
        companion = _pauli_symmetry_sectors(width, Fraction(), pauli_terms)
        if companion is None:
            return None
    return _CommutingProjectorProduct(scalar, projector_terms, companion)


def _commutes_on_projector_support(
    first: Mapping[int, str], second: Mapping[int, str]
) -> bool:
    """Prove commutation by shared projector axes and Pauli parity."""
    odd = False
    for wire in first.keys() & second.keys():
        left, right = first[wire], second[wire]
        left_axis, _ = _PAULI_PROJECTORS.get(left, (left, 1))
        right_axis, _ = _PAULI_PROJECTORS.get(right, (right, 1))
        if left_axis != right_axis:
            if left in _PAULI_PROJECTORS or right in _PAULI_PROJECTORS:
                return False
            odd = not odd
    return not odd


def _projector_product_exponential(
    width: int, plan: _CommutingProjectorProduct
) -> QuantumCircuit:
    """Compose the projector rotations and any associated Pauli exponential."""
    circuit = QuantumCircuit(width)
    with _decimal_exponential_angles(plan.scalar, tuple(plan.terms.values())) as (
        phase,
        angles,
        turn,
    ):
        if phase:
            circuit.append(GlobalPhaseGate(phase), [])
        for (label, indices), angle in zip(plan.terms, angles, strict=True):
            size = len(indices)
            observable = SparseObservable.from_sparse_list(
                [(label, list(range(size)), 1.0)], size
            )
            circuit.append(
                PauliEvolutionGate(observable, float(angle.remainder_near(turn))),
                indices,
            )
    if isinstance(plan.pauli, _PauliSymmetrySectors):
        circuit.compose(_pauli_symmetry_exponential(width, plan.pauli), inplace=True)
    elif plan.pauli is not None:
        circuit.compose(
            _pauli_component_exponential(width, Fraction(), *plan.pauli), inplace=True
        )
    return circuit


def _projector_exponential_with_controls(
    width: int,
    scalar: Fraction,
    terms: dict[_PauliWord, Fraction],
    controls: Sequence[ControlModifier],
    *,
    companion: _PauliProduct | None = None,
) -> QuantumCircuit:
    """Restrict each sparse rotation to the joint control state."""
    if not controls:
        return _projector_product_exponential(
            width, _CommutingProjectorProduct(scalar, terms, companion)
        )
    # Qiskit can miscompile controls attached to the composed circuit.
    # Outer modifiers prepend wires, including for open controls.
    control_label = "".join(
        str((modifier.ctrl_state >> bit) & 1)
        for modifier in reversed(controls)
        for bit in range(modifier.num_ctrl_qubits)
    )
    num_controls = len(control_label)
    control_wires = tuple(range(num_controls))
    controlled = {
        (
            control_label + label,
            control_wires + tuple(wire + num_controls for wire in wires),
        ): angle
        for (label, wires), angle in terms.items()
    }
    if scalar:
        controlled[(control_label, control_wires)] = scalar
    circuit = _projector_product_exponential(
        width + num_controls, _CommutingProjectorProduct(Fraction(), controlled)
    )
    if companion is not None:
        projector = SparseObservable.from_list([(control_label[::-1], 1.0)])
        circuit.compose(
            _pauli_component_exponential(
                width, Fraction(), *companion, control_projector=projector
            ),
            inplace=True,
        )
    return circuit


def _pauli_product(
    width: int, angles: Mapping[_PauliWord, Fraction]
) -> _PauliProduct | None:
    """Group Pauli words into mutually commuting anticommuting components."""
    active = sorted(
        ((word, angle) for word, angle in angles.items() if angle),
        key=lambda term: abs(term[1]),
        reverse=True,
    )
    if not active:
        return (), (), []
    paulis = SparsePauliOp.from_sparse_list(
        [(label, list(indices), 1.0) for (label, indices), _ in active], width
    ).paulis
    components = _pauli_component_partition(paulis)
    if isinstance(components, tuple):
        return None
    return tuple(paulis), tuple(angle for _, angle in active), components


def _pauli_component_partition(
    paulis: PauliList,
) -> list[list[int]] | tuple[int, int, int]:
    """Return anticommuting cliques, or an induced three-word path."""
    components: list[list[int]] = []
    membership: list[int] = []
    for index, pauli in enumerate(paulis):
        neighbors = [
            previous
            for previous, anticommutes in enumerate(paulis[:index].anticommutes(pauli))
            if anticommutes
        ]
        # Each part of the processed graph is a clique. A new word must join
        # all of exactly one part, or start a singleton with no edges.
        if neighbors:
            first = neighbors[0]
            group = membership[first]
            other = next(
                (neighbor for neighbor in neighbors if membership[neighbor] != group),
                None,
            )
            if other is not None:
                return first, index, other
            if len(neighbors) != len(components[group]):
                missing = next(
                    member for member in components[group] if member not in neighbors
                )
                return index, first, missing
        else:
            group = len(components)
            components.append([])
        components[group].append(index)
        membership.append(group)
    return components


def _pauli_symmetry_sectors(
    width: int, scalar: Fraction, angles: Mapping[_PauliWord, Fraction]
) -> _PauliSymmetrySectors | None:
    axes: dict[int, set[str]] = {}
    projector_wires: set[int] = set()
    for label, indices in angles:
        for symbol, index in zip(label, indices, strict=True):
            axis = symbol
            if symbol in _PAULI_PROJECTORS:
                axis, _ = _PAULI_PROJECTORS[symbol]
                projector_wires.add(index)
            axes.setdefault(index, set()).add(axis)
    for wire, on_wire in sorted(axes.items()):
        if len(on_wire) != 1 or (projector_wires and projector_wires != {wire}):
            continue
        # Restriction to the shared eigenbasis fixes both Pauli eigenvalues
        # and projector values. All projector factors must disappear so the
        # restricted sectors can use the pure Pauli solver.
        basis = _pauli_symmetry_basis(width, wire, {wire: next(iter(on_wire))})
        sectors = _pauli_sectors_in_basis(basis, wire, scalar, angles)
        if sectors is not None:
            return sectors
    if projector_wires:
        return None
    return _pauli_multiwire_sectors(width, scalar, angles)


def _pauli_multiwire_sectors(
    width: int, scalar: Fraction, angles: Mapping[_PauliWord, Fraction]
) -> _PauliSymmetrySectors | None:
    """Find a conserved product that coalesces distinct words in both sectors."""
    paulis = SparsePauliOp.from_sparse_list(
        [(label, list(indices), 1.0) for label, indices in angles], width
    ).paulis
    witness = _pauli_component_partition(paulis)
    if isinstance(witness, list):
        return None
    tested: set[str] = set()
    # The three-word path prevents a product of commuting cliques. At least
    # one of its words must coalesce with another term in a solved sector.
    # Unlike an isolated word, none can itself be a conserved symmetry.
    for index in witness:
        pauli = paulis[index]
        for other in paulis:
            symmetry = pauli.dot(other)
            symmetry.phase = 0
            label = symmetry.to_label()
            if label in tested:
                continue
            tested.add(label)
            support = {
                wire: axis for wire, axis in enumerate(reversed(label)) if axis != "I"
            }
            if len(support) < 2 or not all(paulis.commutes(symmetry)):
                continue
            wire = next(iter(support))
            basis = _pauli_symmetry_basis(width, wire, support)
            conjugated = paulis.evolve(Clifford(basis), frame="s")
            transformed: dict[_PauliWord, Fraction] = {}
            for image, angle in zip(conjugated, angles.values(), strict=True):
                axes = {
                    qubit: axis
                    for qubit, axis in enumerate(
                        reversed(image.to_label().removeprefix("-"))
                    )
                    if axis != "I"
                }
                word = ("".join(axes.values()), tuple(axes))
                transformed[word] = angle if image.phase == 0 else -angle
            sectors = _pauli_sectors_in_basis(basis, wire, scalar, transformed)
            if sectors is not None:
                return sectors
    return None


def _pauli_symmetry_basis(
    width: int, wire: int, support: Mapping[int, str]
) -> QuantumCircuit:
    """Conjugate a Pauli word to Z on the selected wire."""
    basis = QuantumCircuit(width)
    for index, axis in support.items():
        if axis == "Y":
            basis.sdg(index)
        if axis != "Z":
            basis.h(index)
    for index in support:
        if index != wire:
            basis.cx(index, wire)
    return basis


def _pauli_sectors_in_basis(
    basis: QuantumCircuit,
    wire: int,
    scalar: Fraction,
    angles: Mapping[_PauliWord, Fraction],
) -> _PauliSymmetrySectors | None:
    plus_scalar, plus_angles = _pauli_sector_angles(angles, wire, 1)
    positive = _pauli_product(basis.num_qubits - 1, plus_angles)
    if positive is None:
        return None
    minus_scalar, minus_angles = _pauli_sector_angles(angles, wire, -1)
    negative = _pauli_product(basis.num_qubits - 1, minus_angles)
    if negative is None:
        return None
    return _PauliSymmetrySectors(
        wire,
        basis,
        scalar + plus_scalar,
        minus_scalar - plus_scalar,
        positive,
        negative,
    )


def _pauli_sector_angles(
    angles: Mapping[_PauliWord, Fraction], wire: int, eigenvalue: int
) -> tuple[Fraction, dict[_PauliWord, Fraction]]:
    scalar = Fraction()
    terms: dict[_PauliWord, Fraction] = {}
    for (label, indices), angle in angles.items():
        if wire in indices:
            position = indices.index(wire)
            projector = _PAULI_PROJECTORS.get(label[position])
            label = label[:position] + label[position + 1 :]
            if projector is None:
                angle *= eigenvalue
            elif projector[1] != eigenvalue:
                continue
        if label:
            reduced = tuple(
                index - (index > wire) for index in indices if index != wire
            )
            word = (label, reduced)
            terms[word] = terms.get(word, Fraction()) + angle
        else:
            scalar += angle
    return scalar, terms


def _pauli_symmetry_exponential(
    width: int, sectors: _PauliSymmetrySectors
) -> QuantumCircuit:
    """Implement the two symmetry blocks in the eigenbasis of the shared Pauli."""
    circuit = sectors.basis.copy()
    wire = sectors.wire
    # Lower the two sector scalars together. Reducing their exact difference
    # before converting to float preserves a small relative phase.
    with _decimal_exponential_angles(sectors.scalar, (sectors.relative_scalar,)) as (
        phase,
        (delta,),
        turn,
    ):
        relative = float((-delta).remainder_near(turn))
    if phase:
        circuit.append(GlobalPhaseGate(phase), [])
    if relative:
        circuit.p(relative, wire)
    qubits = [wire, *(index for index in range(width) if index != wire)]
    for state, product in enumerate((sectors.positive, sectors.negative)):
        body = _pauli_component_exponential(width - 1, Fraction(), *product)
        if body.data:
            circuit.append(
                AnnotatedOperation(body.to_gate(), ControlModifier(1, state)), qubits
            )
    circuit.compose(sectors.basis.inverse(), inplace=True)
    return circuit


def _pauli_component_exponential(
    width: int,
    scalar: Fraction,
    paulis: tuple[Pauli, ...],
    vector: tuple[Fraction, ...],
    components: Sequence[Sequence[int]],
    *,
    control_projector: SparseObservable | None = None,
) -> QuantumCircuit:
    """Compose exact evolutions of the mutually commuting component sums."""
    num_controls = 0 if control_projector is None else control_projector.num_qubits
    body = QuantumCircuit(width + num_controls)
    with _decimal_exponential_angles(scalar, vector) as (phase, axes, turn):
        if phase:
            if control_projector is None:
                body.append(GlobalPhaseGate(phase), [])
            else:
                body.append(
                    PauliEvolutionGate(control_projector, time=-phase),
                    body.qubits[:num_controls],
                )
        for component in components:
            _append_anticommuting_evolution(
                body, paulis, axes, turn, component, control_projector=control_projector
            )
    return body


def _anticommuting_axis(
    paulis: tuple[Pauli, ...],
    axes: tuple[Decimal, ...],
    component: Sequence[int],
) -> tuple[Pauli, Decimal, list[tuple[Pauli, float]]]:
    """Reduce an anticommuting sum to a signed Pauli axis in a rotated basis."""
    pivot = paulis[component[0]]
    radius = axes[component[0]]
    square = radius**2
    rotations: list[tuple[Pauli, float]] = []
    for index in component[1:]:
        axis = axes[index]
        previous = radius
        square += axis**2
        radius = square.sqrt()
        # exp(-i θ Q/2) maps the pivot to cos(θ) P0 + sin(θ) Pj
        # for Q = i Pj P0. Q commutes with every other word.
        angle = atan2(float(axis / radius), float(previous / radius)) / 2
        generator = paulis[index].dot(pivot)
        generator.phase = (generator.phase - 1) % 4
        rotations.append((generator, angle))
    return pivot, radius, rotations


def _append_anticommuting_evolution(
    body: QuantumCircuit,
    paulis: tuple[Pauli, ...],
    axes: tuple[Decimal, ...],
    turn: Decimal,
    component: Sequence[int],
    *,
    control_projector: SparseObservable | None = None,
) -> None:
    """Conjugate a single Pauli rotation into an anticommuting exponential."""
    pivot, radius, rotations = _anticommuting_axis(paulis, axes, component)
    central_angle = float(radius.remainder_near(turn))
    num_controls = 0 if control_projector is None else control_projector.num_qubits
    targets = body.qubits[num_controls:]
    # Both basis changes cancel on the inactive control states. Only the
    # central rotation requires the control projector.
    for generator, angle in rotations:
        body.append(PauliEvolutionGate(generator, time=-angle), targets)
    if control_projector is None:
        body.append(PauliEvolutionGate(pivot, time=central_angle), targets)
    else:
        observable = SparseObservable.from_sparse_pauli_op(SparsePauliOp(pivot))
        body.append(
            PauliEvolutionGate(
                observable.tensor(control_projector), time=central_angle
            ),
            body.qubits,
        )
    for generator, angle in reversed(rotations):
        body.append(PauliEvolutionGate(generator, time=angle), targets)


def _range_reduce_pauli_formula(
    evolution: PauliEvolutionGate, scale: int
) -> QuantumCircuit | None:
    """Keep the vendor's atom sequence and range-reduce each exponent."""
    synthesis = evolution.synthesis
    exact_rotations = _exact_pauli_formula_rotations(evolution)
    if exact_rotations is not None:
        rotations = exact_rotations
    else:
        scaled_evolution = evolution
        if scale:
            scaled_evolution = evolution.copy()
            scaled_evolution.time = ldexp(float(evolution.time), -scale)
        rotations = []
        for pauli, qubits, value in synthesis.expand(scaled_evolution):
            scaled_angle = finite_phase_angle(value)
            if scaled_angle is None:
                return None
            try:
                # Qiskit's rotation angle is twice the exponent's angle.
                angle = ldexp(scaled_angle, scale - 1)
            except OverflowError:
                return None
            # A Pauli atom has eigenvalues ±1, or also 0 with projector factors.
            if abs(angle) >= tau:
                angle = atan2(sin(angle), cos(angle))
            rotations.append((pauli, qubits, 2 * angle))

    class ExpandedFormula(ProductFormula):
        def expand(self, _: PauliEvolutionGate) -> list[tuple[str, list[int], float]]:
            return rotations

    options = synthesis.settings | {"order": synthesis.order}
    return ExpandedFormula(**options).synthesize(evolution)


@dataclass(frozen=True, slots=True)
class _PauliFormulaAngle:
    """Carry a rational angle through the SDK's binary64 step weights."""

    value: Fraction

    def __mul__(self, factor: float) -> _PauliFormulaAngle:
        return _PauliFormulaAngle(self.value * Fraction(factor))

    def __truediv__(self, divisor: int) -> _PauliFormulaAngle:
        return _PauliFormulaAngle(self.value / divisor)


def _exact_pauli_formula_rotations(
    evolution: PauliEvolutionGate,
) -> list[tuple[str, list[int], float]] | None:
    """Apply Qiskit's step weights exactly before reducing each exponent."""
    from qiskit.synthesis.evolution.product_formula import reorder_paulis

    synthesis = evolution.synthesis
    time = finite_phase_angle(evolution.time)
    order = synthesis.order
    recurse = getattr(synthesis, "_recurse", None)
    if time is None or recurse is None or (order != 1 and (order < 2 or order % 2)):
        return None
    try:
        repetitions = index(synthesis.reps)
    except TypeError:
        return None
    duration = Fraction(time) / repetitions
    operator = evolution.operator
    grouped = isinstance(operator, list)
    groups: list[list[tuple[str, list[int], _PauliFormulaAngle]]] = []
    for item in operator if grouped else [operator]:
        terms: list[tuple[str, list[int], _PauliFormulaAngle]] = []
        for label, qubits, coefficient in item.to_sparse_list():
            value = complex(coefficient)
            if value.imag or not isfinite(value.real):
                return None
            terms.append(
                (label, qubits, _PauliFormulaAngle(Fraction(value.real) * duration))
            )
        if not synthesis.preserve_order:
            terms = reorder_paulis(terms)
        if grouped:
            groups.append(terms)
        else:
            groups.extend([term] for term in terms)

    # The recursion supplies Qiskit's own order and binary64 step constants.
    # Fraction arithmetic avoids rounding the angle at every recursive step.
    atoms = [term for group in recurse(order, groups) for term in group]
    coefficients = tuple(term[2].value for term in atoms)
    with _decimal_exponential_angles(Fraction(), coefficients) as (_, angles, turn):
        rotations = [
            (label, qubits, float(2 * angle.remainder_near(turn)))
            for (label, qubits, _), angle in zip(atoms, angles, strict=True)
        ]
    return rotations * repetitions


def _qdrift_adjustment(evolution: PauliEvolutionGate) -> int | Fraction | None:
    """Find a reciprocal scale or an exact angle with zero or one sample."""
    synthesis = evolution.synthesis
    if (
        type(evolution) is not PauliEvolutionGate
        or type(synthesis) is not QDrift
        or synthesis.reps < 1
        or synthesis.atomic_evolution is not None
    ):
        return None
    time = finite_phase_angle(evolution.time)
    if time is None:
        return None
    operator = evolution.operator
    groups = operator if isinstance(operator, list) else [operator]
    try:
        weights = [
            abs(complex(coeff).real) for group in groups for coeff in group.coeffs
        ]
    except (TypeError, ValueError, OverflowError):
        return None
    peak = max(weights, default=0.0)
    if not all(map(isfinite, weights)):
        return None
    if not peak or not time:
        return Fraction()
    peak_exponent = frexp(peak)[1]
    scaled_total = fsum(ldexp(weight, -peak_exponent) for weight in weights)
    weight_exponent = frexp(scaled_total)[1] + peak_exponent
    time_exponent = frexp(time)[1]
    # QDrift computes 2 * sum(weights)**2 * time**2, starting with the
    # individual squares. Leave inputs with normal intermediates untouched.
    minimum = (float_info.min_exp - 1) // 2 + 1
    maximum = float_info.max_exp // 2
    if weight_exponent + time_exponent <= minimum:
        # Reciprocal scaling cannot prevent the product of two squares from
        # underflowing. A positive sample count below one still rounds up to one.
        angle = Fraction(time) * sum(map(Fraction, weights))
        try:
            samples = 2 * angle**2 * Fraction(synthesis.reps)
        except (TypeError, ValueError, OverflowError):
            return None
        if samples <= 1:
            return angle
    if minimum <= weight_exponent < maximum and minimum <= time_exponent <= maximum:
        return None
    shift = (time_exponent - weight_exponent) // 2
    shift = min(
        float_info.max_exp - 1, max(float_info.min_exp - float_info.mant_dig, shift)
    )
    if not (
        minimum <= weight_exponent + shift < maximum
        and minimum <= time_exponent - shift <= maximum
    ):
        return None
    return shift


def _balance_qdrift(evolution: PauliEvolutionGate) -> PauliEvolutionGate:
    adjustment = _qdrift_adjustment(evolution)
    if adjustment is None:
        return evolution
    if isinstance(adjustment, Fraction):
        adjusted = evolution.copy()
        adjusted.synthesis = _SmallQDrift(evolution.synthesis, adjustment)
        return adjusted
    shift = adjustment
    factor = ldexp(1.0, shift)
    operator = evolution.operator
    scaled = (
        [term * factor for term in operator]
        if isinstance(operator, list)
        else operator * factor
    )
    # Keep the native synthesis path and its shared generator. Expanding
    # here would change when repeated gates consume their random samples.
    return PauliEvolutionGate(
        scaled,
        time=ldexp(float(evolution.time), -shift),
        label=evolution.label,
        synthesis=evolution.synthesis,
    )


def _without_namesakes(operation: Any) -> Any:
    """An equivalent of ``operation`` that holds no namesake, kept whole.

    The base of an annotated operation cannot be inlined -- the modifiers
    apply to it as one gate -- so a base holding a namesake is replaced by a
    gate built from its expanded definition, under a name no standard gate
    has, which synthesis can only build from that definition.
    """
    if isinstance(operation, AnnotatedOperation):
        return AnnotatedOperation(
            _without_namesakes(operation.base_op), operation.modifiers
        )
    # A copy: the expansion hands back a definition with nothing to expand.
    expanded = _normalize_basis_input(
        _definition_to_expand(operation), in_definition=True
    ).copy(name=f"{operation.name}_expanded")
    if isinstance(operation, Gate):
        return expanded.to_gate()
    return expanded.to_instruction()


def _annotation_power_parts(
    operation: AnnotatedOperation,
) -> tuple[Any, list[InverseModifier | PowerModifier], list[ControlModifier]] | None:
    """Read SDK modifiers, stopping at an operation that defines its own matrix."""
    layers: list[Sequence[Any]] = []
    base: Any = operation
    # The first wrapper is an instruction. Any deeper wrapper is a bare operand.
    while _uses_sdk_annotation_matrix(base, bare=bool(layers)):
        layers.append(base.modifiers)
        base = base.base_op
    if not layers or (
        isinstance(base, AnnotatedOperation)
        and not _reads_custom_matrix(base, bare=True)
    ):
        return None

    powers: list[InverseModifier | PowerModifier] = []
    controls: list[ControlModifier] = []
    for modifiers in reversed(layers):
        for modifier in modifiers:
            if isinstance(modifier, ControlModifier):
                # The inactive block is identity throughout the sequence.
                controls.append(modifier)
            elif isinstance(modifier, InverseModifier):
                powers.append(modifier)
            elif isinstance(modifier, PowerModifier):
                if modifier.power != 1:
                    powers.append(modifier)
            else:
                return None
    return base, powers, controls


def _ordered_principal_powers(
    operation: AnnotatedOperation,
) -> tuple[Any, list[InverseModifier | PowerModifier], list[ControlModifier]] | None:
    """Keep powers that can change when moved across a principal branch cut."""
    parts = _annotation_power_parts(operation)
    if parts is None:
        return None
    _, powers, _ = parts
    fractional = previous = preserve_order = False
    # A positive integer power after a root can multiply its exponent. A root
    # after another power or a sign moved across a root can change its branch.
    for modifier in powers:
        if isinstance(modifier, InverseModifier):
            preserve_order |= fractional
        else:
            try:
                integer = int(modifier.power) == modifier.power
            except (OverflowError, TypeError, ValueError):
                return None
            if not integer:
                preserve_order |= previous or modifier.power < 0
                fractional = True
            elif modifier.power < 0:
                preserve_order |= fractional
        previous = True
    if preserve_order:
        return parts
    return None


def _bound_rotation_power_parts(
    operation: AnnotatedOperation,
) -> (
    tuple[Any, float, list[InverseModifier | PowerModifier], list[ControlModifier]]
    | None
):
    """Read power modifiers of rotations whose eigenphases we can prove."""
    parts = _annotation_power_parts(operation)
    if parts is None:
        return None
    base, powers, controls = parts
    if type(base) is PauliEvolutionGate:
        if type(base.synthesis) is not MatrixExponential:
            return None
        time = finite_phase_angle(base.time)
        return None if time is None else (base, time, powers, controls)
    if type(base) not in (
        *_PAULI_ROTATIONS,
        *_PHASE_ROTATIONS,
        GlobalPhaseGate,
        HamiltonianGate,
    ):
        return None
    angle_param = 1 if type(base) is HamiltonianGate else 0
    angle = finite_phase_angle(base.params[angle_param])
    if angle is None:
        return None
    return base, angle, powers, controls


def _integer_rotation_power(
    operation: AnnotatedOperation,
) -> tuple[Any, float, int, list[ControlModifier]] | None:
    """Find a bound rotation with a supported exact integer power."""
    parts = _bound_rotation_power_parts(operation)
    if parts is None:
        return None
    base, angle, powers, controls = parts
    exponent = 1
    for modifier in powers:
        if isinstance(modifier, InverseModifier):
            exponent = -exponent
            continue
        try:
            factor = int(modifier.power)
        except (OverflowError, TypeError, ValueError):
            return None
        if factor != modifier.power:
            return None
        exponent *= factor
    if abs(exponent) == 1 and not (type(base) is PauliEvolutionGate and controls):
        return None
    return base, angle, exponent, controls


def _integer_powered_pauli_evolution(
    evolution: PauliEvolutionGate, exponent: int, controls: list[ControlModifier]
) -> tuple[QuantumCircuit, list[ControlModifier]] | None:
    """Synthesize integer powers with controls on the sparse rotations."""
    if controls:
        plan = _pauli_exponential_plan(evolution, power=exponent, large_only=False)
        if isinstance(plan, _PauliSymmetrySectors):
            definition = _powered_pauli_sectors(plan, (), Fraction(1), controls)
            if definition is not None:
                return definition, []
        if isinstance(plan, _CommutingProjectorProduct):
            if isinstance(plan.pauli, _PauliSymmetrySectors):
                companion = _projectors_in_pauli_sector_basis(
                    plan.pauli, plan.scalar, plan.terms
                )
                if companion is not None:
                    definition = _powered_pauli_sectors(
                        plan.pauli, (), Fraction(1), controls, companion=companion
                    )
                    if definition is not None:
                        return definition, []
            else:
                definition = _projector_exponential_with_controls(
                    evolution.num_qubits,
                    plan.scalar,
                    plan.terms,
                    controls,
                    companion=plan.pauli,
                )
                return definition, []
        if isinstance(plan, tuple):
            scalar, product = plan
            definition = _projector_exponential_with_controls(
                evolution.num_qubits, scalar, {}, controls, companion=product
            )
            return definition, []
    if abs(exponent) == 1:
        return None
    definition = _range_reduced_evolution(evolution, power=exponent)
    return None if definition is None else (definition, controls)


def _fractional_rotation(
    operation: AnnotatedOperation,
) -> tuple[Any, float, list[Fraction], Fraction, list[ControlModifier]] | None:
    """Find fractional powers eligible for analytic synthesis."""
    parts = _bound_rotation_power_parts(operation)
    if parts is None:
        return None
    base, angle, modifiers, controls = parts
    powers: list[Fraction] = []
    amplification = Fraction(1)
    fractional = False
    for modifier in modifiers:
        try:
            power = Fraction(
                -1 if isinstance(modifier, InverseModifier) else modifier.power
            )
        except (TypeError, ValueError, OverflowError):
            return None
        powers.append(power)
        fractional |= power.denominator != 1
        amplification *= max(Fraction(1), abs(power))
    if not fractional:
        return None
    if type(base) is PauliEvolutionGate:
        # A sparse spectrum can avoid building a dense matrix at any angle.
        return base, angle, powers, amplification, controls
    phase_scale = amplification * abs(Fraction(angle))
    if max(amplification, phase_scale) < _LARGE_DENSE_ANGLE and (
        not phase_scale
        or phase_scale * _evolution_spectral_bound(base) < _LARGE_DENSE_ANGLE
    ):
        return None
    return base, angle, powers, amplification, controls


def _evolution_spectral_bound(base: Gate) -> Fraction:
    """Bound the generator's spectral magnitude using its stored representation."""
    try:
        if type(base) is HamiltonianGate:
            import numpy as np

            matrix = base.params[0]
            width = 1 << int(base.num_qubits)
            if isinstance(matrix, np.ndarray) and matrix.shape == (width, width):
                # Bound every absolute row sum without overflowing or rounding
                # the product of its largest entry, dimension, and time.
                real = Fraction(float(np.max(np.abs(matrix.real))))
                imag = Fraction(float(np.max(np.abs(matrix.imag))))
                return width * (real + imag)
    except (TypeError, ValueError, OverflowError):
        pass
    return Fraction()


def _principal_rotation_phases(
    phases: Sequence[Fraction], powers: Sequence[Fraction], amplification: Fraction
) -> list[Fraction]:
    """Propagate eigenphases through each Qiskit principal power in order."""
    peak = max(Fraction(8), max(map(abs, phases))) * amplification
    turn = Fraction(_decimal_full_turn(_principal_phase_precision(peak)))
    half = turn / 2
    # Operator.power rotates the cut by π * 1e-12 before finding principal roots.
    cut = Fraction((tau / 2) * 1e-12)
    result = []
    for phase in phases:
        for power in powers:
            if power.denominator != 1:
                phase = (phase - cut + half) % turn - half + cut
            phase *= power
        result.append((phase + half) % turn - half)
    return result


def _principal_phase_precision(peak: Fraction) -> int:
    """Choose precision from the angle bound before principal reductions."""
    bits = peak.numerator.bit_length() - peak.denominator.bit_length() + 1
    # Round the context size in bands to reuse the cached high-precision turn.
    digits = (bits * 30103 + 99999) // 100000
    return ((digits + 95) // 32) * 32


def _pauli_basis_eigenphases(
    scalar: Fraction, terms: Mapping[_PauliWord, Fraction], bits: Mapping[int, int]
) -> list[Fraction]:
    """Evaluate sparse Pauli and projector coefficients in a known eigenbasis."""
    phases = [-scalar] * (1 << len(bits))
    for (label, indices), angle in terms.items():
        projected = negative = pauli = 0
        for symbol, wire in zip(label, indices, strict=True):
            bit = bits[wire]
            if symbol in _PAULI_PROJECTORS:
                projected |= bit
                if _PAULI_PROJECTORS[symbol][1] < 0:
                    negative |= bit
            else:
                pauli |= bit
        for state in range(len(phases)):
            if state & projected == negative:
                phases[state] += angle if (state & pauli).bit_count() % 2 else -angle
    return phases


def _powered_shared_pauli_basis(
    width: int,
    scalar: Fraction,
    terms: Mapping[_PauliWord, Fraction],
    powers: Sequence[Fraction],
    amplification: Fraction,
    controls: list[ControlModifier],
    *,
    relative_to: tuple[Fraction, Mapping[_PauliWord, Fraction]] | None = None,
) -> QuantumCircuit | None:
    """Apply ordered powers to the joint spectrum in a shared Pauli basis."""
    axes: dict[int, str] = {}
    reference = {} if relative_to is None else relative_to[1]
    for label, wires in (*terms, *reference):
        for symbol, wire in zip(label, wires, strict=True):
            axis = _PAULI_PROJECTORS.get(symbol, (symbol, 1))[0]
            if axes.setdefault(wire, axis) != axis:
                return None
    # Limit the number of synthesized eigenprojectors by active wires. The
    # global evolution can be much wider than this joint spectrum.
    if len(axes) > _MAX_JOINT_SPECTRUM_QUBITS:
        return None
    wires = tuple(sorted(axes))
    bits = {wire: 1 << position for position, wire in enumerate(wires)}
    phases = _pauli_basis_eigenphases(scalar, terms, bits)
    if relative_to is not None:
        phases.extend(_pauli_basis_eigenphases(relative_to[0], reference, bits))
    reduced = _principal_rotation_phases(phases, powers, amplification)
    if relative_to is not None:
        size = 1 << len(bits)
        reduced = [
            inside - outside
            for inside, outside in zip(reduced[:size], reduced[size:], strict=True)
        ]
    common = reduced[0]
    projectors = {
        (format(state, f"0{len(wires)}b")[::-1], wires): common - phase
        for state, phase in enumerate(reduced)
        if phase != common
    }
    definition = _projector_exponential_with_controls(
        width, -common, projectors, controls
    )
    basis = definition.copy_empty_like()
    offset = definition.num_qubits - width
    for wire in wires:
        axis = axes[wire]
        if axis == "Y":
            basis.sdg(wire + offset)
        if axis != "Z":
            basis.h(wire + offset)
    return basis.compose(definition).compose(basis.inverse())


def _powered_commuting_pauli_basis(
    width: int,
    scalar: Fraction,
    terms: Mapping[_PauliWord, Fraction],
    powers: Sequence[Fraction],
    amplification: Fraction,
    controls: list[ControlModifier],
    *,
    relative_to: tuple[Fraction, Mapping[_PauliWord, Fraction]] | None = None,
) -> QuantumCircuit | None:
    """Reduce commuting Pauli terms to independent Z axes."""
    reference = {} if relative_to is None else relative_to[1]
    words = dict.fromkeys((*terms, *reference))
    wires = tuple(sorted({wire for _, indices in words for wire in indices}))
    positions = {wire: index for index, wire in enumerate(wires)}
    paulis = SparsePauliOp.from_sparse_list(
        [
            (label, [positions[wire] for wire in indices], 1.0)
            for label, indices in words
        ],
        len(wires),
    ).paulis
    basis = QuantumCircuit(len(wires))
    diagonal_wires: set[int] = set()
    for _ in range(_MAX_JOINT_SPECTRUM_QUBITS):
        remaining = (
            {
                index: axis
                for index, axis in enumerate(
                    reversed(pauli.to_label().removeprefix("-"))
                )
                if axis != "I" and index not in diagonal_wires
            }
            for pauli in paulis
        )
        support = next((word for word in remaining if word), None)
        if support is None:
            break
        wire = next(iter(support))
        step = _pauli_symmetry_basis(len(wires), wire, support)
        paulis = paulis.evolve(Clifford(step), frame="s")
        basis.compose(step, inplace=True)
        # Each pivot moves its remaining parity to this wire. Commutation
        # forces every other term to use only I or Z here, and later basis
        # changes leave the wire untouched.
        diagonal_wires.add(wire)

    diagonal: dict[_PauliWord, Fraction] = {}
    reference_diagonal: dict[_PauliWord, Fraction] = {}
    for (label, indices, sign), word in zip(
        SparsePauliOp(paulis).to_sparse_list(), words, strict=True
    ):
        output = (label, tuple(wires[index] for index in indices))
        direction = 1 if sign.real > 0 else -1
        if word in terms:
            diagonal[output] = direction * terms[word]
        if word in reference:
            reference_diagonal[output] = direction * reference[word]
    definition = _powered_shared_pauli_basis(
        width,
        scalar,
        diagonal,
        powers,
        amplification,
        controls,
        relative_to=(
            None if relative_to is None else (relative_to[0], reference_diagonal)
        ),
    )
    if definition is None:
        return None
    offset = definition.num_qubits - width
    targets = [wire + offset for wire in wires]
    circuit = definition.copy_empty_like()
    circuit.compose(basis, targets, inplace=True)
    circuit.compose(definition, inplace=True)
    circuit.compose(basis.inverse(), targets, inplace=True)
    return circuit


def _expand_joint_projector_terms(
    width: int, scalar: Fraction, terms: Mapping[_PauliWord, Fraction]
) -> tuple[Fraction, dict[_PauliWord, Fraction]] | None:
    """Bound the expansion by projector factors, even on long Pauli words."""
    if any(
        sum(symbol in _PAULI_PROJECTORS for symbol in label)
        > _MAX_JOINT_SPECTRUM_QUBITS
        for label, _ in terms
    ):
        return None
    expanded: dict[_PauliWord, Fraction] = {}
    for (label, wires), coefficient in terms.items():
        atom = SparseObservable.from_sparse_list([(label, list(wires), 1.0)], width)
        for part, positions, weight in atom.as_paulis().to_sparse_list():
            angle = coefficient * Fraction(float(weight.real))
            if part:
                word = (part, tuple(positions))
                expanded[word] = expanded.get(word, Fraction()) + angle
            else:
                scalar += angle
    return scalar, {word: angle for word, angle in expanded.items() if angle}


def _fractionally_powered_pauli_components(
    width: int,
    scalar: Fraction,
    product: _PauliProduct | None,
    powers: Sequence[Fraction],
    amplification: Fraction,
    controls: list[ControlModifier],
    *,
    projectors: Mapping[_PauliWord, Fraction] | None = None,
) -> QuantumCircuit | None:
    """Apply a joint principal power to compatible projectors and components."""
    paulis, vector, components = ((), (), []) if product is None else product
    pivots: list[Pauli] = []
    radii: list[Fraction] = []
    rotations: list[tuple[Pauli, float]] = []
    terms = {} if projectors is None else dict(projectors)
    bound = abs(scalar) + sum(map(abs, vector)) + sum(map(abs, terms.values()))
    peak = max(Fraction(8), bound) * amplification
    with localcontext(_decimal_work_context(_principal_phase_precision(peak))):
        axes = tuple(Decimal(value.numerator) / value.denominator for value in vector)
        for component in components:
            if len(component) == 1:
                (index,) = component
                pivots.append(paulis[index])
                radii.append(vector[index])
            else:
                pivot, radius, change = _anticommuting_axis(paulis, axes, component)
                pivots.append(pivot)
                radii.append(Fraction(radius))
                rotations.extend(change)

    # Each basis change commutes with the other components and projector
    # terms. Power the combined spectrum after reducing to the pivots.
    if pivots:
        sparse = SparsePauliOp(PauliList(pivots)).to_sparse_list()
        for (label, wires, _), coefficient in zip(sparse, radii, strict=True):
            word = (label, tuple(wires))
            terms[word] = terms.get(word, Fraction()) + coefficient
    definition = _powered_shared_pauli_basis(
        width, scalar, terms, powers, amplification, controls
    )
    if definition is None:
        expanded: tuple[Fraction, dict[_PauliWord, Fraction]] | None = (scalar, terms)
        if projectors is not None:
            # Expanding compatible projectors into Pauli words preserves
            # commutation, but many factors can make expansion too large.
            expanded = _expand_joint_projector_terms(width, scalar, terms)
            if expanded is not None:
                definition = _powered_shared_pauli_basis(
                    width, *expanded, powers, amplification, controls
                )
        if definition is None and expanded is not None:
            definition = _powered_commuting_pauli_basis(
                width, *expanded, powers, amplification, controls
            )
        if definition is None and projectors is not None:
            definition = _fractionally_powered_common_projector(
                width, scalar, terms, powers, amplification, controls
            )
            if definition is None:
                definition = _fractionally_powered_projector_spectrum(
                    width, scalar, terms, powers, amplification, controls
                )
    if definition is None:
        return None
    return _conjugate_pauli_rotations(definition, width, rotations)


def _conjugate_pauli_rotations(
    definition: QuantumCircuit, width: int, rotations: Sequence[tuple[Pauli, float]]
) -> QuantumCircuit:
    """Apply the Pauli basis changes on data wires around the powered circuit."""
    if not rotations:
        return definition
    circuit = definition.copy_empty_like()
    targets = circuit.qubits[-width:]
    for generator, angle in rotations:
        circuit.append(PauliEvolutionGate(generator, time=-angle), targets)
    circuit.compose(definition, inplace=True)
    for generator, angle in reversed(rotations):
        circuit.append(PauliEvolutionGate(generator, time=angle), targets)
    return circuit


def _projectors_in_pauli_sector_basis(
    sectors: _PauliSymmetrySectors,
    scalar: Fraction,
    projectors: Mapping[_PauliWord, Fraction],
) -> tuple[Fraction, dict[_PauliWord, Fraction]] | None:
    """Express a commuting projector product in the companion's sector basis."""
    width = sectors.basis.num_qubits
    expanded = _expand_joint_projector_terms(width, scalar, projectors)
    if expanded is None:
        return None
    scalar, terms = expanded
    if not terms:
        return scalar, terms
    paulis = SparsePauliOp.from_sparse_list(
        [(label, list(wires), 1.0) for label, wires in terms], width
    ).paulis.evolve(Clifford(sectors.basis), frame="s")
    if paulis.x[:, sectors.wire].any():
        return None
    transformed = {
        (label, tuple(wires)): coefficient if sign.real > 0 else -coefficient
        for (label, wires, sign), coefficient in zip(
            SparsePauliOp(paulis).to_sparse_list(), terms.values(), strict=True
        )
    }
    return scalar, transformed


def _powered_pauli_sectors(
    sectors: _PauliSymmetrySectors,
    powers: Sequence[Fraction],
    amplification: Fraction,
    controls: list[ControlModifier],
    *,
    companion: tuple[Fraction, Mapping[_PauliWord, Fraction]] | None = None,
) -> QuantumCircuit | None:
    """Synthesize each invariant sector, optionally applying principal powers."""
    width = sectors.basis.num_qubits
    num_controls = sum(modifier.num_ctrl_qubits for modifier in controls)
    targets = list(range(num_controls, num_controls + width))
    sector_wire = targets[sectors.wire]
    operands = [
        *range(num_controls),
        sector_wire,
        *(wire for wire in targets if wire != sector_wire),
    ]
    branches = (
        (sectors.scalar, sectors.positive),
        (sectors.scalar + sectors.relative_scalar, sectors.negative),
    )
    offset, companion_terms = (Fraction(), None) if companion is None else companion
    branch_plans: list[tuple[Fraction, _PauliProduct, dict[_PauliWord, Fraction]]] = []
    for state, (scalar, product) in enumerate(branches):
        shift, projected = (
            (Fraction(), {})
            if companion_terms is None
            else _pauli_sector_angles(companion_terms, sectors.wire, 1 - 2 * state)
        )
        branch_plans.append((scalar + offset + shift, product, projected))
    # Integer powers already scale every coefficient. Separate the common
    # scalar before reducing either branch to retain tiny relative phases.
    common = Fraction() if powers else branch_plans[0][0]
    circuit = _projector_exponential_with_controls(width, common, {}, controls)
    circuit.compose(sectors.basis, targets, inplace=True)
    for state, (scalar, product, projected) in enumerate(branch_plans):
        joint_controls = [ControlModifier(1, state), *controls]
        if powers:
            definition = _fractionally_powered_pauli_components(
                width - 1,
                scalar,
                product,
                powers,
                amplification,
                joint_controls,
                projectors=projected or None,
            )
            if definition is None:
                return None
        else:
            definition = _projector_exponential_with_controls(
                width - 1,
                scalar - common,
                projected,
                joint_controls,
                companion=product,
            )
        circuit.compose(definition, operands, inplace=True)
    circuit.compose(sectors.basis.inverse(), targets, inplace=True)
    return circuit


def _pauli_terms_on_projector_support(
    scalar: Fraction,
    terms: Mapping[_PauliWord, Fraction],
    factors: Mapping[int, str],
    positions: Mapping[int, int],
) -> tuple[Fraction, dict[_PauliWord, Fraction]]:
    """Restrict commuting terms to fixed eigenvalues of the common projector."""
    restricted: dict[_PauliWord, Fraction] = {}
    for (label, wires), coefficient in terms.items():
        tail = []
        for symbol, wire in zip(label, wires, strict=True):
            if wire in positions:
                tail.append((symbol, positions[wire]))
            elif symbol not in _PAULI_PROJECTORS:
                coefficient *= _PAULI_PROJECTORS[factors[wire]][1]
        if tail:
            word = (
                "".join(symbol for symbol, _ in tail),
                tuple(wire for _, wire in tail),
            )
            restricted[word] = restricted.get(word, Fraction()) + coefficient
        else:
            scalar += coefficient
    return scalar, restricted


def _fractionally_powered_common_projector(
    width: int,
    scalar: Fraction,
    terms: Mapping[_PauliWord, Fraction],
    powers: Sequence[Fraction],
    amplification: Fraction,
    controls: list[ControlModifier],
) -> QuantumCircuit | None:
    """Factor a common projector while retaining any commuting Pauli terms."""
    factors: dict[int, str] | None = None
    outside: dict[_PauliWord, Fraction] = {}
    for (label, wires), coefficient in terms.items():
        projection = {
            wire: symbol
            for symbol, wire in zip(label, wires, strict=True)
            if symbol in _PAULI_PROJECTORS
        }
        if not projection:
            outside[label, wires] = coefficient
            continue
        factors = (
            projection
            if factors is None
            else {
                wire: symbol
                for wire, symbol in factors.items()
                if projection.get(wire) == symbol
            }
        )
        if not factors:
            return None
    if factors is None:
        return None

    projector_wires = sorted(factors)
    data_wires = [wire for wire in range(width) if wire not in factors]
    positions = {wire: index for index, wire in enumerate(data_wires)}
    block_scalar, block_terms = _pauli_terms_on_projector_support(
        scalar, terms, factors, positions
    )
    reference = _pauli_terms_on_projector_support(scalar, outside, factors, positions)

    state = sum(
        1 << index
        for index, wire in enumerate(projector_wires)
        if _PAULI_PROJECTORS[factors[wire]][1] < 0
    )
    joint_controls = [ControlModifier(len(projector_wires), state), *controls]
    # Power both eigenphases in one basis and subtract before rounding so
    # the relative correction only acts on the common projector's support.
    definition = _powered_shared_pauli_basis(
        len(data_wires),
        block_scalar,
        block_terms,
        powers,
        amplification,
        joint_controls,
        relative_to=reference,
    )
    if definition is None:
        # Only the remaining projectors need Pauli expansion. The common
        # factors have already moved to controls and do not add spectrum axes.
        expanded = _expand_joint_projector_terms(
            len(data_wires), block_scalar, block_terms
        )
        if expanded is None:
            return None
        definition = _powered_commuting_pauli_basis(
            len(data_wires),
            *expanded,
            powers,
            amplification,
            joint_controls,
            relative_to=reference,
        )
    if definition is None:
        return None

    circuit = _powered_shared_pauli_basis(
        width, scalar, outside, powers, amplification, controls
    )
    if circuit is None:
        circuit = _powered_commuting_pauli_basis(
            width, scalar, outside, powers, amplification, controls
        )
    if circuit is None:
        return None
    offset = circuit.num_qubits - width
    basis = circuit.copy_empty_like()
    for wire in projector_wires:
        axis, _ = _PAULI_PROJECTORS[factors[wire]]
        if axis == "Y":
            basis.sdg(wire + offset)
        if axis != "Z":
            basis.h(wire + offset)
    operands = [
        *range(offset),
        *(wire + offset for wire in projector_wires),
        *(wire + offset for wire in data_wires),
    ]
    circuit.compose(basis, inplace=True)
    circuit.compose(definition, operands, inplace=True)
    circuit.compose(basis.inverse(), inplace=True)
    return circuit


def _fractionally_powered_projector_spectrum(
    width: int,
    scalar: Fraction,
    terms: Mapping[_PauliWord, Fraction],
    powers: Sequence[Fraction],
    amplification: Fraction,
    controls: list[ControlModifier],
) -> QuantumCircuit | None:
    """Power a bounded sum of compatible projectors on arbitrarily wide support."""
    if len(terms) > _MAX_JOINT_SPECTRUM_QUBITS or any(
        not set(label).issubset(_PAULI_PROJECTORS) for label, _ in terms
    ):
        return None

    phases = [-scalar]
    products: list[dict[int, str] | None] = [{}]
    for (label, wires), angle in terms.items():
        phases += [phase - angle for phase in phases]
        factors = dict(zip(wires, label, strict=True))
        included: list[dict[int, str] | None] = []
        for product in products:
            # Compatible local axes imply that two different factors on the
            # same wire have disjoint support.
            if product is None or any(
                product[wire] != factors[wire]
                for wire in product.keys() & factors.keys()
            ):
                included.append(None)
            else:
                included.append(product | factors)
        products += included

    reduced = _principal_rotation_phases(phases, powers, amplification)
    # Convert the joint phases into inclusion-exclusion coefficients of the
    # projector products. This represents the phase on every basis state
    # without computing eigenvalues for each individual qubit.
    for shift in range(len(terms)):
        bit = 1 << shift
        for mask in range(bit, len(reduced)):
            if mask & bit:
                reduced[mask] -= reduced[mask ^ bit]

    intersections: dict[_PauliWord, Fraction] = {}
    for product, phase in zip(products[1:], reduced[1:], strict=True):
        if product is None or not phase:
            continue
        wires = tuple(sorted(product))
        word = ("".join(product[wire] for wire in wires), wires)
        intersections[word] = intersections.get(word, Fraction()) - phase
    return _projector_exponential_with_controls(
        width,
        -reduced[0],
        {word: angle for word, angle in intersections.items() if angle},
        controls,
    )


def _fractionally_powered_pauli_evolution(
    evolution: PauliEvolutionGate,
    powers: Sequence[Fraction],
    amplification: Fraction,
    controls: list[ControlModifier],
) -> tuple[QuantumCircuit, list[ControlModifier]] | None:
    """Power a sparse exponential and return any remaining outer controls."""
    plan = _pauli_exponential_plan(evolution, large_only=False)
    if isinstance(plan, _PauliSymmetrySectors):
        definition = _powered_pauli_sectors(plan, powers, amplification, controls)
        return None if definition is None else (definition, [])
    if isinstance(plan, _CommutingProjectorProduct):
        if isinstance(plan.pauli, _PauliSymmetrySectors):
            companion = _projectors_in_pauli_sector_basis(
                plan.pauli, plan.scalar, plan.terms
            )
            if companion is None:
                return None
            definition = _powered_pauli_sectors(
                plan.pauli, powers, amplification, controls, companion=companion
            )
            return None if definition is None else (definition, [])
        if plan.pauli is not None or len(plan.terms) != 1:
            definition = _fractionally_powered_pauli_components(
                evolution.num_qubits,
                plan.scalar,
                plan.pauli,
                powers,
                amplification,
                controls,
                projectors=plan.terms,
            )
            return None if definition is None else (definition, [])
        ((word, angle),) = plan.terms.items()
        label, wires = word
        projector_factors = [
            index for index, symbol in enumerate(label) if symbol in _PAULI_PROJECTORS
        ]
        if len(projector_factors) == len(label):
            # A product of projectors is zero off its support and one on it.
            outside, inside = _principal_rotation_phases(
                (-plan.scalar, -plan.scalar - angle), powers, amplification
            )
            updated = {word: outside - inside}
        else:
            # The non-projector factors form a Pauli word with eigenvalues ±1.
            # Average the two phases on the projector's support, then express
            # their splitting as a rotation of the original conditioned Pauli.
            outside, positive, negative = _principal_rotation_phases(
                (-plan.scalar, -plan.scalar - angle, -plan.scalar + angle),
                powers,
                amplification,
            )
            projector = (
                "".join(label[index] for index in projector_factors),
                tuple(wires[index] for index in projector_factors),
            )
            updated = {
                projector: outside - (positive + negative) / 2,
                word: (negative - positive) / 2,
            }
        definition = _projector_exponential_with_controls(
            evolution.num_qubits, -outside, updated, controls
        )
        return definition, []
    if not isinstance(plan, tuple):
        return None
    scalar, product = plan
    paulis, vector, components = product
    if len(components) > 1:
        definition = _fractionally_powered_pauli_components(
            evolution.num_qubits, scalar, product, powers, amplification, controls
        )
        return None if definition is None else (definition, [])

    width = evolution.num_qubits
    if not components:
        (phase,) = _principal_rotation_phases((-scalar,), powers, amplification)
        return _projector_exponential_with_controls(width, -phase, {}, controls), []

    peak = max(Fraction(8), abs(scalar) + sum(map(abs, vector))) * amplification
    precision = _principal_phase_precision(peak)
    with localcontext(_decimal_work_context(precision)):
        axes = tuple(Decimal(value.numerator) / value.denominator for value in vector)
        pivot, norm, rotations = _anticommuting_axis(paulis, axes, components[0])
    # A lone word retains its exact signed coefficient. For a larger
    # component the conjugation absorbs the sign of each coefficient.
    radius = vector[0] if len(vector) == 1 else Fraction(norm)
    first, second = _principal_rotation_phases(
        (-scalar - radius, -scalar + radius), powers, amplification
    )
    ((label, wires, _),) = SparsePauliOp(pivot).to_sparse_list()
    terms = {(label, tuple(wires)): (second - first) / 2}
    definition = _projector_exponential_with_controls(
        width, -(first + second) / 2, terms, controls
    )
    return _conjugate_pauli_rotations(definition, width, rotations), []


def _fractionally_powered_rotation(
    base: Any,
    angle: float,
    powers: Sequence[Fraction],
    amplification: Fraction,
    *,
    respect_definition: bool,
) -> Gate | None:
    """Rebuild a native rotation from its accurately powered eigenphases."""
    angle_exact = Fraction(angle)
    if type(base) is HamiltonianGate:
        spectrum = _diagonal_hamiltonian_spectrum(
            base, respect_definition=respect_definition, large_only=False
        )
        if spectrum is None:
            paired = _paired_hamiltonian_angles(
                base, respect_definition=respect_definition, large_only=False
            )
            if paired is None:
                return None
            return _paired_hamiltonian_circuit(
                base.num_qubits, *paired, powers=powers, amplification=amplification
            ).to_gate()
        _, eigenvalues = spectrum
        phases = [-angle_exact * Fraction(value) for value in eigenvalues]
    elif type(base) in _PAULI_ROTATIONS:
        phases = [-angle_exact / 2, angle_exact / 2]
    else:
        phases = [angle_exact]

    reduced = _principal_rotation_phases(phases, powers, amplification)
    if type(base) in _PHASE_ROTATIONS or type(base) is GlobalPhaseGate:
        return _rotation_with_angles(base, float(reduced[0]))

    body = QuantumCircuit(base.num_qubits)
    if type(base) is HamiltonianGate:
        if all(phase == reduced[0] for phase in reduced):
            body.append(GlobalPhaseGate(float(reduced[0])), [])
        else:
            angles = map(float, reduced)
            diagonal = DiagonalGate(
                [complex(cos(value), sin(value)) for value in angles]
            )
            body.compose(diagonal.definition, inplace=True)
    else:
        first, second = reduced
        rotation = _rotation_with_angles(base, float(second - first))
        phase = float((first + second) / 2)
        if not phase:
            return rotation
        if isinstance(base, ControlledGate):
            if base.ctrl_state == 0:
                body.append(GlobalPhaseGate(phase), [])
                phase = -phase
            body.p(phase, 0)
        else:
            body.append(GlobalPhaseGate(phase), [])
        body.append(rotation, body.qubits)
    return body.to_gate()


def _structured_gate_power_parts(
    operation: AnnotatedOperation,
) -> tuple[Gate, int, list[ControlModifier]] | None:
    """Read integer powers of gates with known periods or linear actions."""
    parts = _annotation_power_parts(operation)
    if parts is None:
        return None
    base, powers, controls = parts
    if not powers:
        return None
    if type(base) in (HGate, type(HGate())):
        period = 2
    elif type(base) is QFTGate:
        period = 4
    elif type(base) is LinearFunction:
        period = None
    else:
        return None

    exponent = 1
    for modifier in powers:
        if isinstance(modifier, InverseModifier):
            factor = -1
        else:
            try:
                factor = int(modifier.power)
            except (TypeError, ValueError, OverflowError):
                return None
            if factor != modifier.power:
                return None
        if period is None:
            exponent *= factor
        else:
            exponent = exponent * (factor % period) % period

    return base, exponent, controls


def _linear_definition_matrix(definition: QuantumCircuit, width: int) -> Any:
    """Read the binary map of an executable phase-free CX and SWAP circuit."""
    if (
        definition.num_qubits != width
        or definition.num_clbits
        or definition.global_phase
        or any(
            not (
                is_standard_gate(item.operation, "cx")
                or is_standard_gate(item.operation, "swap")
            )
            for item in definition.data
        )
    ):
        return None
    # A cached definition can replace the nominal matrix. Its standard CX
    # and SWAP gates determine the actual map without any phase factors.
    return LinearFunction(definition).linear


def _power_linear_function(base: LinearFunction, exponent: int) -> Gate | None:
    """Power the executed binary linear map without building its unitary."""
    import numpy as np
    from qiskit.synthesis.linear import calc_inverse_matrix

    matrix = _linear_definition_matrix(base.definition, base.num_qubits)
    if matrix is None:
        return None
    if exponent < 0:
        matrix = calc_inverse_matrix(matrix)
        exponent = -exponent
    factor = matrix.astype(np.int64)
    powered = np.eye(base.num_qubits, dtype=np.int64)
    while exponent:
        if exponent & 1:
            powered = (powered @ factor) % 2
        exponent >>= 1
        if exponent:
            factor = (factor @ factor) % 2
    return LinearFunction(powered).definition.to_gate(label=base.label)


def _structured_gate_power(
    operation: AnnotatedOperation,
) -> Gate | AnnotatedOperation | None:
    plan = _structured_gate_power_parts(operation)
    if plan is None:
        return None
    base, exponent, controls = plan
    if exponent == 0:
        return QuantumCircuit(operation.num_qubits).to_gate()
    powered: Gate
    if isinstance(base, HGate):
        powered = HGate(label=base.label)
    elif isinstance(base, LinearFunction):
        linear = _power_linear_function(base, exponent)
        if linear is None or not controls:
            return linear
        # Synthesize the controls assuming arbitrary input on every wire.
        # Top-level transpilation can otherwise borrow a data wire as a
        # clean ancilla when lowering the controlled linear circuit.
        circuit = QuantumCircuit(operation.num_qubits)
        circuit.append(AnnotatedOperation(linear, controls), circuit.qubits)
        synthesis = HighLevelSynthesis(
            basis_gates=["u", "cx"], qubits_initially_zero=False
        )
        with _legacy_mcx_synthesis():
            return PassManager(synthesis).run(circuit).to_gate(label=base.label)
    else:
        # The native Fourier matrix has period four. Use its compact circuit
        # before adding controls, including at widths that preclude a matrix.
        definition = QFTGate(base.num_qubits).definition.copy(name="fourier_power")
        if exponent == 2:
            definition = definition.compose(definition)
        elif exponent == 3:
            definition = definition.inverse()
        powered = definition.to_gate(label=base.label)
    return AnnotatedOperation(powered, controls) if controls else powered


def _range_reduce_rotation_annotation(
    operation: AnnotatedOperation, *, respect_definition: bool = False
) -> Gate | AnnotatedOperation | None:
    """Power a supported gate before rounding its angle or adding controls."""
    scalar = _scale_scalar_annotation(operation)
    if scalar is not None:
        return scalar
    structured = _structured_gate_power(operation)
    if structured is not None:
        return structured
    plan = _integer_rotation_power(operation)
    if plan is None:
        fractional = _fractional_rotation(operation)
        if fractional is None:
            return None
        base, angle, powers, amplification, controls = fractional
        if type(base) is PauliEvolutionGate:
            result = _fractionally_powered_pauli_evolution(
                base, powers, amplification, controls
            )
            if result is None:
                return None
            definition, controls = result
            powered = definition.to_gate()
        else:
            powered = _fractionally_powered_rotation(
                base,
                angle,
                powers,
                amplification,
                respect_definition=respect_definition,
            )
            if powered is None:
                return None
    else:
        base, angle, exponent, controls = plan
        if type(base) is HamiltonianGate:
            definition = _range_reduced_hamiltonian_evolution(
                base, respect_definition=respect_definition, power=exponent
            )
            if definition is None:
                return None
            powered = definition.to_gate()
        elif type(base) is PauliEvolutionGate:
            result = _integer_powered_pauli_evolution(base, exponent, controls)
            if result is None:
                return None
            definition, controls = result
            powered = definition.to_gate()
        else:
            factor = 2 if type(base) in _PAULI_ROTATIONS else 1
            scaled = Fraction(angle) * exponent
            if abs(scaled) >= factor * tau:
                with _decimal_exponential_angles(-scaled / factor, ()) as (phase, _, _):
                    scaled_angle = factor * phase
            else:
                scaled_angle = float(scaled)
            powered = _rotation_with_angles(base, scaled_angle)
    return AnnotatedOperation(powered, controls) if controls else powered


def _uses_sdk_annotation_matrix(operation: object, *, bare: bool = False) -> bool:
    """Whether Qiskit's annotation computes its matrix by modifying the base."""
    return (
        isinstance(operation, AnnotatedOperation)
        and type(operation).to_matrix is AnnotatedOperation.to_matrix
        and (not bare or not hasattr(operation, "__array__"))
    )


def _reads_custom_matrix(operation: Any, *, bare: bool) -> bool:
    """Identify Python operations whose matrix can supersede their definition."""
    if not bare and type(operation) is Delay:
        # The identity matrix only describes what simulation can observe.
        return False
    if isinstance(operation, AnnotatedOperation):
        method = getattr(type(operation), "to_matrix", None)
        return not operation.num_clbits and (
            (bare and hasattr(operation, "__array__"))
            or (callable(method) and method is not AnnotatedOperation.to_matrix)
        )
    if not isinstance(operation, Instruction) or operation.is_parameterized():
        return False
    return _has_custom_matrix(operation, bare=bare) or (
        bare and _standard_gate_array_overridden(operation)
    )


def _custom_gate_unitary(operation: Any, *, bare: bool) -> Gate | None:
    if not _reads_custom_matrix(operation, bare=bare):
        return None
    if bare and hasattr(operation, "__array__"):
        matrix = Operator(operation).data
    else:
        try:
            matrix = operation.to_matrix()
        except QiskitError:
            return None
    if matrix is None:
        return None
    from numpy import errstate

    label = getattr(operation, "label", None)
    try:
        # The SDK checks unitarity by multiplying the candidate matrix.
        with errstate(over="raise", invalid="raise"):
            unitary = UnitaryGate(matrix, label=label)
    except FloatingPointError as exc:
        raise ValueError(f"{operation.name!r} matrix is not unitary") from exc
    if unitary.num_qubits != operation.num_qubits:
        raise ValueError(
            f"{operation.name!r} matrix does not match the instruction width"
        )
    if unitary.num_qubits:
        return unitary
    phase = unitary.to_matrix()[0, 0]
    return GlobalPhaseGate(atan2(phase.imag, phase.real), label=label)


def _normalize_annotation_base(base: Any, *, annotation_base: bool = True) -> Any:
    base = _normalize_annotation_phases(
        base, matrix_context="base" if annotation_base else None
    )
    return (
        _without_namesakes(base)
        if _needs_operation_expansion(base, matrix_base=annotation_base)
        else base
    )


def _dense_pauli_evolution(evolution: PauliEvolutionGate) -> Gate:
    """Use the effective Hamiltonian matrix when ordered powers need it."""
    generator = evolution.operator
    if isinstance(generator, list):
        generator = sum(generator[1:], start=generator[0])
    if isinstance(generator, SparseObservable):
        generator = SparsePauliOp.from_sparse_observable(generator)
    # The matrix will be dense for Operator.power anyway. Using the dense
    # exponential also avoids the sparse solver's conversions during expm.
    return HamiltonianGate(generator.to_matrix(), evolution.time)


def _normalize_annotation_phases(
    operation: Any,
    active: frozenset[int] = frozenset(),
    *,
    matrix_context: Literal["base", "instruction"] | None = None,
) -> Any:
    """Keep matrix and scalar-phase semantics before adding modifiers."""
    if matrix_context is not None:
        stored = _custom_gate_unitary(operation, bare=matrix_context == "base")
        if stored is not None:
            return stored
    if type(operation) is GlobalPhaseGate:
        angle = finite_phase_angle(operation.params[0])
        if angle is not None and abs(angle) >= tau:
            # Native synthesis may normalize a circuit header using binary64
            # tau. For large angles this changes the controlled unitary.
            principal = atan2(sin(angle), cos(angle))
            return GlobalPhaseGate(principal, label=operation.label)
        return operation
    if isinstance(operation, PauliEvolutionGate):
        return _balance_qdrift(operation)
    bounded = _bounded_rotation(operation)
    if bounded is not operation:
        return bounded
    if isinstance(operation, AnnotatedOperation):
        original = operation.base_op
        base = _normalize_annotation_phases(
            original,
            active,
            matrix_context="base" if _uses_sdk_annotation_matrix(operation) else None,
        )
        if base is not original:
            updated = AnnotatedOperation(base, operation.modifiers)
            if (
                matrix_context == "instruction"
                and isinstance(base, UnitaryGate)
                and updated.num_qubits <= _MAX_UNITARY_QUBITS
            ):
                # Native synthesis cannot always unroll an annotation inside
                # a definition that is itself about to receive modifiers.
                return UnitaryGate(Operator(updated).data)
            return updated
        return operation
    source = operation
    if isinstance(operation, ControlledGate):
        closed_state = (1 << operation.num_ctrl_qubits) - 1
        if operation.ctrl_state != closed_state:
            # The getter wraps an open definition with X gates, but the setter
            # takes a closed definition. Rewrite that underlying circuit.
            source = operation.copy()
            source.ctrl_state = closed_state
    body = _user_definition(source)
    if body is None or id(body) in active:
        return operation
    descendants = active | {id(body)}
    instructions = []
    changed = False
    for item in body.data:
        current = item.operation
        updated = _normalize_annotation_phases(
            current,
            descendants,
            matrix_context="instruction" if matrix_context is not None else None,
        )
        if updated is not current:
            item = item.replace(operation=updated)
            changed = True
        instructions.append(item)
    if not changed:
        return operation
    definition = body.copy_empty_like()
    for instruction in instructions:
        definition.append(instruction)
    result = operation.copy()
    result.definition = definition
    return result


def _bounded_rotation(operation: Any) -> Any:
    """Reduce native gate angles before basis translation combines them."""
    factors = _ROTATION_PERIOD_FACTORS.get(type(operation))
    if factors is None:
        return operation
    # A half-angle rotation has period 4π: adding 2π changes its matrix.
    angles = []
    changed = False
    for parameter, factor in zip(operation.params, factors, strict=True):
        angle = finite_phase_angle(parameter)
        if angle is not None and abs(angle) >= factor * tau:
            phase = angle / factor
            parameter = factor * atan2(sin(phase), cos(phase))
            changed = True
        angles.append(parameter)
    if not changed:
        return operation
    if type(operation) is MCPhaseGate:
        if not _uses_native_mcphase_definition(operation):
            return operation
        return MCPhaseGate(
            angles[0],
            operation.num_ctrl_qubits,
            label=operation.label,
            ctrl_state=operation.ctrl_state,
            _base_label=operation.base_gate.label,
        )
    return _rotation_with_angles(operation, *angles)


def _rotation_with_angles(operation: Any, *angles: float | ParameterExpression) -> Gate:
    """Retain the rotation class, label, and any intrinsic control state."""
    if isinstance(operation, ControlledGate):
        result: Gate = type(operation)(
            *angles, label=operation.label, ctrl_state=operation.ctrl_state
        )
    else:
        result = type(operation)(*angles, label=operation.label)
    return result


def _scalar_annotation_parts(
    operation: AnnotatedOperation,
) -> tuple[Any, list[InverseModifier | PowerModifier], list[ControlModifier]] | None:
    parts = _annotation_power_parts(operation)
    if parts is None:
        return None
    base, _, _ = parts
    if base.num_qubits == base.num_clbits == 0 and (
        type(base)
        in (
            GlobalPhaseGate,
            UnitaryGate,
            _DeferredScalarPhaseGate,
            *_UNCONDITIONAL_DEFINITIONS,
        )
        or _reads_custom_matrix(base, bare=True)
    ):
        return parts
    return None


def _known_scalar_angle(
    operation: Any, active: frozenset[int] = frozenset(), *, bare: bool
) -> Fraction | None:
    """Read the exact sum of angles in a bound, phase-only instruction."""
    if operation.num_qubits or operation.num_clbits:
        return None
    if type(operation) is UnitaryGate:
        matrix = Operator(operation)
        if not matrix.is_unitary():
            return None
        phase = matrix.data[0, 0]
        return Fraction(atan2(phase.imag, phase.real))
    stored = _custom_gate_unitary(operation, bare=bare)
    if stored is not None:
        operation = stored
    if type(operation) is GlobalPhaseGate:
        (raw,) = operation.params
        if isinstance(raw, int):
            return Fraction(raw)
        angle = finite_phase_angle(raw)
        return None if angle is None else Fraction(angle)
    if type(operation) not in (_DeferredScalarPhaseGate, *_UNCONDITIONAL_DEFINITIONS):
        return None
    if operation.is_parameterized():
        return None
    definition = _user_definition(operation)
    if (
        definition is None
        or id(definition) in active
        or definition.num_qubits
        or definition.num_clbits
    ):
        return None
    header = finite_phase_angle(definition.global_phase)
    if header is None:
        return None
    total = Fraction(header)
    path = active | {id(definition)}
    for instruction in definition.data:
        child = _known_scalar_angle(instruction.operation, path, bare=False)
        if child is None:
            return None
        total += child
    return total


def _scale_scalar_annotation(
    operation: AnnotatedOperation,
) -> Gate | AnnotatedOperation | None:
    """Evaluate a known scalar's powers before native matrix synthesis."""
    parts = _scalar_annotation_parts(operation)
    if parts is None:
        return None
    base, modifiers, controls = parts
    angle = _known_scalar_angle(base, bare=True)
    if angle is None:
        return None
    try:
        powers = [
            Fraction(-1 if isinstance(modifier, InverseModifier) else modifier.power)
            for modifier in modifiers
        ]
    except (TypeError, ValueError, OverflowError):
        return None
    amplification = prod(
        (max(Fraction(1), abs(power)) for power in powers), start=Fraction(1)
    )
    (phase,) = _principal_rotation_phases((angle,), powers, amplification)
    powered = GlobalPhaseGate(float(phase), label=getattr(base, "label", None))
    return AnnotatedOperation(powered, controls) if controls else powered


def _scalar_control_definition(
    operation: AnnotatedOperation,
    basis_gates: Sequence[str],
    *,
    in_control_flow: bool,
) -> QuantumCircuit | None:
    if (
        type(operation) is not AnnotatedOperation
        or type(operation.base_op) is not GlobalPhaseGate
    ):
        return None
    controls = operation.modifiers
    if not controls or not all(
        isinstance(control, ControlModifier) and control.num_ctrl_qubits > 0
        for control in controls
    ):
        return None
    angle = operation.base_op.params[0]
    width = operation.num_qubits
    if width == 1:
        (control,) = controls
        definition = QuantumCircuit(1)
        _append_single_control_phase(definition, angle, control.ctrl_state)
        return _normalize_basis_input(
            definition, basis_gates=basis_gates, in_control_flow=in_control_flow
        )
    finite = finite_phase_angle(angle)
    if finite is None:
        return None
    if not finite:
        return QuantumCircuit(width)
    if width > 2:
        return _projector_exponential_with_controls(0, -Fraction(finite), {}, controls)

    state = 0
    for control in controls:
        state = (state << control.num_ctrl_qubits) | control.ctrl_state
    if abs(finite) < 2 * float_info.min:
        # Binding a symbolic `angle / 2` in the CP definition can misround
        # subnormal angles. Supply its parity phases as numerics instead.
        return _two_control_phase_parity(finite / 2, state, scalar_phases=(finite,))
    definition = QuantumCircuit(2)
    # Expand the two bit tests as a constant, linear phases and their product.
    # This avoids adding X gates, whose basis translation can introduce a phase
    # error larger than the desired rotation.
    if state == 0:
        definition.append(GlobalPhaseGate(finite), [])
    if state == 0:
        definition.p(-finite, 0)
        definition.p(-finite, 1)
    elif state != 3:
        definition.p(finite, state >> 1)
        finite = -finite
    definition.cp(finite, 0, 1)
    return definition


def _two_control_phase_parity(
    half: float | ParameterExpression,
    state: int,
    *,
    scalar_phases: Sequence[float | ParameterExpression],
) -> QuantumCircuit:
    """Apply a phase to a two-bit control state using one-qubit phases and CX."""
    definition = QuantumCircuit(2)
    if state == 0:
        for angle in scalar_phases:
            definition.append(GlobalPhaseGate(angle), [])
    definition.p(half if state & 1 else -half, 0)
    definition.p(half if state & 2 else -half, 1)
    definition.cx(0, 1)
    definition.p(-half if state in (0, 3) else half, 1)
    definition.cx(0, 1)
    return definition


def validate_transpiler_settings(
    cfg: MultiQPUConfig, *, layout_method: str | None = None
) -> None:
    """Check the config's transpiler settings name things Qiskit has.

    ``MultiQPUConfig`` checks only that they are non-empty strings; Qiskit
    rejects an unknown layout or routing plugin, a basis gate it does not
    define, or a basis gate on other than one or two qubits next to a coupling
    map -- which every QuPort pipeline routes on -- but only once ``transpile``
    runs, after partitioning. This applies the same rules up front, read from
    Qiskit's own registries, so what passes here is what ``transpile`` accepts.
    Pass ``layout_method`` when the pipeline fixes its own layout stage.
    """
    for stage, method in (
        ("layout", cfg.layout_method if layout_method is None else layout_method),
        ("routing", cfg.routing_method),
    ):
        available = list_stage_plugins(stage)
        if method not in available:
            raise ValueError(
                f"{stage}_method {method!r} is not a Qiskit {stage} plugin; "
                f"choose one of: {', '.join(available)}"
            )
    standard = get_standard_gate_name_mapping()
    for gate in cfg.basis_gates:
        if gate in CONTROL_FLOW_OP_NAMES:
            continue
        operation = standard.get(gate)
        if operation is None:
            raise ValueError(
                f"basis_gates entry {gate!r} is not a standard Qiskit gate"
            )
        if operation.num_qubits not in (1, 2):
            raise ValueError(
                f"basis_gates entry {gate!r} acts on {operation.num_qubits} qubits; "
                "Qiskit routes on a coupling map only with gates on one or two"
            )


def _route_globally(
    qc: QuantumCircuit,
    cfg: MultiQPUConfig,
    arch: MultiQPUArchitecture,
    coupling: CouplingMap,
    initial_layout: Sequence[int],
    seed: int | None,
) -> QuantumCircuit:
    """Route ``qc`` on the whole machine, explaining a disconnected one.

    Global routing can only move state along coupling-map edges, so a gate
    whose operands sit in parts of the machine no path joins -- with no comm
    ports, or an interconnect that leaves QPUs unreachable -- cannot be routed,
    and Qiskit usually raises an error. It can also return a circuit with an
    unrouted gate inside a control-flow block. Check the emitted physical
    operands after optimization, so a gate Qiskit removed or a block that
    acts on each side independently is accepted. Disconnected gates raise
    ``ValueError`` naming the QPUs. A known SABRE failure on Qiskit 2.0
    releases before 2.0.3 also gets a version-specific diagnostic.
    The distributed compiler handles the same machine: it schedules such
    operations as unschedulable rather than routing them.
    """
    if not qc.num_qubits:
        validate_transpiler_settings(cfg)
        # Routing has no quantum state to place. On some Qiskit versions SABRE
        # drops operations from zero-qubit circuits, or fails on a zero-wire target.
        mapped = qc.copy()
        if arch.n_phys:
            registers = (*mapped.qregs, *mapped.cregs)
            name = _fresh_register_name("q", (reg.name for reg in registers))
            mapped.add_register(QuantumRegister(arch.n_phys, name))
            idle_positions = dict(zip(mapped.qubits, range(arch.n_phys)))
            mapped._layout = TranspileLayout(
                initial_layout=Layout(idle_positions),
                input_qubit_mapping=idle_positions,
                final_layout=None,
                _input_qubit_count=0,
                _output_qubit_list=mapped.qubits,
            )
        return mapped

    if _unreachable_interaction(qc, initial_layout, arch, coupling) is not None:
        # Native routing visits every authored block. Remove work that cannot
        # execute before asking it to route on disconnected components.
        qc = _prune_unreachable_routing_work(qc)

    # Qiskit's routing stage can swap two final measurements into one bit.
    held, order_label = _hold_measurement_order(qc)
    cause: BaseException | None
    try:
        routed = _route_keeping_order(
            held,
            order_label=order_label,
            coupling_map=coupling,
            initial_layout=list(initial_layout),
            basis_gates=list(cfg.basis_gates),
            optimization_level=cfg.optimization_level,
            layout_method=cfg.layout_method,
            routing_method=cfg.routing_method,
            seed_transpiler=_transpiler_seed(seed),
        )
    except BaseException as exc:
        # Qiskit reports disconnected operands as a TranspilerError, except
        # that its SABRE router panics instead on a control-flow block whose
        # gates span the gap; either way the reason is looked for.
        disconnected = isinstance(exc, TranspilerError) and "disconnected" in str(exc)
        if not (disconnected or _is_rust_panic(exc)):
            raise
        qpus = _unreachable_interaction(qc, initial_layout, arch, coupling)
        if qpus is None:
            raise
        cause = exc
    else:
        qpus = _unreachable_interaction(
            routed, range(routed.num_qubits), arch, coupling
        )
        if qpus is None:
            return _release_order_barriers(routed, order_label)
        cause = None
    raise ValueError(
        f"global routing cannot connect QPUs {qpus}: no inter-QPU path "
        "joins them (comm_qubits_per_qpu=0 or a disconnected "
        "inter_topology); compile_distributed schedules such operations "
        "as unschedulable instead"
    ) from cause


def _prune_unreachable_routing_work(circuit: QuantumCircuit) -> QuantumCircuit:
    """Clear dead instructions while preserving control headers."""
    instructions = []
    changed = False
    for item in _scope_until_loop_exit(circuit):
        operation = item.operation
        if type(operation) in (BoxOp, ForLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp):
            stock = cast(ControlFlowOp, operation)
            blocks = stock.blocks
            if type(stock) in (IfElseOp, SwitchCaseOp):
                reachable = _reachable_control_blocks(stock)
            else:
                reachable = () if _is_inactive_control(stock) else blocks
            reachable_ids = {id(block) for block in reachable}
            updated = []
            for block in blocks:
                if id(block) in reachable_ids:
                    updated.append(_prune_unreachable_routing_work(block))
                else:
                    updated.append(block.copy_empty_like() if block.data else block)
            if any(old is not new for old, new in zip(blocks, updated, strict=True)):
                replacement = stock.replace_blocks(updated)
                replacement.label = stock.label
                if isinstance(stock, ForLoopOp):
                    _carry_unused_uint_loop_declaration(stock, replacement)
                item = item.replace(operation=replacement)
                changed = True
        instructions.append(item)
    if not changed and len(instructions) == len(circuit.data):
        return circuit
    out = circuit.copy_empty_like()
    out.data = instructions
    return out


def _unreachable_interaction(
    qc: QuantumCircuit,
    layout: Sequence[int],
    arch: MultiQPUArchitecture,
    coupling: CouplingMap,
) -> list[int] | None:
    """The QPUs of a gate whose operands no coupling-map path joins, if any.

    Gates inside control-flow blocks count too, on the qubits their block
    is applied to; a block itself is not an interaction.
    """
    if coupling.is_connected():
        return None

    parent = list(range(arch.n_phys))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for u, v in coupling.get_edges():
        parent[find(u)] = find(v)

    def visit(
        circuit: QuantumCircuit, physical_of: Mapping[Any, int]
    ) -> list[int] | None:
        for instruction in circuit.data:
            operation = instruction.operation
            if isinstance(operation, ControlFlowOp):
                for block in operation.blocks:
                    inner = {
                        block_qubit: physical_of[qubit]
                        for block_qubit, qubit in zip(block.qubits, instruction.qubits)
                    }
                    found = visit(block, inner)
                    if found is not None:
                        return found
                continue
            # A loop's break or continue spans the loop's qubits but couples none.
            if (
                len(instruction.qubits) < 2
                or getattr(operation, "_directive", False)
                or isinstance(operation, (BreakLoopOp, ContinueLoopOp))
            ):
                continue
            physical = [physical_of[qubit] for qubit in instruction.qubits]
            if len({find(p) for p in physical}) > 1:
                return sorted({arch.qpu_of_phys(p) for p in physical})
        return None

    return visit(qc, dict(zip(qc.qubits, layout)))


def map_and_transpile(
    qc: QuantumCircuit,
    cfg: MultiQPUConfig,
    latency: LatencyModel | None = None,
    seed: int | None = None,
    strategy: str = "balanced",
    temporal_decay: float | None = None,
) -> MapResult:
    """End-to-end pipeline: partition -> initial layout -> transpile -> metrics -> cost.

    Parameters
    ----------
    qc:
        Input circuit (logical qubits).
    cfg:
        Multi-QPU architecture + transpiler configuration.
    latency:
        Cost model for latency estimation.
    seed:
        Random seed for reproducibility (partition refinement, SABRE).
    strategy:
        Partitioning strategy:
        - "balanced": balanced greedy partition + local refinement (recommended baseline)
        - "cluster" : heavy-edge clustering baseline
        - "tpccap"    : topology+port+congestion aware partitioner (novel)
        - "tpccap_sa" : TPCCAP + simulated annealing refinement (best)
        - "ebit"      : TPCCAP-SA minimising hop-scaled e-bit demand instead of
          cut weight, i.e. the EPR pairs left after communication aggregation
    temporal_decay:
        Interaction weighting for the topology-aware strategies, matching the
        argument of the same name on :func:`quport.compiler.compile_distributed`.
        A value in (0, 1) emphasises earlier two-qubit gates; ``1.0`` is plain
        interaction counts. It applies to ``tpccap``, ``tpccap_sa`` and ``ebit``
        alike, so a run isolates the annealing rather than also changing the
        objective's inputs.

        Leaving it as ``None`` keeps the historical per-strategy behaviour, in
        which ``tpccap`` uses uniform counts while ``tpccap_sa`` and ``ebit``
        use a decay of 0.98. That default is preserved so existing benchmark
        numbers do not move, but it means the strategies differ in more than the
        search; pass an explicit value to compare them on equal terms.

    Returns
    -------
    MapResult
    """
    latency = LatencyModel() if latency is None else latency
    if seed is not None:
        seed = validate_nonnegative_integral(seed, label="seed")

    # Building the architecture validates the config's integer fields, which
    # the capacity check below would otherwise trip over as a TypeError.
    arch = MultiQPUArchitecture(cfg)
    _require_circuit_capacity(qc.num_qubits, arch)
    _require_mapping_strategy(strategy)

    effective_decay = None
    if strategy in _TOPOLOGY_AWARE_STRATEGIES and temporal_decay is not None:
        effective_decay = validate_temporal_decay(
            temporal_decay, label="temporal_decay"
        )
    elif strategy in ("tpccap_sa", "ebit"):
        effective_decay = 0.98
    coupling = arch.build_coupling_map()

    # Step 0: translate into basis (removes CY, etc.)
    qc_basis = _translate_to_basis(qc, cfg.basis_gates, seed)

    # Step 1: extract interaction weights for partitioning
    t0 = time.perf_counter()
    weights: Mapping[tuple[int, int], float]
    if effective_decay is not None and effective_decay < 1.0:
        weights = extract_temporal_twoq_weights(qc_basis, decay=effective_decay)
    else:
        weights = extract_twoq_weights(qc_basis)
    capacity = cfg.capacity_per_qpu()

    partition_diag: PartitionDiagnostics | None = None
    comm_mode = "topk"

    if strategy == "balanced":
        pres: PartitionResult = balanced_greedy_partition(
            n=qc_basis.num_qubits,
            weights=weights,
            n_qpus=cfg.n_qpus,
            capacity=capacity,
            seed=seed,
        )
        part = pres.part
        cut = pres.cut
        comm_mode = "topk"

    elif strategy == "tpccap":
        sp = arch.qpu_shortest_paths()
        pres, diag = tpccap_partition(
            n=qc_basis.num_qubits,
            weights=weights,
            n_qpus=cfg.n_qpus,
            capacity=capacity,
            comm_ports_per_qpu=max(0, cfg.comm_qubits_per_qpu),
            sp=sp,
            seed=seed,
        )
        part = pres.part
        cut = pres.cut
        partition_diag = diag
        comm_mode = "diverse"

    elif strategy == "tpccap_sa":
        sp = arch.qpu_shortest_paths()
        # time-decayed weights often improve early remote behavior on random circuits
        pres, diag, _anneal = tpccap_sa_partition(
            n=qc_basis.num_qubits,
            weights=weights,
            n_qpus=cfg.n_qpus,
            capacity=capacity,
            comm_ports_per_qpu=max(0, cfg.comm_qubits_per_qpu),
            sp=sp,
            seed=seed,
        )
        part = pres.part
        cut = pres.cut
        partition_diag = diag
        comm_mode = "diverse"

    elif strategy == "ebit":
        sp = arch.qpu_shortest_paths()
        # The same objective `compile_distributed` uses for this strategy,
        # penalty rescaling included, so `quport map/bench/sweep --strategy ebit`
        # measure the strategy the rest of QuPort calls by that name.
        pres, diag, _anneal = ebit_partition(
            n=qc_basis.num_qubits,
            weights=weights,
            n_qpus=cfg.n_qpus,
            capacity=capacity,
            comm_ports_per_qpu=max(0, cfg.comm_qubits_per_qpu),
            sp=sp,
            packets=build_distributable_packets(qc_basis),
            seed=seed,
        )
        part = pres.part
        cut = pres.cut
        partition_diag = diag
        comm_mode = "diverse"

    else:  # cluster
        part = heavy_edge_clustering_partition(
            n=qc_basis.num_qubits,
            weights=weights,
            n_qpus=cfg.n_qpus,
            capacity=capacity,
        )
        cut = 0
        for (i, j), w in weights.items():
            if part[i] != part[j]:
                cut += w
        comm_mode = "topk"

    hints = compute_layout_hints(qc_basis, arch, part, comm_mode=comm_mode)
    mapping_time = time.perf_counter() - t0

    # Step 2: transpile on the global coupling map using SABRE
    t1 = time.perf_counter()
    mapped = _route_globally(qc_basis, cfg, arch, coupling, hints.initial_layout, seed)
    transpile_time = time.perf_counter() - t1

    metrics = compute_metrics(mapped, arch)
    cost = estimate_cost(metrics, latency)

    return MapResult(
        mapped_circuit=mapped,
        cfg=cfg,
        partition=part,
        partition_cut=cut,
        strategy=strategy,
        partition_diagnostics=partition_diag,
        mapping_time_s=mapping_time,
        transpile_time_s=transpile_time,
        metrics=metrics,
        cost=cost,
    )


def transpile_baseline(
    qc: QuantumCircuit,
    cfg: MultiQPUConfig,
    latency: LatencyModel | None = None,
    seed: int | None = None,
) -> MapResult:
    """Baseline: translate to basis, place logical qubit ``i`` on physical qubit
    ``i``, and let the transpiler route (no partition hints).

    The identity layout is deliberate -- it is deterministic and exposes the
    inter-QPU penalty an unpartitioned placement pays -- so ``cfg.layout_method``
    does not apply: Qiskit skips its layout stage when given an initial layout.
    """
    latency = LatencyModel() if latency is None else latency
    if seed is not None:
        seed = validate_nonnegative_integral(seed, label="seed")

    # Building the architecture validates the config's integer fields, which
    # the capacity check below would otherwise trip over as a TypeError.
    arch = MultiQPUArchitecture(cfg)
    _require_circuit_capacity(qc.num_qubits, arch)

    coupling = arch.build_coupling_map()
    qc_basis = _translate_to_basis(qc, cfg.basis_gates, seed)

    # Optional: initial layout = identity (logical i -> physical i)
    # This baseline is deterministic and exposes inter-QPU penalties.
    init_layout = naive_layout(qc_basis.num_qubits)

    t0 = time.perf_counter()
    mapped = _route_globally(qc_basis, cfg, arch, coupling, init_layout, seed)
    t1 = time.perf_counter()

    metrics = compute_metrics(mapped, arch)
    cost = estimate_cost(metrics, latency)

    return MapResult(
        mapped_circuit=mapped,
        cfg=cfg,
        partition=[arch.qpu_of_phys(physical) for physical in init_layout],
        partition_cut=-1.0,
        strategy="baseline",
        partition_diagnostics=None,
        mapping_time_s=0.0,
        transpile_time_s=t1 - t0,
        metrics=metrics,
        cost=cost,
    )


def random_benchmark_circuit(
    n_logical: int,
    depth: int,
    seed: int,
) -> QuantumCircuit:
    """Random circuit generator suitable for mapping benchmarks."""
    n_logical_value = validate_nonnegative_integral(n_logical, label="n_logical")
    depth_value = validate_nonnegative_integral(depth, label="depth")
    seed_value = validate_nonnegative_integral(seed, label="seed")
    if n_logical_value == 0:
        # Qiskit's generator rejects zero qubits with an unrelated error about
        # its operand distribution; the empty circuit is what was asked for,
        # and every pipeline handles it.
        return QuantumCircuit(0)
    return random_circuit(
        num_qubits=n_logical_value,
        depth=depth_value,
        max_operands=2,
        measure=False,
        seed=seed_value,
    )


def benchmark_random_circuits(
    cfg: MultiQPUConfig,
    n_logical: int,
    depth: int,
    trials: int,
    seed: int = 0,
    latency: LatencyModel | None = None,
    out_csv: str | None = None,
    strategies: Sequence[str] = ("baseline", "balanced", "tpccap"),
) -> list[BenchmarkRow]:
    """Run a benchmark over multiple random circuits and write results to CSV.

    Parameters
    ----------
    strategies:
        Any subset of:
        - "baseline": identity-ish initial layout + SABRE routing
        - "balanced": QuPort baseline partitioner
        - "cluster": heavy-edge clustering partitioner
        - "tpccap": QuPort novel partitioner (topology+port+congestion aware)
        - "tpccap_sa": TPCCAP plus simulated-annealing refinement
        - "ebit": TPCCAP-SA driven by e-bit demand after aggregation

    Notes
    -----
    The CSV is deliberately numeric-friendly. The column `method` encodes:
        baseline=0, balanced=1, tpccap=2, tpccap_sa=3, cluster=4, ebit=5
    and the column `strategy` stores the string name for readability.
    """
    latency = LatencyModel() if latency is None else latency
    rows: list[BenchmarkRow] = []
    if out_csv is not None:
        out_csv = _validate_out_csv(out_csv)

    n_logical_value = validate_nonnegative_integral(n_logical, label="n_logical")
    depth_value = validate_nonnegative_integral(depth, label="depth")
    trials_value = validate_nonnegative_integral(trials, label="trials")
    seed_value = validate_nonnegative_integral(seed, label="seed")

    selected_strategies = _validate_strategy_sequence(
        strategies, label="benchmark strategies"
    )
    if trials_value:
        _require_circuit_capacity(n_logical_value, MultiQPUArchitecture(cfg))

    fieldnames = [
        "trial",
        "seed",
        "method",
        "strategy",
        "swaps",
        "remote_2q",
        "depth",
        "size",
        "cost_total",
        "cost_local",
        "cost_remote",
        "mapping_time_s",
        "transpile_time_s",
    ]

    # Preserve the historical CSV spelling when every seed in the run fits
    # exactly in a float. Use integers throughout a larger run so that reading
    # the seed column back does not round the seeds needed to reproduce it.
    float_seeds = seed_value + trials_value - 1 <= 2**53
    for t in range(trials_value):
        s = seed_value + t
        qc = random_benchmark_circuit(n_logical_value, depth_value, s)

        results: list[tuple[str, MapResult]] = []
        for strategy_name in selected_strategies:
            if strategy_name == "baseline":
                result = transpile_baseline(qc, cfg, latency=latency, seed=s)
            else:
                result = map_and_transpile(
                    qc, cfg, latency=latency, seed=s, strategy=strategy_name
                )
            results.append((strategy_name, result))

        for strat, r in results:
            rows.append(
                {
                    "trial": float(t),
                    "seed": float(s) if float_seeds else s,
                    "method": _BENCHMARK_METHOD_IDS[strat],
                    "strategy": strat,
                    "swaps": float(r.metrics.swaps),
                    "remote_2q": float(r.metrics.remote_2q),
                    "depth": float(r.metrics.depth),
                    "size": float(r.metrics.size),
                    "cost_total": float(r.cost.total),
                    "cost_local": float(r.cost.local),
                    "cost_remote": float(r.cost.remote),
                    "mapping_time_s": float(r.mapping_time_s),
                    "transpile_time_s": float(r.transpile_time_s),
                }
            )

    if out_csv is not None:
        with open_text_output(Path(out_csv), newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return rows


def sweep_topologies(
    n_logical: int,
    depth: int,
    trials: int,
    seed: int,
    out_csv: str,
    intra_topologies: Sequence[IntraTopology] = ("clique", "line", "ring"),
    inter_topologies: Sequence[InterTopology] = ("switch", "ring", "degree_d", "clos"),
    comm_ports: Sequence[int] = (1, 2),
    compute_per_qpu: int = 8,
    n_qpus: int = 10,
    inter_degree: int = 2,
    strategies: Sequence[str] = ("baseline", "balanced", "tpccap"),
) -> None:
    """Sweep multiple topology settings; write summary CSV."""
    out_csv = _validate_out_csv(out_csv)
    n_logical_value = validate_nonnegative_integral(n_logical, label="n_logical")
    depth_value = validate_nonnegative_integral(depth, label="depth")
    trials_value = validate_nonnegative_integral(trials, label="trials")
    seed_value = validate_nonnegative_integral(seed, label="seed")
    compute_per_qpu_value = validate_nonnegative_integral(
        compute_per_qpu, label="compute_per_qpu"
    )
    n_qpus_value = _validate_positive_int(n_qpus, label="n_qpus")
    inter_degree_value = validate_nonnegative_integral(
        inter_degree, label="inter_degree"
    )
    intra_values = _validate_string_sequence(
        intra_topologies, label="intra_topologies", allowed=get_args(IntraTopology)
    )
    inter_values = _validate_string_sequence(
        inter_topologies, label="inter_topologies", allowed=get_args(InterTopology)
    )
    comm_port_values = _validate_nonnegative_int_sequence(
        comm_ports, label="comm_ports"
    )
    selected_strategies = _validate_strategy_sequence(
        strategies, label="sweep strategies"
    )

    latency = LatencyModel()
    summary: list[SweepSummaryRow] = []

    for intra in intra_values:
        for inter in inter_values:
            for ports in comm_port_values:
                cfg = MultiQPUConfig(
                    n_qpus=n_qpus_value,
                    compute_qubits_per_qpu=compute_per_qpu_value,
                    comm_qubits_per_qpu=ports,
                    intra_topology=intra,
                    inter_topology=inter,
                    inter_degree=inter_degree_value,
                )
                if n_logical_value > cfg.total_physical_qubits():
                    continue

                try:
                    rows = benchmark_random_circuits(
                        cfg=cfg,
                        n_logical=n_logical_value,
                        depth=depth_value,
                        trials=trials_value,
                        seed=seed_value,
                        latency=latency,
                        out_csv=None,
                        strategies=selected_strategies,
                    )
                except ValueError as exc:
                    # Most often a machine global routing cannot connect --
                    # with no comm ports, say -- which only a circuit that
                    # needs a path between its QPUs runs into.
                    raise ValueError(
                        f"sweep setting (intra={intra}, inter={inter}, "
                        f"ports={ports}): {exc}"
                    ) from exc

                rows_snapshot = list(rows)
                intra_id = intra
                inter_id = inter
                ports_count = ports

                def agg(
                    strategy_name: str,
                    *,
                    rows_snapshot: list[BenchmarkRow] = rows_snapshot,
                    intra_id: str = intra_id,
                    inter_id: str = inter_id,
                    ports_count: int = ports_count,
                ) -> SweepSummaryRow:
                    method = _BENCHMARK_METHOD_IDS[strategy_name]
                    rs = [r for r in rows_snapshot if r["strategy"] == strategy_name]

                    def mean(k: str) -> float:
                        return sum(float(r[k]) for r in rs) / max(1, len(rs))

                    def median(k: str) -> float:
                        """Median alongside the mean, because cost is heavily skewed.

                        A handful of hard random circuits can move the mean far
                        enough to reverse which strategy looks better while the
                        median points the other way; README.md quotes a measured
                        case. Reporting only the mean hides that.
                        """
                        values = sorted(float(r[k]) for r in rs)
                        if not values:
                            return 0.0
                        mid = len(values) // 2
                        if len(values) % 2:
                            return values[mid]
                        return (values[mid - 1] + values[mid]) / 2.0

                    return {
                        "intra": intra_id,
                        "inter": inter_id,
                        "ports": float(ports_count),
                        "method": method,
                        "swaps_mean": mean("swaps"),
                        "remote_2q_mean": mean("remote_2q"),
                        "depth_mean": mean("depth"),
                        "cost_mean": mean("cost_total"),
                        "cost_median": median("cost_total"),
                        "transpile_time_mean": mean("transpile_time_s"),
                    }

                # With no trials there is nothing to summarise: a row of zeros
                # would read as a measured zero cost. benchmark_random_circuits
                # writes only its header in the same case.
                if trials_value == 0:
                    continue
                for strategy_name in selected_strategies:
                    summary.append(agg(strategy_name))

    sweep_fieldnames = [
        "intra",
        "inter",
        "ports",
        "method",
        "swaps_mean",
        "remote_2q_mean",
        "depth_mean",
        "cost_mean",
        "cost_median",
        "transpile_time_mean",
    ]
    with open_text_output(Path(out_csv), newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sweep_fieldnames)
        writer.writeheader()
        writer.writerows(summary)
