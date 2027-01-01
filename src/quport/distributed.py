# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import ast
import base64
import hashlib
import json
import math
import operator
import os
import re
import shutil
import stat
import tokenize
from bisect import bisect_left
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from datetime import date
from fractions import Fraction
from functools import cache, partial
from io import StringIO
from itertools import accumulate, groupby, islice
from keyword import iskeyword
from pathlib import Path
from sys import float_info
from typing import Any, TypeAlias, cast

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import (
    AnnotatedOperation,
    Barrier,
    BoxOp,
    BreakLoopOp,
    CircuitInstruction,
    ClassicalRegister,
    Clbit,
    ContinueLoopOp,
    ControlFlowOp,
    ControlledGate,
    Delay,
    Duration,
    ForLoopOp,
    Gate,
    IfElseOp,
    Instruction,
    Measure,
    Parameter,
    ParameterExpression,
    ParameterVector,
    ParameterVectorElement,
    Qubit,
    Reset,
    Store,
    SwitchCaseOp,
    WhileLoopOp,
)
from qiskit.circuit._classical_resource_map import VariableMapper
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import (
    CASE_DEFAULT,
    condition_resources,
    get_control_flow_name_mapping,
)
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import (
    C3SXGate,
    CPhaseGate,
    CRXGate,
    CRYGate,
    CRZGate,
    CU1Gate,
    DiagonalGate,
    GlobalPhaseGate,
    MCPhaseGate,
    MCXGate,
    PauliGate,
    PermutationGate,
    PhaseGate,
    QFTGate,
    RC3XGate,
    RXGate,
    RXXGate,
    RYGate,
    RYYGate,
    RZGate,
    RZXGate,
    RZZGate,
    SwapGate,
    SXdgGate,
    UCRZGate,
    UnitaryGate,
)
from qiskit.dagcircuit import DAGCircuit
from qiskit.quantum_info import Clifford
from qiskit.transpiler import CouplingMap, Layout, Target, TranspileLayout
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.utils.control_flow import map_blocks

from quport._artifacts import (
    _same_output_entry,
    _stat_output_entry,
    open_text_output,
    verify_output_directory,
)
from quport._classical import (
    _SHIFT_OPERATORS,
    _WORD_BITS,
    _binary_index_value,
    _cast_index_value,
    _integral_float_index,
    _negated_index_value,
    _unused_uint_loop_declaration,
    _UnusedUintDeclaration,
    _valid_index_binary_types,
    iter_expression_wires,
)
from quport._phase import (
    _PHASE_FUNCTION_ALIASES,
    _QASM_PHASE_BINDING_COMMENTS,
    _DeferredControlledPhaseGate,
    _DeferredPhaseOperation,
    _DeferredPhaseProduct,
    _DeferredScalarPhaseGate,
    _PhaseBinding,
    _symbolic_phase_scale_loses_small_inputs,
    finite_phase_angle,
    split_numeric_phase,
    split_raw_phase,
)
from quport._qasm_binding import (
    _primitive_body,
    _prove_partial_numeric_binding,
    _raw_operation_signature,
)
from quport._qiskit_compat import (
    _assign_parameters_copy,
    _constant_boolean,
    _constant_branch_blocks,
    _detach_parameterized_blocks,
    _is_inactive_control,
    _may_exit_control_scope,
    _reachable_control_blocks,
    _report_legacy_sabre_scope_failure,
    _scope_until_loop_exit,
    _transpile_preserving_delay_precision,
    _transpile_preserving_unused_uint_declarations,
    _wide_si_duration,
)
from quport._validation import _is_integral_index
from quport.architecture import MultiQPUArchitecture
from quport.entanglement import (
    _MAX_UNITARY_QUBITS,
    _has_custom_matrix,
    is_directive,
    is_standard_gate,
    is_standard_namesake,
)

_PathLike: TypeAlias = str | os.PathLike[str]


def _validate_manifest_int(value: object, *, label: str) -> int:
    """Return a non-negative integer manifest field, rejecting bools."""
    if not _is_integral_index(value):
        raise ValueError(f"{label} must be an integer")
    out = int(value)
    if out < 0:
        raise ValueError(f"{label} must be non-negative")
    return out


def _validate_optional_manifest_int(value: object, *, label: str) -> int | None:
    """Return a non-negative integer manifest field, or None when unset."""
    if value is None:
        return None
    return _validate_manifest_int(value, label=label)


def _validate_manifest_sequence(value: object, *, label: str) -> Sequence[object]:
    """Return a sequence manifest field, rejecting string-like containers."""
    if isinstance(value, str | bytes | bytearray | memoryview) or not isinstance(
        value, Sequence
    ):
        raise ValueError(f"{label} must be a sequence")
    return value


def _json_safe_float(value: float) -> Any:
    """Represent finite floats directly and non-finite floats explicitly."""
    if math.isfinite(value):
        return value
    if math.isnan(value):
        label = "nan"
    elif value > 0:
        label = "inf"
    else:
        label = "-inf"
    return {"type": "float", "value": label}


def _enter_container(value: object, seen: set[int]) -> int:
    """Track containers so self-referential parameter structures fail clearly."""
    object_id = id(value)
    if object_id in seen:
        raise ValueError("remote operation parameters cannot contain cycles")
    seen.add(object_id)
    return object_id


class _JsonForm:
    """How :func:`_json_safe_value` writes what JSON has no form for. This
    one writes a manifest's text; another compares manifests."""

    def opaque(self, value: object) -> Any:
        """A value with no JSON form: its type and its text."""
        if isinstance(value, QuantumCircuit):
            # A control-flow body can address individual classical wires.
            # Selecting that display directly avoids a drawer warning.
            try:
                value_text = str(value.draw(output="text", cregbundle=False))
            except ValueError:
                # The text drawer cannot render some valid control-only gates.
                value_text = (
                    f"{value.num_qubits} qubits, {value.num_clbits} classical bits, "
                    f"{len(value.data)} instructions"
                )
        else:
            value_text = str(value)
        return {"type": type(value).__name__, "repr": value_text}

    def set_items(self, value: Set[object], items: list[Any]) -> Any:
        """A set, its items ordered by what they are written as: a value's
        ``repr`` can follow NumPy's print options, or hold a memory address."""
        items.sort(key=lambda item: json.dumps(item, sort_keys=True))
        return {"type": type(value).__name__, "items": items}

    def mapping_entries(self, entries: list[list[Any]]) -> Any:
        """A mapping whose keys cannot be represented in a JSON object."""
        return {"type": "mapping", "entries": entries}

    def array_item(self, value: np.ndarray, item: Any) -> Any:
        """The item of a single-element array."""
        return item

    def extended(self, value: np.longdouble | np.clongdouble, rounded: Any) -> Any:
        """An extended-precision number, rounded to its JSON representation."""
        return rounded


_WRITTEN = _JsonForm()


def _json_safe_mapping(
    value: Mapping[object, object], seen: set[int], form: _JsonForm
) -> Any:
    """Convert mappings while avoiding string-key collisions."""
    object_id = _enter_container(value, seen)
    try:
        converted: dict[str, Any] = {}
        entries: list[list[Any]] = []
        use_entries = False
        for key, item in value.items():
            safe_key = _json_safe_value(key, seen, form)
            safe_item = _json_safe_value(item, seen, form)
            entries.append([safe_key, safe_item])

            # JSON writes a string subclass as its underlying string, regardless
            # of any different hash or equality the subclass implements.
            if isinstance(key, str) and safe_key not in converted and not use_entries:
                converted[safe_key] = safe_item
            else:
                use_entries = True

        if not use_entries:
            return converted
        return form.mapping_entries(entries)
    finally:
        seen.remove(object_id)


def _json_safe_sequence(
    value: Sequence[object], seen: set[int], form: _JsonForm
) -> list[Any]:
    """Convert ordered containers to JSON arrays with cycle detection."""
    object_id = _enter_container(value, seen)
    try:
        return [_json_safe_value(item, seen, form) for item in value]
    finally:
        seen.remove(object_id)


def _json_safe_set(value: Set[object], seen: set[int], form: _JsonForm) -> Any:
    """Convert unordered containers deterministically without losing their type."""
    object_id = _enter_container(value, seen)
    try:
        return form.set_items(
            value, [_json_safe_value(item, seen, form) for item in value]
        )
    finally:
        seen.remove(object_id)


def _json_safe_value(
    value: object, seen: set[int] | None = None, form: _JsonForm = _WRITTEN
) -> Any:
    """Convert instruction metadata to a deterministic JSON-compatible value.

    Qiskit gate parameters are usually numbers or symbolic parameters, but custom
    instructions may carry richer metadata. This helper preserves JSON-native
    values, explicitly encodes non-finite/complex/bytes/container edge cases, and
    leaves sets and opaque objects to ``form``, which writes a set's items in a
    fixed order and an opaque object as its type and text.
    """
    active_seen = set() if seen is None else seen

    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, int):
        return int.__int__(value)
    if isinstance(value, float):
        return _json_safe_float(float.__float__(value))
    if isinstance(value, complex):
        return {
            "type": "complex",
            "real": _json_safe_float(value.real),
            "imag": _json_safe_float(value.imag),
        }
    if isinstance(value, bytes | bytearray | memoryview):
        raw = bytes(value)
        return {
            "type": type(value).__name__,
            "encoding": "base64",
            "data": base64.b64encode(raw).decode("ascii"),
        }
    if isinstance(value, Mapping):
        return _json_safe_mapping(value, active_seen, form)
    if isinstance(value, Set):
        return _json_safe_set(value, active_seen, form)
    if isinstance(value, Sequence) and not isinstance(value, str):
        return _json_safe_sequence(value, active_seen, form)

    # NumPy's extended precision has no Python type, so its item() gives it
    # back; JSON holds it as the double it rounds to.
    if isinstance(value, np.longdouble):
        return form.extended(value, _json_safe_float(float(value)))
    if isinstance(value, np.clongdouble):
        return form.extended(value, _json_safe_value(complex(value), active_seen, form))
    item = getattr(value, "item", None)
    if callable(item):
        try:
            plain = item()
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            # An array's one element can be an array, held one level down;
            # anything else whose item() is of its own kind has no plainer form.
            if plain is not value and (
                isinstance(value, np.ndarray) or type(plain) is not type(value)
            ):
                object_id = _enter_container(value, active_seen)
                try:
                    converted = _json_safe_value(plain, active_seen, form)
                    if isinstance(value, np.ndarray):
                        return form.array_item(value, converted)
                    return converted
                finally:
                    active_seen.remove(object_id)

    return form.opaque(value)


@dataclass(frozen=True)
class RemoteOp:
    """A remote (inter-QPU) operation placeholder: two-qubit, or wider."""

    name: str
    q0_phys: int
    q1_phys: int
    qpu0: int
    qpu1: int
    params: tuple[Any, ...]
    clbits: tuple[int, ...]
    index: int  # global instruction index

    # Position of this operation's marker barrier among all barriers of the
    # named QPU's local program.  Barriers are the only thing an emitted QASM
    # file carries to say *where* a remote operation belongs, and a routed
    # program may list them in a different order than the manifest -- barriers
    # on disjoint qubits commute, so rebuilding the circuit from its DAG can
    # reorder them.  Pairing by position is therefore wrong; these fields make
    # the pairing explicit.
    qpu0_marker: int | None = None
    qpu1_marker: int | None = None

    # Every operand, in operand order, as (QPU, physical qubit). The endpoints
    # above name only the first operand and the first one on another QPU; an
    # operation on three or more qubits has more, and applying it takes them
    # all. Empty when not recorded.
    operands: tuple[tuple[int, int], ...] = ()
    # Every QPU the operation involves, as (QPU, marker position), in the order
    # the QPUs first appear among the operands. An operation on three or more
    # qubits can involve more QPUs than its two endpoints, and it runs only
    # once its marker leads on each of them. Empty when not recorded.
    markers: tuple[tuple[int, int], ...] = ()
    # Integrity metadata for classical control, including nested conditions.
    # Required for typed loops. The mapped circuit supplies executable bodies.
    control: dict[str, Any] | None = None
    # Pre-routing physical qubits, in the same operand order as ``operands``.
    # Control block bodies may have a different formal wire order after reload.
    source_operands: tuple[int, ...] = ()
    # Position without scalar gates. A QASM importer can fold those gates into
    # the circuit's global phase or extract a small offset as a scalar gate.
    index_without_phases: int | None = None
    # Exact portable definition of a custom gate, when available.
    definition_sha256: str | None = None
    # Source and emitted input names used in a symbolically parameterized gate.
    qasm_input_aliases: dict[str, str] | None = None
    # Portable body component of a native unitary definition digest.
    unitary_body_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a stable, JSON-safe representation of this remote operation."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("remote operation name must be a non-empty string")

        q0_phys = _validate_manifest_int(self.q0_phys, label="remote operation q0_phys")
        q1_phys = _validate_manifest_int(self.q1_phys, label="remote operation q1_phys")
        qpu0 = _validate_manifest_int(self.qpu0, label="remote operation qpu0")
        qpu1 = _validate_manifest_int(self.qpu1, label="remote operation qpu1")
        index = _validate_manifest_int(self.index, label="remote operation index")
        if q0_phys == q1_phys:
            raise ValueError("remote operation physical qubits must be distinct")
        if qpu0 == qpu1:
            raise ValueError("remote operation QPUs must be distinct")

        digest = _manifest_definition_digest(self.definition_sha256)
        unitary_width = _remote_unitary_width(self) if digest is not None else 0
        arguments = _validate_manifest_sequence(
            self.params, label="remote operation params"
        )
        if self.name in get_control_flow_name_mapping():
            arguments = _packed_control_parameters(arguments)
        if digest is not None:
            arguments = tuple(map(_closed_gate_parameter, arguments))
            if (
                unitary_width
                and len(arguments) == 1
                and isinstance(matrix := arguments[0], np.ndarray)
                and matrix.shape == (1 << unitary_width, 1 << unitary_width)
            ):
                arguments = (matrix.tolist(),)
        elif (
            self.name == "permutation"
            and len(arguments) == 1
            and isinstance(array := arguments[0], np.ndarray)
            and array.ndim == 1
            and (pattern := _saved_permutation_pattern(arguments, len(array)))
            is not None
        ):
            # Keep the historical ndarray record but write every index, even
            # when NumPy's global display options abbreviate or format arrays.
            arguments = (
                {"type": "ndarray", "repr": f"[{' '.join(map(str, pattern))}]"},
            )
        params = _json_safe_sequence(
            tuple(map(_gate_argument_manifest_value, arguments)), set(), _WRITTEN
        )
        clbits = [
            _validate_manifest_int(clbit, label="remote operation clbit index")
            for clbit in _validate_manifest_sequence(
                self.clbits, label="remote operation clbits"
            )
        ]
        qpu0_marker = _validate_optional_manifest_int(
            self.qpu0_marker, label="remote operation qpu0_marker"
        )
        qpu1_marker = _validate_optional_manifest_int(
            self.qpu1_marker, label="remote operation qpu1_marker"
        )
        operands = _validate_manifest_pairs(self.operands, label="operands")
        if operands:
            if len({phys for _, phys in operands}) != len(operands):
                raise ValueError("remote operation operands must be distinct qubits")
            second = next(((q, p) for q, p in operands if q != qpu0), None)
            if operands[0] != (qpu0, q0_phys) or second != (qpu1, q1_phys):
                raise ValueError(
                    "remote operation operands must start with (qpu0, q0_phys) "
                    "and hold (qpu1, q1_phys) as their first operand on another QPU"
                )
        markers = _validate_manifest_pairs(self.markers, label="markers")
        if markers:
            marker_of = dict(markers)
            if len(marker_of) != len(markers):
                raise ValueError("remote operation markers must name each QPU once")
            if operands and list(marker_of) != list(
                dict.fromkeys(qpu for qpu, _ in operands)
            ):
                raise ValueError(
                    "remote operation markers must name the operands' QPUs, in "
                    "the order they first appear"
                )
            for qpu, marker, field in (
                (qpu0, qpu0_marker, "qpu0_marker"),
                (qpu1, qpu1_marker, "qpu1_marker"),
            ):
                if qpu not in marker_of or (
                    marker is not None and marker_of[qpu] != marker
                ):
                    raise ValueError(
                        f"remote operation markers must agree with {field}"
                    )
        payload = {
            "name": self.name,
            "q0_phys": q0_phys,
            "q1_phys": q1_phys,
            "qpu0": qpu0,
            "qpu1": qpu1,
            "params": params,
            "clbits": clbits,
            "index": index,
            "qpu0_marker": qpu0_marker,
            "qpu1_marker": qpu1_marker,
            "operands": [{"qpu": qpu, "phys": phys} for qpu, phys in operands],
            "markers": [{"qpu": qpu, "marker": marker} for qpu, marker in markers],
        }
        if self.control is not None:
            if not isinstance(self.control, dict) or any(
                not isinstance(key, str) for key in self.control
            ):
                raise ValueError(
                    "remote operation control must be an object with string keys"
                )
            payload["control"] = _json_safe_value(self.control)
        if source_operands := _manifest_source_operands(self):
            payload["source_operands"] = source_operands
        index_without_phases = _manifest_index_without_phases(self, index)
        if index_without_phases is not None:
            payload["index_without_phases"] = index_without_phases
        if digest is not None:
            payload["definition_sha256"] = digest
        if self.unitary_body_sha256 is not None:
            unitary_body = _manifest_unitary_body_digest(
                self, digest, _manifest_unitary_matrix(self.params, width=unitary_width)
            )
            payload["unitary_body_sha256"] = unitary_body
        if aliases := _manifest_qasm_input_aliases(self.qasm_input_aliases):
            payload["qasm_input_aliases"] = aliases
        return payload


def _manifest_definition_digest(
    value: object, *, field: str = "definition_sha256"
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"remote operation {field} must be a SHA-256 hex digest")
    return value


def _remote_unitary_width(operation: RemoteOp) -> int:
    """Read an explicit matrix width, or the historical two-wire spelling."""
    if operation.unitary_body_sha256 is None:
        return 2 if operation.name == "unitary" else 0
    width = len(_validate_manifest_sequence(operation.operands, label="operands")) or 2
    return width if 2 <= width <= _MAX_UNITARY_QUBITS else 0


def _manifest_unitary_body_digest(
    operation: RemoteOp, definition: str | None, matrix: np.ndarray | None
) -> str | None:
    body = _manifest_definition_digest(
        operation.unitary_body_sha256, field="unitary_body_sha256"
    )
    if body is not None and (definition is None or matrix is None):
        raise ValueError(
            "remote operation unitary_body_sha256 requires a unitary matrix "
            "matching the operand count and definition_sha256"
        )
    return body


def _closed_gate_parameter(value: object) -> object:
    """Recover a bound real angle without rounding through its display text."""
    if isinstance(value, ParameterExpression) and not value.parameters:
        try:
            angle = float(value)
        except (ArithmeticError, TypeError, ValueError):
            return value
        if math.isfinite(angle):
            return angle
    return value


def _manifest_index_without_phases(op: RemoteOp, index: int) -> int | None:
    offset = _validate_optional_manifest_int(
        op.index_without_phases, label="remote operation index_without_phases"
    )
    if offset is not None and offset > index:
        raise ValueError("remote operation index_without_phases must not exceed index")
    return offset


def _manifest_source_operands(op: RemoteOp) -> list[int]:
    source = [
        _validate_manifest_int(value, label="remote operation source_operands qubit")
        for value in _validate_manifest_sequence(
            op.source_operands, label="remote operation source_operands"
        )
    ]
    if source:
        if len(set(source)) != len(source):
            raise ValueError(
                "remote operation source_operands must name distinct qubits"
            )
        operands = _validate_manifest_sequence(
            op.operands, label="remote operation operands"
        )
        if len(source) != len(operands) or op.control is None:
            raise ValueError(
                "remote operation source_operands requires all routed operands "
                "and control metadata"
            )
    return source


def _validate_manifest_pairs(value: object, *, label: str) -> list[tuple[int, int]]:
    """Return a manifest field holding pairs of non-negative integers."""
    pairs: list[tuple[int, int]] = []
    for pair in _validate_manifest_sequence(value, label=f"remote operation {label}"):
        items = _validate_manifest_sequence(
            pair, label=f"each remote operation {label} entry"
        )
        if len(items) != 2:
            raise ValueError(f"each remote operation {label} entry must be a pair")
        pairs.append(
            (
                _validate_manifest_int(items[0], label=f"remote operation {label} QPU"),
                _validate_manifest_int(
                    items[1], label=f"remote operation {label} index"
                ),
            )
        )
    return pairs


@dataclass
class DistributedProgram:
    """A decomposition of a mapped circuit into per-QPU local circuits plus remote ops."""

    local_circuits: dict[int, QuantumCircuit]
    remote_ops: list[RemoteOp]
    # Use the mapped program's input names when exporting a QPU in isolation.
    qasm_input_names: dict[Parameter, str] | None = field(
        default=None, repr=False, compare=False
    )

    def remote_ops_payload(self) -> list[dict[str, Any]]:
        """Return the ordered remote-operation manifest as JSON-safe dictionaries."""
        return [op.to_dict() for op in self.remote_ops]


def _coerce_output_path(path: object, *, label: str) -> Path:
    """Return a filesystem path, rejecting ambiguous non-path objects."""
    if not isinstance(path, str | os.PathLike):
        raise ValueError(f"{label} must be a filesystem path")
    return Path(path)


def write_remote_ops_json(remote_ops: Iterable[RemoteOp], path: _PathLike) -> None:
    """Write remote operations as a stable JSON manifest.

    The writer creates parent directories and uses ``allow_nan=False`` so the
    emitted manifest is standards-compliant JSON rather than Python's extended
    NaN/Infinity dialect.
    """
    text = _render_remote_ops_json(remote_ops)
    with open_text_output(path) as output:
        output.write(text)


def _encodable(text: str, *, label: str) -> str:
    """Return ``text`` once it is known to encode as UTF-8.

    A lone surrogate survives every check on a ``str`` and fails only when the
    file is written -- after ``write_text`` has already truncated it -- so
    encoding is part of validating an artifact rather than of writing it.
    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(
            f"{label} contains text that cannot be encoded as UTF-8"
        ) from exc
    return text


_QASM3_UNTYPED_LOOP = re.compile(r"^([ \t]*for )(\w+ in (?=[\[{]))", re.MULTILINE)
_QASM3_EMPTY_LOOP = re.compile(r"^([ \t]*for [^\n]+ in )\{\}(?= \{)", re.MULTILINE)
_QASM3_DESCENDING_LOOP = re.compile(
    r"^([ \t]*for [^\n]+ in \[-?[0-9]+:-[0-9]+:)(-?[0-9]+)(?=\] \{)", re.MULTILINE
)
_QASM3_IDENTIFIER = re.compile(r"[a-zA-Z_\u0370-\u03ff][a-zA-Z_0-9\u0370-\u03ff]*")
_QASM3_NON_IDENTIFIER = re.compile(r"[^a-zA-Z_0-9\u0370-\u03ff]")
_QASM3_CONSTANT_NAMES = frozenset({"pi", "π", "tau", "τ", "euler", "ℇ"})
# The supported Qiskit exporters do not escape these lexer keywords.
_QASM3_UNESCAPED_KEYWORDS = frozenset(
    {"case", "default", "false", "im", "nop", "readonly", "switch", "true", "void"}
)
_QASM3_GATE_PARAMETER_PREFIX = "quport_gate_arg_"
_QASM_COORDINATED_INPUTS = "// quport coordinated-inputs"
_QASM_COORDINATED_INPUTS_KEY = "quport_coordinated_inputs"
_QASM_ROUTING_LAYOUT = "// quport local-routing-layout"
_QASM_ROUTING_LAYOUT_KEY = "quport_local_routing_layout"
_QASM_GATE_MATH_COMMENT = "// quport gate-argument-math"
_QASM_GATE_MATH_SYNTAX = re.compile(r"\*\*|\w\s*\(")


@cache
def _qasm3_has_descending_stop_bug() -> bool:
    """Whether Qiskit subtracts one from an exclusive descending stop."""
    from qiskit import qasm3

    probe = QuantumCircuit(1)
    with probe.for_loop(range(1, 0, -1)):
        probe.x(0)
    return " in [1:-1:-1] {" in qasm3.dumps(probe)


def _scope_qasm3_wires(circuit: QuantumCircuit) -> QuantumCircuit:
    """Preserve nested barrier and control-flow wire scopes when exporting."""
    scoped, _ = _scope_qasm3_block(circuit, nested=False)
    return scoped


class _QasmQubitOrderError(ValueError):
    """The circuit's qubit positions cannot be expressed by its declarations."""


def _qasm_declaration_positions(
    circuit: QuantumCircuit, *, classical: bool = False
) -> dict[Qubit | Clbit | QuantumRegister | ClassicalRegister, int] | None:
    """Find declaration starts when circuit order can be represented directly."""
    bits = circuit.clbits if classical else circuit.qubits
    registers = circuit.cregs if classical else circuit.qregs
    positions: dict[Qubit | Clbit | QuantumRegister | ClassicalRegister, int] = {}
    for index, bit in enumerate(bits):
        owners = circuit.find_bit(bit).registers
        if len(owners) > 1:
            return None
        if not owners:
            positions[bit] = index
    previous_register = -1
    for register in registers:
        if not len(register):
            if classical:
                return None
            positions[register] = len(bits)
            continue
        first = circuit.find_bit(register[0]).index
        if classical and first < previous_register:
            # Classical manifests and renamed-register fallback depend on the
            # relative order of the registers, independent of loose bits.
            return None
        if any(
            circuit.find_bit(bit).index != first + index
            for index, bit in enumerate(register)
        ):
            return None
        positions[register] = first
        previous_register = first
    return positions


def _has_overlapping_cregs(circuit: QuantumCircuit) -> bool:
    return any(len(circuit.find_bit(bit).registers) > 1 for bit in circuit.clbits)


def _scope_qasm3_block(
    circuit: QuantumCircuit, *, nested: bool
) -> tuple[QuantumCircuit, set[Qubit]]:
    """Normalize one scope and report which wires appear in its emitted body."""
    replacements: dict[int, CircuitInstruction] = {}
    referenced: set[Qubit] = set()
    for index, item in enumerate(circuit.data):
        operation = item.operation
        if nested and isinstance(operation, Barrier) and not item.qubits:
            if not circuit.num_qubits:
                raise ValueError(
                    "OpenQASM 3 cannot preserve an operandless barrier inside "
                    "a control-flow block with no qubits"
                )
            replacements[index] = item.replace(
                operation=Barrier(circuit.num_qubits, label=operation.label),
                qubits=tuple(circuit.qubits),
            )
            referenced.update(circuit.qubits)
        elif isinstance(operation, ControlFlowOp):
            blocks = operation.blocks
            scoped: list[QuantumCircuit] = []
            used_slots: set[int] = set()
            for block in blocks:
                scoped_block, used = _scope_qasm3_block(block, nested=True)
                scoped.append(scoped_block)
                used_slots.update(
                    slot for slot, qubit in enumerate(block.qubits) if qubit in used
                )
            if scoped and len(used_slots) < len(item.qubits):
                # OpenQASM assigns a control operation the wires used by any
                # of its bodies. One zero-duration reference per otherwise
                # idle wire preserves the operand without adding a barrier.
                first = scoped[0].copy()
                for slot, qubit in enumerate(first.qubits):
                    if slot not in used_slots:
                        first.delay(0, qubit)
                scoped[0] = first
                used_slots.update(range(len(item.qubits)))
            referenced.update(item.qubits[slot] for slot in used_slots)
            if any(
                before is not after
                for before, after in zip(blocks, scoped, strict=True)
            ):
                updated = operation.replace_blocks(scoped)
                updated.label = operation.label
                if isinstance(operation, ForLoopOp):
                    _carry_unused_uint_loop_declaration(operation, updated)
                replacements[index] = item.replace(operation=updated)
        elif not isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
            referenced.update(item.qubits)

    if not replacements:
        return circuit, referenced

    # Appending to a fresh instruction list keeps Qiskit's block references
    # consistent when an instruction's nested circuits are replaced.
    out = circuit.copy_empty_like()
    for index, item in enumerate(circuit.data):
        out.append(replacements.get(index, item))
    return out, referenced


def _legacy_qasm3_stem(name: str) -> str:
    return name if re.fullmatch(r"\w+", name) else "_" + re.sub(r"[^\w]", "_", name)


def _qasm3_bare_identifier(name: str) -> bool:
    return (
        bool(name)
        and (name[0] == "_" or name[0].isalpha())
        and all(
            char == "_" or char.isalpha() or "0" <= char <= "9" for char in name[1:]
        )
    )


def _qasm3_needs_safe_identifier(name: str) -> bool:
    # Old exporters let word characters through, including Unicode numbers.
    # Newer versions also let the punctuation in the Greek block through.
    # OpenQASM identifiers use letters, underscores and ASCII digits.
    if name in _QASM3_CONSTANT_NAMES or name in _QASM3_UNESCAPED_KEYWORDS:
        return True
    return any(not _qasm3_bare_identifier(stem) for stem in _qasm3_name_stems(name))


def _qasm3_name_stems(name: str) -> set[str]:
    """Include the escaped spellings used by older and newer Qiskit exporters."""
    new = (
        name
        if _QASM3_IDENTIFIER.fullmatch(name)
        else "_" + _QASM3_NON_IDENTIFIER.sub("_", name)
    )
    return {_legacy_qasm3_stem(name), new}


def _qasm3_symbol_alias(name: str) -> str:
    return f"quport_symbol_{name.encode('utf-8', errors='surrogatepass').hex()}"


def _qasm3_input_alias(name: str) -> str:
    return f"quport_input_{name.encode('utf-8', errors='surrogatepass').hex()}"


def _qasm3_input_stems(name: str) -> set[str]:
    if _qasm3_needs_safe_identifier(name):
        stems = {_qasm3_input_alias(name)}
        if name in _QASM3_UNESCAPED_KEYWORDS:
            stems.add(name)  # older records can already have a valid numeric suffix
        return stems
    return _qasm3_name_stems(name)


def _qasm3_export_spelling(exported: str, stems: set[str]) -> bool:
    if exported in _QASM3_UNESCAPED_KEYWORDS:
        return False
    stem, _, suffix = exported.rpartition("_")
    return _qasm3_bare_identifier(exported) and (
        exported in stems
        or (
            stem in stems
            and suffix.isascii()
            and suffix.isdecimal()
            and (suffix == "0" or not suffix.startswith("0"))
        )
    )


def _qasm3_renamed_gate(original: str, exported: str) -> bool:
    """Identify a possible exporter spelling, including collision suffixes."""
    if not isinstance(original, str) or not original:
        return False
    candidates = [original]
    if any(
        stem.lstrip("_").startswith(_QASM3_GATE_PARAMETER_PREFIX)
        for stem in _qasm3_name_stems(original)
    ):
        # The exporter avoids its gate-argument prefix before escaping the
        # declaration. Its collision-dependent prefix can start with underscores.
        candidates.append("_" + original)
    stems: set[str] = set()
    for name in candidates:
        if _qasm3_needs_safe_identifier(name):
            stems.add(_qasm3_symbol_alias(name))
            if name in _QASM3_UNESCAPED_KEYWORDS:
                stems.add(name)
        else:
            stems.update(_qasm3_name_stems(name))
    return _qasm3_export_spelling(exported, stems)


def _qasm3_name_conflicts(stems: set[str], taken: set[str]) -> bool:
    """Allow for Qiskit's numbered suffixes when a declaration is renamed."""

    def numbered_variant(name: str, names: set[str]) -> bool:
        stem, _, suffix = name.rpartition("_")
        return suffix.isascii() and suffix.isdecimal() and stem in names

    return bool(stems & taken) or any(
        numbered_variant(name, other)
        for group, other in ((stems, taken), (taken, stems))
        for name in group
    )


def _qasm3_resource_stems(circuit: QuantumCircuit) -> set[str]:
    names = {
        *(register.name for register in circuit.qregs),
        *(register.name for register in circuit.cregs),
        *(variable.name for variable in circuit.iter_vars()),
        *(stretch.name for stretch in circuit.iter_stretches()),
    }
    names.update(
        f"_qubit{i}"
        for i, bit in enumerate(circuit.qubits)
        if not circuit.find_bit(bit).registers
    )
    names.update(
        f"_bit{i}"
        for i, bit in enumerate(circuit.clbits)
        if not circuit.find_bit(bit).registers
    )
    stems = {stem for name in names for stem in _qasm3_name_stems(name)}
    stems.update(
        _qasm3_symbol_alias(name)
        for name in names
        if _qasm3_needs_safe_identifier(name)
    )
    return stems


def _qasm_export_view(
    circuit: QuantumCircuit, *, input_names: Iterable[str] = ()
) -> QuantumCircuit:
    """Make lexical loop binders unambiguous in a temporary export circuit."""
    pending = [circuit]
    blocks_to_reserve: list[QuantumCircuit] = []
    reserved: set[str] = set()
    has_loop = False
    while pending:
        block = pending.pop()
        blocks_to_reserve.append(block)
        for item in block.data:
            operation = item.operation
            if isinstance(operation, ForLoopOp):
                has_loop = True
                index = operation.params[1]
                reserved.update(_qasm3_name_stems("_" if index is None else index.name))
            if isinstance(operation, ControlFlowOp):
                pending.extend(operation.blocks)

    if not has_loop:
        return circuit

    for block in blocks_to_reserve:
        reserved.update(_qasm3_resource_stems(block))

    inputs = {
        stem
        for parameter in _qasm_free_parameters(circuit)
        for stem in _qasm3_name_stems(parameter.name)
    }
    inputs.update(input_names)
    reserved.update(inputs)
    next_index = 0

    def fresh_name() -> str:
        nonlocal next_index
        while True:
            name = f"quport_loop_index{next_index}"
            next_index += 1
            if not _qasm3_name_conflicts({name}, reserved):
                reserved.add(name)
                return name

    def scope(block: QuantumCircuit, visible: set[str]) -> QuantumCircuit:
        visible = visible | _qasm3_resource_stems(block)
        replacements: dict[int, CircuitInstruction] = {}
        for position, item in enumerate(block.data):
            original = operation = item.operation
            if isinstance(operation, ForLoopOp):
                values, index, body = operation.params
                name = "_" if index is None else index.name
                stems = _qasm3_name_stems(name)
                # Even a binder reusing the same Parameter object as a free
                # input must get a distinct identity before old Qiskit hoists it.
                conflict = _qasm3_name_conflicts(stems, visible) or (
                    _qasm3_needs_safe_identifier(name)
                )
                updated_body = scope(
                    body, visible | stems if index is not None else visible
                )
                if conflict:
                    replacement_name = fresh_name()
                    new_index: Parameter | expr.Var
                    if isinstance(index, expr.Var):
                        new_index = expr.Var.new(replacement_name, index.type)
                        renamed = updated_body.copy_empty_like(vars_mode="drop")
                        renamed.global_phase = 0
                        renamed.compose(
                            updated_body, inplace=True, var_remap={index: new_index}
                        )
                        updated_body = renamed
                    else:
                        new_index = Parameter(replacement_name)
                        width = _unused_uint_loop_width(index, values, body)
                        if width is not None:
                            new_index = _UnusedUintDeclaration(
                                new_index, values, width
                            ).bind()
                        elif index is not None:
                            updated_body = _assign_parameters_copy(
                                updated_body, {index: new_index}, strict=False
                            )
                    operation = ForLoopOp(
                        values, new_index, updated_body, label=operation.label
                    )
                elif updated_body is not body:
                    operation = operation.replace_blocks((updated_body,))
                if operation is not original:
                    _carry_unused_uint_loop_declaration(original, operation)
            elif isinstance(operation, ControlFlowOp):
                blocks = operation.blocks
                updated = tuple(scope(child, visible) for child in blocks)
                if any(
                    old is not new for old, new in zip(blocks, updated, strict=True)
                ):
                    label = operation.label
                    operation = operation.replace_blocks(updated)
                    operation.label = label
            if operation is not original:
                replacements[position] = item.replace(operation=operation)

        if not replacements:
            return block
        out = block.copy_empty_like()
        for position, item in enumerate(block.data):
            out.append(replacements.get(position, item))
        return out

    return scope(circuit, inputs)


def _qasm_safe_inputs(
    circuit: QuantumCircuit,
) -> tuple[QuantumCircuit, dict[Parameter, Parameter]]:
    """Give inputs that legacy exporters spell illegally portable aliases."""
    invalid = [
        parameter
        for parameter in circuit.parameters
        if _qasm3_needs_safe_identifier(parameter.name)
    ]
    if not invalid:
        return circuit, {}

    free = set(_qasm_free_parameters(circuit))
    taken = {parameter.name for parameter in circuit.parameters}
    bindings: dict[Parameter, Parameter] = {}
    for parameter in invalid:
        if parameter not in free:
            continue
        name = _fresh_register_name(_qasm3_input_alias(parameter.name), taken)
        taken.add(name)
        bindings[parameter] = Parameter(name)
    if not bindings:
        return circuit, {}
    return _assign_parameters_copy(circuit, bindings), {
        alias: parameter for parameter, alias in bindings.items()
    }


class _InconsistentPackedOperands(ValueError):
    """A shared instruction lost operand data that QuPort cannot reconstruct."""


def _packed_unitary_matrix(
    instruction: CircuitInstruction, operation: object
) -> np.ndarray | None:
    """Read Qiskit's native matrix storage without calling a Python override."""
    if (
        not isinstance(operation, UnitaryGate)
        or operation.name != "unitary"
        or instruction.params
    ):
        return None
    matrix = instruction.matrix
    return matrix if isinstance(matrix, np.ndarray) else None


def _qasm_unitary_matrix(
    instruction: CircuitInstruction, operation: UnitaryGate
) -> np.ndarray | None:
    """Read the effective matrix that the OpenQASM writer will synthesize."""
    from qiskit.exceptions import QiskitError

    if operation.name == "unitary":
        return _packed_unitary_matrix(instruction, operation)
    try:
        matrix = instruction.matrix
    except QiskitError:
        return None
    return matrix if isinstance(matrix, np.ndarray) else None


def _packed_operand_view(
    circuit: QuantumCircuit, *, is_control_body: bool = False
) -> QuantumCircuit:
    """Recover stored operands of known gates after a shared Qiskit bind."""
    active_definitions: set[int] = set()
    unchanged_scopes: dict[tuple[int, bool], QuantumCircuit] = {}

    def differs(stored: object, exposed: object) -> bool:
        if stored is exposed:
            return False
        if isinstance(stored, ParameterExpression) or isinstance(
            exposed, ParameterExpression
        ):
            return not (
                isinstance(stored, ParameterExpression)
                and isinstance(exposed, ParameterExpression)
                and stored.parameters == exposed.parameters
                and stored == exposed
                and str(stored) == str(exposed)
            )
        # Leave other payload types, such as matrix-valued gate arguments,
        # to the regular exporter. They can have array-valued equality.
        return (
            isinstance(stored, int | float)
            and isinstance(exposed, int | float)
            and stored != exposed
        )

    def restore(
        operation: Instruction | AnnotatedOperation, stored: Sequence[Any]
    ) -> Instruction | AnnotatedOperation:
        if type(operation) is AnnotatedOperation and isinstance(
            operation.base_op, Gate
        ):
            return AnnotatedOperation(
                restore(operation.base_op, stored), operation.modifiers.copy()
            )
        if len(stored) == 1:
            (angle,) = stored
            if (
                type(operation) in (CPhaseGate, CRXGate, CRYGate, CRZGate)
                and operation._definition is None
            ):
                native = type(operation)(
                    angle, label=operation.label, ctrl_state=operation.ctrl_state
                )
                if native.name == operation.name:
                    return native
            elif (
                type(operation) in (GlobalPhaseGate, PhaseGate, RXGate, RYGate, RZGate)
                and operation._definition is None
            ):
                native = type(operation)(angle, label=operation.label)
                if native.name == operation.name:
                    return native
            elif type(operation) is MCPhaseGate and operation._definition is None:
                native = MCPhaseGate(
                    angle,
                    operation.num_ctrl_qubits,
                    label=operation.label,
                    ctrl_state=operation.ctrl_state,
                )
                if native.name == operation.name:
                    return native
            elif type(operation) is _DeferredControlledPhaseGate:
                recovered = _DeferredControlledPhaseGate(
                    angle,
                    operation.factors,
                    operation.num_qubits,
                    operation.ctrl_state,
                    operations=operation.operations,
                )
                recovered.label = operation.label
                return recovered
            elif type(operation) is _DeferredScalarPhaseGate:
                recovered_scalar = _DeferredScalarPhaseGate(
                    angle,
                    operation.factors,
                    operations=operation.operations,
                )
                recovered_scalar.label = operation.label
                return recovered_scalar
        raise _InconsistentPackedOperands(
            f"instruction {operation.name!r} has inconsistent stored and exposed Qiskit operands"
        )

    def restore_definition(operation: Any) -> Any:
        base = operation.base_op if type(operation) is AnnotatedOperation else operation
        if type(base) not in (Gate, Instruction):
            return operation
        # An authored definition can contain a control body even when the
        # enclosing circuit has no control-flow instruction of its own.
        definition = base._definition
        if definition is None or (identity := id(definition)) in active_definitions:
            return operation
        active_definitions.add(identity)
        try:
            updated = scope(definition, nested=False)
        finally:
            active_definitions.remove(identity)
        if updated is definition:
            return operation
        rebuilt = base.copy()
        rebuilt.definition = updated
        if base is not operation:
            return AnnotatedOperation(rebuilt, operation.modifiers.copy())
        return rebuilt

    def scope(block: QuantumCircuit, *, nested: bool) -> QuantumCircuit:
        key = (id(block), nested)
        if key in unchanged_scopes:
            return block
        replacements: dict[int, CircuitInstruction] = {}
        for index, item in enumerate(block.data):
            if not nested and item.is_standard_gate():
                continue
            operation = item.operation
            if isinstance(operation, ControlFlowOp):
                blocks = operation.blocks
                updated = tuple(scope(child, nested=True) for child in blocks)
                if any(
                    old is not new for old, new in zip(blocks, updated, strict=True)
                ):
                    rebound = operation.replace_blocks(updated)
                    rebound.label = operation.label
                    if isinstance(operation, ForLoopOp):
                        _carry_unused_uint_loop_declaration(operation, rebound)
                    replacements[index] = item.replace(operation=rebound)
                continue
            if nested and (
                type(operation) is Instruction
                or isinstance(operation, Gate | AnnotatedOperation)
            ):
                stored = item.params
                exposed = operation.params
                if (
                    not stored
                    and len(exposed) == 1
                    and isinstance(exposed[0], np.ndarray)
                    and (matrix := _packed_unitary_matrix(item, operation)) is not None
                    and _arrays_equal(matrix, exposed[0])
                ):
                    # A native unitary's matrix is packed separately from
                    # its parameter list; the exposed operand still agrees.
                    continue
                mismatched = len(stored) != len(exposed) or any(
                    differs(before, after)
                    for before, after in zip(stored, exposed, strict=True)
                )
                # The current operands can agree even when another bound copy
                # populated the definition cache with a different angle.
                base = (
                    operation.base_op
                    if type(operation) is AnnotatedOperation
                    else operation
                )
                deferred_cache = (
                    type(base)
                    in (_DeferredControlledPhaseGate, _DeferredScalarPhaseGate)
                    and base._definition is not None
                )
                if mismatched or deferred_cache:
                    replacements[index] = item.replace(
                        operation=restore(operation, stored)
                    )
                    continue
            repaired = restore_definition(operation)
            if repaired is not operation:
                replacements[index] = item.replace(operation=repaired)
        if not replacements:
            # Keep the scope alive for this call's identity cache. Rebuilt
            # bodies remain independent when callers share the original.
            unchanged_scopes[key] = block
            return block
        rebuilt = block.copy_empty_like()
        if rebuilt.global_phase != block.global_phase:
            rebuilt.global_phase = 0
            rebuilt.append(GlobalPhaseGate(block.global_phase), [])
        for index, item in enumerate(block.data):
            rebuilt.append(replacements.get(index, item), copy=False)
        return rebuilt

    return scope(circuit, nested=is_control_body)


def _packed_control_parameters(params: Sequence[object]) -> tuple[object, ...]:
    """Recover live control bodies already stored as manifest parameters."""
    return tuple(
        (
            _packed_operand_view(value, is_control_body=True)
            if isinstance(value, QuantumCircuit)
            else value
        )
        for value in params
    )


_QASM_STAGED_INPUT_COMMENT = "// quport: staged gate binding"
_QASM_CLASSICAL_BACKING_COMMENT = "// quport: classical bit backing"
_QASM_STAGED_INPUT = re.compile(
    r"^const float\[64\] (quport_bound_gate_[0-9]+(?:_[0-9]+)*)"
    r" = ([+-]?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?); "
    + re.escape(_QASM_STAGED_INPUT_COMMENT)
    + r"$",
    re.M,
)


def _read_qasm_staged_inputs(source: str) -> tuple[str, dict[str, int | float]]:
    """Read bound literals as inputs until all gate calls have been imported."""
    bindings: dict[str, int | float] = {}

    def replace_declaration(declaration: re.Match[str]) -> str:
        name, literal = declaration.groups()
        value = float(literal) if "." in literal or "e" in literal else int(literal)
        valid = (
            math.isfinite(value)
            if isinstance(value, float)
            else value.bit_length() <= 63
        )
        if not valid or name in bindings:
            raise ValueError("invalid or repeated OpenQASM staged binding")
        bindings[name] = value
        return f"input float[64] {name};"

    converted = _QASM_STAGED_INPUT.sub(replace_declaration, source)
    if len(bindings) != source.count(_QASM_STAGED_INPUT_COMMENT):
        raise ValueError("invalid OpenQASM staged binding declaration")
    return converted, dict(sorted(bindings.items()))


def _write_qasm_staged_inputs(
    source: str,
    declared_inputs: Mapping[Parameter, str],
    bindings: Mapping[Parameter, int | float],
) -> str:
    """Give staged inputs their effective constants in ordinary OpenQASM."""
    pending = {
        declared_inputs[parameter]: value for parameter, value in bindings.items()
    }

    def replace_declaration(declaration: re.Match[str]) -> str:
        name = declaration[1]
        if name not in pending:
            return declaration[0]
        return f"const float[64] {name} = {pending.pop(name)!r}; {_QASM_STAGED_INPUT_COMMENT}"

    converted = _QASM_PARAMETER_DECLARATION.sub(replace_declaration, source)
    if pending:
        raise ValueError("OpenQASM omitted a staged gate input")
    return converted


def qasm3_text(
    circuit: QuantumCircuit,
    *,
    _input_names: Mapping[Parameter, str] | None = None,
    _routing_qpu: int | None = None,
) -> str:
    """Return ``circuit`` as OpenQASM 3, the way every QuPort writer emits it.

    Add missing integer loop types and correct descending range endpoints on
    older exporters. Preserve empty index sets as empty ranges.
    Give loop indices fresh identifiers if an exporter would let them shadow
    another declaration.

    List each nested barrier's qubits explicitly to keep it inside its scope.
    Write loose qubits and disjoint contiguous registers in circuit order.
    Refuse interleaved registers whose declarations would reorder qubits.
    Preserve classical bit positions when existing register order permits it.
    Use a backing array and indexed aliases for overlapping classical registers.
    Use portable names for declarations and emit phases in the program,
    control-flow blocks, and exported gate definitions. Preserve symbolic
    phase powers for reload by QuPort and write numeric gate angles with their
    original precision. Export zero-qubit scalar gates as phases, and preserve
    argument bindings in instantiated custom definitions. QuPort comments
    preserve the binding rules for symbolic phase headers and scalar gates,
    and the coordinated input names and recorded placements of a reloaded
    program.
    Give wide and literal unsigned switch selectors temporaries of their
    original width. Preserve unsigned widths in classical value expressions
    and verified unused loop declarations.

    The backing-array annotation lets QuPort reload the original classical
    register list with the same bits and alias order.
    """
    from qiskit.qasm3.exceptions import QASM3ExporterError

    _reject_unscoped_loop_exits(circuit)
    try:
        restored = _packed_operand_view(circuit)
    except _InconsistentPackedOperands as exc:
        raise QASM3ExporterError(str(exc)) from exc
    inherited_origins: dict[Parameter, str] = {}
    if _input_names is None and _QASM_COORDINATED_INPUTS_KEY in restored.metadata:
        if free_inputs := _qasm_free_parameters(restored):
            claims = _coordinated_qasm_input_claim(
                restored.metadata[_QASM_COORDINATED_INPUTS_KEY], None
            )
            inherited_origins = {
                parameter: claims[parameter.name]
                for parameter in free_inputs
                if parameter.name in claims
            }
    staged, bindings = _stage_qasm_gate_bindings(restored)
    safe_inputs, originals = _qasm_safe_inputs(staged)
    aliases: dict[Parameter, str] = {}
    origins: dict[Parameter, str] = {}
    tracked = (
        [
            parameter
            for parameter in _qasm_free_parameters(safe_inputs)
            if originals.get(parameter, parameter) not in bindings
        ]
        if _input_names is not None or inherited_origins
        else []
    )
    for parameter in tracked:
        original = originals.get(parameter, parameter)
        origins[parameter] = inherited_origins.get(original, original.name)
        if _input_names is not None:
            if original not in _input_names:
                raise ValueError(
                    f"the mapped program has no OpenQASM input name for {original.name!r}"
                )
            aliases[parameter] = _input_names[original]
        elif original in inherited_origins:
            aliases[parameter] = original.name
    if len(set(aliases.values())) != len(aliases):
        raise ValueError("coordinated OpenQASM input names must be unique")
    if len(set(origins.values())) != len(origins):
        raise ValueError("coordinated OpenQASM input origins must be unique")
    source, declared_inputs = _qasm3_dumps_with_phase(
        _scope_qasm3_wires(
            _qasm_export_view(safe_inputs, input_names=aliases.values())
        ),
        input_names=aliases,
        tracked_inputs=(*tracked, *bindings),
        inherited_aliases={parameter.name for parameter in inherited_origins},
    )

    if aliases and (
        not aliases.items() <= declared_inputs.items()
        or set(_QASM_PARAMETER_DECLARATION.findall(source))
        != set(declared_inputs.values())
    ):
        raise ValueError("OpenQASM changed the coordinated input names")

    # Repair only the headers emitted by Qiskit, preserving their scopes and
    # variable names. OpenQASM requires a type and a nonempty discrete set.
    # An empty range expresses zero iterations.
    source = _QASM3_UNTYPED_LOOP.sub(r"\1int \2", source)
    source = _QASM3_EMPTY_LOOP.sub(r"\g<1>[0:-1]", source)
    if _QASM3_DESCENDING_LOOP.search(source) and _qasm3_has_descending_stop_bug():
        # Both ends in OpenQASM ranges are inclusive. Change Qiskit's stop - 1
        # to the Python-exclusive stop + 1 without expanding a long range.
        source = _QASM3_DESCENDING_LOOP.sub(
            lambda match: f"{match[1]}{int(match[2]) + 2}", source
        )
    if aliases:
        inputs = sorted(
            (origins[parameter], exported)
            for parameter, exported in declared_inputs.items()
            if parameter in origins
        )
        # Keep the comment free of QASM-like punctuation so it cannot affect
        # the importer's feature detection.
        payload = json.dumps(inputs, ensure_ascii=True).encode("ascii").hex()
        source = source.replace("\n", f"\n{_QASM_COORDINATED_INPUTS} {payload}\n", 1)
    if bindings:
        source = _write_qasm_staged_inputs(source, declared_inputs, bindings)
    if _routing_qpu is not None or _QASM_ROUTING_LAYOUT_KEY in circuit.metadata:
        source = _with_qasm_routing_layout(source, circuit, _routing_qpu)
    return source


def _has_qasm3_phase(circuit: QuantumCircuit) -> bool:
    phase = circuit.global_phase
    return isinstance(phase, ParameterExpression) or bool(phase)


_MAX_PHASE_POLYNOMIAL_DEGREE = 8
_MAX_PHASE_POLYNOMIAL_TERMS = 64
_AFFINE_PHASE_FIELD = "expressions"
_POLYNOMIAL_PHASE_FIELD = "polynomial_expressions"
_RATIONAL_PHASE_FIELD = "rational_expressions"
_PHASE_EXPRESSION_FIELDS = (
    _AFFINE_PHASE_FIELD,
    _POLYNOMIAL_PHASE_FIELD,
    _RATIONAL_PHASE_FIELD,
)
_PhaseMonomial: TypeAlias = tuple[str, ...]
_PhaseDenominator: TypeAlias = tuple[tuple[_PhaseMonomial, int, int], ...]


@dataclass(frozen=True, order=True)
class _PhaseFactors:
    symbols: _PhaseMonomial = ()
    denominator: _PhaseDenominator = ()

    @property
    def degree(self) -> int:
        return len(self.symbols) + max(
            (len(names) for names, _, _ in self.denominator), default=0
        )


_CONSTANT_PHASE_FACTORS = _PhaseFactors()
_PhasePolynomial: TypeAlias = dict[_PhaseFactors, Fraction]
_PhaseCoefficientRecord: TypeAlias = list[
    tuple[_PhaseMonomial, _PhaseDenominator, int, int]
]
_QASM_PHASE_INTEGER_TOKEN = re.compile(r"(?<![\w.])[0-9]+(?![\w.])")
_QASM_SIGNED_INTEGER_LIMIT = "9223372036854775808"
_MAX_PHASE_REPLAY_STEPS = 128
_MAX_PHASE_REPLAY_NODES = 8 * _MAX_PHASE_REPLAY_STEPS
_PHASE_REPLAY_BINARY = {
    "ADD": ast.Add,
    "SUB": ast.Sub,
    "MUL": ast.Mult,
    "DIV": ast.Div,
    "POW": ast.Pow,
    "RSUB": ast.Sub,
    "RDIV": ast.Div,
    "RPOW": ast.Pow,
}
_PHASE_REPLAY_UNARY = {
    "ABS": "abs",
    "ACOS": "arccos",
    "ASIN": "arcsin",
    "ATAN": "arctan",
    "CONJ": "conjugate",
    "COS": "cos",
    "EXP": "exp",
    "LOG": "log",
    "SIGN": "sign",
    "SIN": "sin",
    "TAN": "tan",
}


def _qasm_phase_real_literal(match: re.Match[str]) -> str:
    digits = match[0]
    if len(digits) > 19 or (len(digits) == 19 and digits >= _QASM_SIGNED_INTEGER_LIMIT):
        # The accelerated expression printer can spell binary64 values as
        # integers wider than Qiskit's symbolic integer operand type.
        return f"{digits}.0"
    return digits


def _legacy_phase_exponent(
    value: object, *, upper_integer: int = _MAX_PHASE_POLYNOMIAL_DEGREE
) -> bool:
    """Recognize finite real powers and bound exact integer operations."""
    if type(value) is int:
        return value != 0 and -_MAX_PHASE_POLYNOMIAL_DEGREE <= value <= upper_integer
    return type(value) is float and value != 0.0 and math.isfinite(value)


def _phase_numeric_literal(node: ast.expr) -> int | float | None:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant):
        value = node.value
        if type(value) is int or type(value) is float:
            return sign * value
    return None


def _literal_parameter_scale(
    expression: ast.expr | None, parameter_name: str
) -> int | float | None:
    if not isinstance(expression, ast.BinOp) or not isinstance(expression.op, ast.Mult):
        return None
    symbol, literal = expression.left, expression.right
    if not isinstance(symbol, ast.Name):
        symbol, literal = literal, symbol
    if isinstance(symbol, ast.Name) and symbol.id == parameter_name:
        return _phase_numeric_literal(literal)
    return None


def _phase_positive_power_base(value: object) -> bool:
    """Check a literal base that stays real for every real exponent."""
    if type(value) is int:
        return 0 < value < 2**63
    return type(value) is float and 0 < value and math.isfinite(value)


def _phase_finite_power_base(value: object) -> bool:
    """Recognize finite literals supported as symbolic power operands."""
    if type(value) is int:
        return abs(value) < 2**63
    return type(value) is float and math.isfinite(value)


def _phase_replay_expression(
    phase: ParameterExpression,
    *,
    legacy: bool,
    allow_snapshot: bool = True,
    parameter_name: Callable[[Parameter], str] | None = None,
) -> ast.expr | None:
    remaining = _MAX_PHASE_REPLAY_STEPS
    remaining_nodes = _MAX_PHASE_REPLAY_NODES
    saw_substitution = False
    user_substitution = False
    parameters = phase.parameters if legacy else ()
    if len({parameter.uuid for parameter in parameters}) != len(parameters):
        return None
    labels: dict[Parameter, str] = {}

    def name_for(parameter: Parameter) -> str:
        return (
            parameter_name(parameter) if parameter_name is not None else parameter.name
        )

    def label(parameter: Parameter) -> str:
        # Earlier replay operands can have been removed or renamed by a
        # substitution. Use their tracked identities until replay is complete.
        return labels.setdefault(parameter, f"p{len(labels)}")

    def replace_names(
        node: ast.expr, bindings: Mapping[str, ast.expr], *, final: bool = False
    ) -> ast.expr | None:
        # Substitution can duplicate an already-expanded tree. Bound the work
        # before unparse, including when the duplicates share AST nodes.
        nonlocal remaining_nodes
        remaining_nodes -= 1
        if remaining_nodes < 0:
            return None
        if isinstance(node, ast.Name):
            return bindings.get(node.id) if final else bindings.get(node.id, node)
        if isinstance(node, ast.BinOp):
            left = replace_names(node.left, bindings, final=final)
            right = replace_names(node.right, bindings, final=final)
            if left is None or right is None:
                return None
            return ast.BinOp(left=left, op=node.op, right=right)
        if isinstance(node, ast.Call):
            argument = replace_names(node.args[0], bindings, final=final)
            if argument is None:
                return None
            return ast.Call(func=node.func, args=[argument], keywords=[])
        return node

    def operand(value: object, stack: list[ast.expr]) -> ast.expr | None:
        if value is None:
            return stack.pop() if stack else None
        if isinstance(value, Parameter):
            name = label(value) if legacy else name_for(value)
            return (
                ast.Name(id=name, ctx=ast.Load())
                if name and name.isidentifier()
                else None
            )
        if legacy and isinstance(value, ParameterExpression):
            return decode(value)
        if (isinstance(value, int) and not isinstance(value, bool)) or (
            isinstance(value, float) and math.isfinite(value)
        ):
            if value < 0 or isinstance(value, float) and math.copysign(1, value) < 0:
                # The unparser only inserts parentheses around unary nodes
                # when a signed literal is the base of a power.
                return ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=-value))
            return ast.Constant(value=value)
        return None

    def decode(expression: ParameterExpression) -> ast.expr | None:
        nonlocal remaining, saw_substitution, user_substitution
        # QPY records operations in stack order. Legacy records can also
        # reference a nested expression as an operand.
        replay = getattr(expression, "_qpy_replay", ())
        if not isinstance(replay, (list, tuple)):
            return None
        if len(replay) > remaining:
            remaining = -1
            return None
        remaining -= len(replay)
        stack: list[ast.expr] = []
        for instruction in replay:
            opcode = getattr(instruction, "op", "")
            name = getattr(opcode, "name", None) or str(opcode).rpartition(".")[2]
            if legacy and name == "SUBSTITUTE":
                saw_substitution = True
                binds = getattr(instruction, "binds", None)
                if not isinstance(binds, Mapping) or len(stack) != 1:
                    return None
                if len(binds) > _MAX_PHASE_REPLAY_STEPS:
                    remaining = -1
                    return None
                replacements = {}
                for before, after in binds.items():
                    if not isinstance(before, Parameter) or not isinstance(
                        after, ParameterExpression
                    ):
                        return None
                    if not isinstance(after, Parameter) or before.uuid != after.uuid:
                        user_substitution = True
                    replacement = operand(after, stack)
                    if replacement is None:
                        return None
                    replacements[label(before)] = replacement
                # A single map is simultaneous. Do not revisit a replacement
                # until a later substitution record is replayed.
                updated = replace_names(stack[0], replacements)
                if updated is None:
                    return None
                stack[0] = updated
                continue
            rhs = getattr(instruction, "rhs", ...)
            lhs = getattr(instruction, "lhs", ...)
            if function := _PHASE_REPLAY_UNARY.get(name):
                if rhs is not None:
                    return None
                argument = operand(lhs, stack)
                if argument is None:
                    return None
                stack.append(
                    ast.Call(
                        func=ast.Name(id=function, ctx=ast.Load()),
                        args=[argument],
                        keywords=[],
                    )
                )
                continue
            if legacy and name not in {
                "ADD",
                "SUB",
                "RSUB",
                "MUL",
                "DIV",
                "RDIV",
                "POW",
                "RPOW",
            }:
                return None
            operator = _PHASE_REPLAY_BINARY.get(name)
            if operator is None:
                return None
            right = operand(rhs, stack)
            left = operand(lhs, stack)
            if left is None or right is None:
                return None
            if name.startswith("R"):
                left, right = right, left
            if legacy and name in {"POW", "RPOW"}:
                exponent = _phase_numeric_literal(right)
                if exponent is None:
                    if not _phase_positive_power_base(_phase_numeric_literal(left)):
                        return None
                elif not _legacy_phase_exponent(exponent, upper_integer=2**63 - 1):
                    return None
            stack.append(ast.BinOp(left=left, op=operator(), right=right))
        return stack[0] if len(stack) == 1 else None

    expression = decode(phase)
    if not legacy:
        return expression
    if expression is not None:
        names = {
            label(parameter): ast.Name(id=name_for(parameter), ctx=ast.Load())
            for parameter in parameters
            if name_for(parameter).isidentifier()
        }
        expression = replace_names(expression, names, final=True)
    if not user_substitution and (expression is not None or not saw_substitution):
        return expression
    # Legacy QPY retains the caller's substitution dictionaries by reference.
    # Check their replay against the immutable, grouped symbolic expression.
    parameter_symbols = (
        {name_for(parameter): parameter.name for parameter in parameters}
        if parameter_name is not None
        else None
    )
    if expression is not None and _phase_substitution_matches(
        phase, expression, parameter_symbols=parameter_symbols
    ):
        return expression
    # The snapshot's own spelling can retain that grouping when replay fails.
    if not allow_snapshot or remaining < 0 or remaining_nodes < 0:
        return None
    return _legacy_phase_snapshot(phase)


def _legacy_phase_snapshot(phase: ParameterExpression) -> ast.expr | None:
    """Recover grouped arithmetic from a bounded, immutable Symengine tree."""
    from symengine import RealDouble

    try:
        native = phase.sympify()
        pending = [native]
        remaining = _MAX_PHASE_REPLAY_NODES
        floats: dict[str, float] = {}
        has_negative_zero = False
        while pending:
            node = pending.pop()
            remaining -= 1
            children = node.args
            if len(pending) + len(children) > remaining:
                return None
            pending.extend(children)
            if isinstance(node, RealDouble):
                token = str(node).removeprefix("-")
                value = float(node)
                number = abs(value)
                has_negative_zero |= value == 0 and math.copysign(1, value) < 0
                if (
                    not math.isfinite(number)
                    or floats.setdefault(token, number) != number
                ):
                    return None
        source = str(native)
        if has_negative_zero:
            # Symengine omits parentheses around a signed zero power base.
            source = source.replace("-0.0**", "(-0.0)**")
        if len(source) > 32 * _MAX_PHASE_REPLAY_NODES:
            return None
        snapshot = ast.parse(source, mode="eval").body
    except (ArithmeticError, RecursionError, RuntimeError, SyntaxError, ValueError):
        return None
    if sum(1 for _ in ast.walk(snapshot)) > _MAX_PHASE_REPLAY_NODES:
        return None
    for node in ast.walk(snapshot):
        if isinstance(node, ast.Constant) and type(node.value) is float:
            spelling = ast.get_source_segment(source, node)
            if spelling is not None and spelling in floats:
                node.value = floats[spelling]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for factor, term in ((node.left, node.right), (node.right, node.left)):
                if not isinstance(factor, ast.BinOp) or not isinstance(
                    factor.op, ast.Div
                ):
                    continue
                numerator = _phase_numeric_literal(factor.left)
                divisor = _phase_numeric_literal(factor.right)
                if (
                    type(numerator) is not int
                    or type(divisor) is not int
                    or not 0 < abs(numerator) < 2**63
                    or not 1 < divisor < 2**63
                    or not any(isinstance(leaf, ast.Name) for leaf in ast.walk(term))
                ):
                    continue
                # OpenQASM truncates a free-standing integer ratio. Fold it
                # into the grouped symbolic product before it is printed.
                left = (
                    term
                    if abs(numerator) == 1
                    else ast.BinOp(
                        left=ast.Constant(value=abs(numerator)),
                        op=ast.Mult(),
                        right=term,
                    )
                )
                right = ast.Constant(value=divisor if numerator > 0 else -divisor)
                node.left, node.op, node.right = left, ast.Div(), right
                break
    if _phase_substitution_matches(phase, snapshot, immutable=True):
        return snapshot
    return None


def _phase_substitution_matches(
    phase: ParameterExpression,
    expression: ast.expr,
    *,
    immutable: bool = False,
    parameter_symbols: Mapping[str, str] | None = None,
) -> bool:
    """Prove bounded scalar arithmetic preserves Symengine's grouping."""
    import symengine

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    functions = {
        name: getattr(symengine, name.replace("arc", "a"))
        for name in _PHASE_REPLAY_UNARY.values()
        if name != "abs"
    }
    functions.update(
        abs=abs, acos=symengine.acos, asin=symengine.asin, atan=symengine.atan
    )
    scalar_terms = 0

    def scalar_term(argument: ast.expr) -> ast.Name:
        """Require bounded arithmetic before treating an operation as one term."""
        nonlocal scalar_terms
        if (
            _qasm_phase_coefficients(polynomial(argument), allow_reciprocals=immutable)
            is None
        ):
            raise ValueError("unsupported scalar phase argument")
        scalar_terms += 1
        return ast.Name(id=f"$scalar{scalar_terms}", ctx=ast.Load())

    def polynomial(node: ast.expr) -> ast.expr:
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in functions
                or len(node.args) != 1
                or node.keywords
            ):
                raise ValueError("unsupported scalar function expression")
            return scalar_term(node.args[0])
        if isinstance(node, ast.UnaryOp):
            return ast.UnaryOp(op=node.op, operand=polynomial(node.operand))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                exponent = _phase_numeric_literal(node.right)
                if exponent is None:
                    if _phase_positive_power_base(_phase_numeric_literal(node.left)):
                        return scalar_term(node.right)
                    if immutable:
                        scalar_term(node.left)
                        return scalar_term(node.right)
                if (
                    exponent is not None
                    and (type(exponent) is float or exponent < 0)
                    and _legacy_phase_exponent(exponent)
                ):
                    return scalar_term(node.left)
            return ast.BinOp(
                left=polynomial(node.left), op=node.op, right=polynomial(node.right)
            )
        return node

    def symbolic(node: ast.expr) -> Any:
        if isinstance(node, ast.Name):
            return symengine.Symbol(
                parameter_symbols.get(node.id, node.id)
                if parameter_symbols is not None
                else node.id
            )
        if isinstance(node, ast.Constant):
            return symengine.sympify(node.value)
        if isinstance(node, ast.UnaryOp):
            term = symbolic(node.operand)
            return -term if isinstance(node.op, ast.USub) else term
        if isinstance(node, ast.BinOp):
            left, right = symbolic(node.left), symbolic(node.right)
            if (
                isinstance(node.op, ast.Pow)
                and _phase_numeric_literal(node.right) is None
            ):
                # A visibly symbolic exponent can simplify to a large integer.
                if not right.free_symbols or not (
                    _phase_positive_power_base(_phase_numeric_literal(node.left))
                    or immutable
                    and (
                        left.free_symbols
                        or _phase_finite_power_base(_phase_numeric_literal(node.left))
                    )
                ):
                    raise ValueError("unsupported symbolic power operands")
            return operations[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return functions[node.func.id](symbolic(node.args[0]))
        raise ValueError("unsupported scalar expression")

    try:
        if (
            _qasm_phase_coefficients(
                polynomial(expression), allow_reciprocals=immutable
            )
            is None
        ):
            return False
        return bool(symbolic(expression) == phase.sympify())
    except (ArithmeticError, RecursionError, RuntimeError, TypeError, ValueError):
        return False


def _qasm_phase_arithmetic_text(
    phase: ParameterExpression, source: str, *, legacy: bool = False
) -> str:
    """Keep the operand grouping that Qiskit's arithmetic display can omit."""
    if not any(operator in source for operator in "+-*/"):
        return source
    try:
        displayed = ast.parse(source, mode="eval").body
    except (SyntaxError, RecursionError):
        return source
    binary = [node for node in ast.walk(displayed) if isinstance(node, ast.BinOp)]
    operators = {type(node.op) for node in binary}
    # The display can lose the sign or parentheses of a signed zero base.
    literal_zero_power = any(
        isinstance(node.op, ast.Pow)
        and (base := _phase_numeric_literal(node.left)) == 0
        and (not legacy or type(base) is float)
        for node in binary
    )
    if (len(binary) < 2 or operators == {ast.Pow}) and not literal_zero_power:
        return source
    if legacy and not operators <= {ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow}:
        return source

    def has_symbolic_divisor(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and any(isinstance(term, ast.Name) for term in ast.walk(node.right))
        )

    dynamic_powers = [
        node
        for node in binary
        if legacy
        and isinstance(node.op, ast.Pow)
        and _phase_numeric_literal(node.right) is None
    ]
    use_snapshot = legacy and (
        literal_zero_power
        or any(has_symbolic_divisor(node) for node in binary)
        or any(
            isinstance(term, ast.Name)
            for power in dynamic_powers
            for term in ast.walk(power.left)
        )
    )
    # Read symbolic divisors and bases from the snapshot. Replay may contain
    # canceled quotient factors or a legacy power that it cannot verify.
    expression = (
        _legacy_phase_snapshot(phase)
        if use_snapshot
        else _phase_replay_expression(phase, legacy=legacy)
    )
    if expression is None and dynamic_powers and not use_snapshot:
        # A prior numeric binding can leave the power without a replay.
        expression = _legacy_phase_snapshot(phase)
        use_snapshot = True
    if expression is None:
        return source
    if legacy:
        from symengine import RealDouble

        for quotient in ast.walk(expression):
            if not isinstance(quotient, ast.BinOp) or not isinstance(
                quotient.op, ast.Div
            ):
                continue
            if use_snapshot and has_symbolic_divisor(quotient):
                continue
            divisor = _phase_numeric_literal(quotient.right)
            # A symbolic numerator avoids OpenQASM's integer division.
            if not divisor or not any(
                isinstance(node, ast.Name) for node in ast.walk(quotient.left)
            ):
                return source
            if type(divisor) is int:
                if abs(divisor) >= 2**63:
                    return source
            else:
                # Symengine represents division by a real literal as a rounded
                # reciprocal product. Keep that coefficient and the original
                # grouping of its symbolic operand.
                reciprocal = float(RealDouble(divisor) ** -1)
                if not math.isfinite(reciprocal):
                    return source
                quotient.left, quotient.op, quotient.right = (
                    ast.Constant(value=reciprocal),
                    ast.Mult(),
                    quotient.left,
                )
    try:
        rebuilt = ast.unparse(expression)
        parsed = ast.parse(rebuilt, mode="eval").body
    except (SyntaxError, RecursionError):
        return source
    if ast.dump(parsed) == ast.dump(displayed):
        return source
    return rebuilt


def _qasm_phase_text(phase: object, *, wire: bool = False) -> str:
    """Print exact scalar phase coefficients or their OpenQASM spelling."""
    if not isinstance(phase, ParameterExpression):
        return str(phase)
    if not hasattr(phase, "_symbol_expr"):
        source = _QASM_PHASE_INTEGER_TOKEN.sub(_qasm_phase_real_literal, str(phase))
        return _qasm_phase_arithmetic_text(phase, source) if wire else source

    # Legacy Qiskit prints through SymPy, which abbreviates binary64 atoms to
    # about 15 digits. Retain its grammar and use round-trip float literals.
    from sympy import sympify
    from sympy.printing.str import StrPrinter

    class PhasePrinter(StrPrinter):
        def _print_Add(self, expression: Any, order: str | None = None) -> str:
            if wire:
                offset, symbolic_terms = expression.as_coeff_Add()
                if offset.is_Rational and offset.q & (offset.q - 1):
                    for term in symbolic_terms.as_ordered_terms():
                        coefficient, factor = term.as_coeff_Mul()
                        if (
                            coefficient.is_Rational
                            and coefficient.q == offset.q
                            and factor.free_symbols
                        ):
                            # Keep the offset in an exact symbolic division.
                            # Leave other terms outside its numerator.
                            numerator = coefficient.p * factor + offset.p
                            fraction = f"({self._print(numerator)})/{offset.q}"
                            remaining = symbolic_terms - term
                            if remaining:
                                return f"{self._print(remaining)} + {fraction}"
                            return fraction
            rendered: str = super()._print_Add(expression, order)
            return rendered

        def _print_Rational(self, number: Any) -> str:
            # OpenQASM applies integer division to a standalone literal
            # fraction such as 1/2, including inside symbolic sums.
            if wire:
                return repr(float(Fraction(int(number.p), int(number.q))))
            rendered: str = super()._print_Rational(number)
            return rendered

        def _print_Pow(self, expression: Any, rational: bool = True) -> str:
            # Keep rational powers in the same syntax as floating powers.
            rendered: str = super()._print_Pow(expression, rational=rational)
            return rendered

        def _print_Float(self, number: Any) -> str:
            if number._prec == 53:
                return repr(float(number))
            rendered: str = super()._print_Float(number)
            return rendered

    rendered: str = PhasePrinter({"full_prec": False}).doprint(sympify(phase.sympify()))
    return (
        _qasm_phase_arithmetic_text(phase, rendered, legacy=True) if wire else rendered
    )


def _is_qasm_scalar_gate(operation: Any) -> bool:
    """Check whether OpenQASM exports a gate's zero-wire action as phases."""
    return isinstance(operation, Gate) and not operation.num_qubits


def _qasm_qft_gate(operation: QFTGate) -> Gate:
    # Native QFT applies the stock transform independently of a cached body.
    gate = Gate(operation.name, operation.num_qubits, [], label=operation.label)
    gate.definition = QFTGate(operation.num_qubits).definition
    return gate


def _qasm_unitary_gate(operation: UnitaryGate) -> Gate:
    """Expose the stock matrix synthesis as a parameterless OpenQASM gate."""
    body = operation.definition
    if body is not None:
        while instructions := {
            item.operation.name
            for item in body.data
            if type(item.operation) is Instruction
            and item.operation.definition is not None
        }:
            # Some SDK synthesizers wrap groups of unitary gates in plain
            # Instructions. OpenQASM can write their leaves as gate calls.
            body = body.decompose(gates_to_decompose=sorted(instructions))
    gate = Gate(operation.name, operation.num_qubits, [], label=operation.label)
    gate.definition = body
    return gate


def _qasm_pauli_gate(operation: PauliGate) -> Gate:
    """Represent a native Pauli word by its quantum definition in OpenQASM."""
    gate = Gate(operation.name, operation.num_qubits, [], label=operation.label)
    # Qiskit's native matrix reads the current word even if a definition
    # was previously cached or replaced. The word is not a numeric angle.
    gate.definition = PauliGate(operation.params[0]).definition
    return gate


def _qasm_controlled_pauli_gate(operation: object) -> Gate | None:
    """Expose a controlled Pauli's executed definition without angle arguments."""
    if (
        not isinstance(operation, ControlledGate)
        or type(operation) is not ControlledGate
        or type(operation.base_gate) is not PauliGate
    ):
        return None
    body = operation.definition
    if body is None or body.num_parameters:
        return None
    # A controlled Pauli executes its definition. Its word describes the
    # original target but is not an OpenQASM argument.
    gate = Gate(operation.name, operation.num_qubits, [], label=operation.label)
    gate.definition = body
    return gate


def _qasm_diagonal_gate(operation: DiagonalGate) -> Gate | None:
    """Expose the executed diagonal definition as a zero-argument gate."""
    body = operation.definition
    if (
        body is None
        or body.num_qubits != operation.num_qubits
        or body.num_clbits
        or body.num_parameters
    ):
        return None
    definition = body.copy_empty_like()
    if definition.global_phase != body.global_phase:
        # A negative phase can round to a full turn in the native header.
        # Copying that header normalizes it again, losing its binary64 value.
        definition.append(GlobalPhaseGate(body.global_phase), [])
    for item in body.data:
        gate = item.operation
        if type(gate) is UCRZGate:
            # Qiskit wraps these rotations in an ordinary instruction.
            # Expose its RZ/CX body, preserving both scope phases.
            rotation = gate.definition
            if rotation is None:
                return None
            definition.compose(rotation.decompose(), qubits=item.qubits, inplace=True)
        else:
            definition.append(item)
    portable = Gate(operation.name, operation.num_qubits, [], label=operation.label)
    portable.definition = definition
    return portable


def _qasm_gate_wire_literal(match: re.Match[str]) -> str:
    digits = match[0]
    if (
        digits == _QASM_SIGNED_INTEGER_LIMIT
        and match.string[match.start() - 1 : match.start()] == "-"
    ):
        # Qiskit spells the binary64 value at this boundary with trailing
        # decimal zeros. This exact spelling is a representable signed int.
        return digits
    return _qasm_phase_real_literal(match)


def _qasm_gate_argument_text(
    value: ParameterExpression,
    *,
    wire: bool = False,
    loop_indices: Sequence[Parameter] = (),
) -> str:
    """Preserve exact coefficients and grouping in emitted gate arguments."""
    if hasattr(value, "_symbol_expr"):
        # The legacy display can distribute a quotient across its sum, even
        # when that would leave a standalone integer division in OpenQASM.
        displayed = _qasm_phase_text(value)
        source = _qasm_phase_arithmetic_text(value, displayed, legacy=True)
        if wire and source != displayed and source.startswith("0 + ("):
            # Legacy replay can introduce a zero accumulator around a grouped
            # angle. OpenQASM cannot add an integer to that angle.
            return "0.0" + source[1:]
        return source
    if loop_indices and len(parameters := value.parameters) == 1:
        (parameter,) = parameters
        if any(parameter.uuid == index.uuid for index in loop_indices):
            node = _phase_replay_expression(value, legacy=False, allow_snapshot=False)
            coefficient = _literal_parameter_scale(node, parameter.name)
            if isinstance(coefficient, float) and coefficient.is_integer():
                # The accelerated display drops the decimal point. An
                # integer product can bind differently for large indices.
                return f"{coefficient!r}*{parameter.name}"
    source = str(value)
    if _QASM_GATE_MATH_SYNTAX.search(source):
        source = _QASM_PHASE_INTEGER_TOKEN.sub(_qasm_phase_real_literal, source)
        return _qasm_phase_arithmetic_text(value, source)
    if wire:
        return _QASM_PHASE_INTEGER_TOKEN.sub(_qasm_gate_wire_literal, source)
    return source


def _gate_argument_manifest_value(value: object) -> object:
    if isinstance(value, ParameterExpression) and not isinstance(value, Parameter):
        return {"type": type(value).__name__, "repr": _qasm_gate_argument_text(value)}
    return value


def _qasm_phase_with_arithmetic(
    argument: str,
    operations: tuple[_DeferredPhaseOperation, ...],
) -> str:
    for operation in operations:
        if isinstance(operation, _DeferredPhaseProduct):
            argument = f"({argument}) * {operation.multiplier!r}"
        else:
            argument = f"({argument}) / {operation.divisor}"
            if operation.function is not None:
                argument = f"{operation.function}({argument})"
    return argument


def _argument_parameters(gate: Gate) -> set[Parameter]:
    return _qasm_argument_parameters(gate.params)


def _qasm_argument_parameters(arguments: Iterable[object]) -> set[Parameter]:
    return {
        parameter
        for argument in arguments
        if isinstance(argument, ParameterExpression)
        for parameter in argument.parameters
    }


def _qasm_scalar_terms(
    gate: Gate, active: frozenset[int] = frozenset()
) -> Iterator[
    tuple[float | ParameterExpression, _PhaseBinding] | _DeferredScalarPhaseGate
]:
    """Expand exactly the expressions emitted for a zero-wire gate."""
    from qiskit.qasm3.exceptions import QASM3ExporterError

    if type(gate) is GlobalPhaseGate:
        yield gate.params[0], "gate"
        return
    if type(gate) is _DeferredScalarPhaseGate:
        if gate.is_parameterized():
            yield gate
        else:
            # A bound copy can still share the SDK definition cache with a
            # different binding. Evaluate this gate's own typed arithmetic.
            for phase in gate._phase_terms():
                yield phase, "gate"
        return
    if id(gate) in active:
        raise QASM3ExporterError(f"recursive definition of gate {gate.name!r}")
    body = gate.definition
    if (
        body is None
        or body.num_qubits
        or body.num_clbits
        or body.num_vars
        or body.num_stretches
    ):
        raise QASM3ExporterError(
            f"cannot export zero-qubit gate '{gate.name}' without a scalar definition"
        )
    if not set(body.parameters) <= _argument_parameters(gate):
        raise QASM3ExporterError(
            f"zero-qubit gate '{gate.name}' has unbound parameters outside its call"
        )
    if _has_qasm3_phase(body):
        yield body.global_phase, "wrapped-gate"
    descendants = active | {id(gate)}
    for item in body.data:
        operation = item.operation
        if not _is_qasm_scalar_gate(operation):
            raise QASM3ExporterError(
                f"zero-qubit gate '{gate.name}' contains a non-scalar instruction"
            )
        yield from _qasm_scalar_terms(operation, descendants)


def _qasm_scalar_phase_terms(
    gate: Gate,
) -> Iterator[tuple[float | ParameterExpression, _PhaseBinding]]:
    """Read the scalar values that distributed phase records can represent."""
    from qiskit.qasm3.exceptions import QASM3ExporterError

    for term in _qasm_scalar_terms(gate):
        if isinstance(term, _DeferredScalarPhaseGate):
            raise QASM3ExporterError(
                "bind a deferred scalar phase scale before recording its phase terms"
            )
        yield term


def _qasm_scalar_phases(gate: Gate) -> Iterator[float | ParameterExpression]:
    for phase, _ in _qasm_scalar_phase_terms(gate):
        yield phase


_COMPARISON_OPERATORS = (
    "EQUAL",
    "NOT_EQUAL",
    "LESS",
    "LESS_EQUAL",
    "GREATER",
    "GREATER_EQUAL",
)
_WIDTH_SENSITIVE_BINARY = (
    "ADD",
    "SUB",
    "MUL",
    "DIV",
    "BIT_AND",
    "BIT_OR",
    "BIT_XOR",
    *_SHIFT_OPERATORS,
)
_QASM_TIMING_CAST_TYPES = (types.Bool, types.Uint, types.Float)


def _qasm_duration_value(
    node: expr.Expr,
) -> tuple[Fraction, int | float | None, str | None] | None:
    from quport.schedule import _constant_duration_value

    try:
        return _constant_duration_value(node)
    except (ArithmeticError, ValueError, RecursionError):
        return None


def _exact_qasm_duration_literal(
    exact: Fraction, unit: str | None
) -> tuple[int | float, str] | None:
    from quport.schedule import _DURATION_SI_DIVISORS

    if unit == "dt" and exact.denominator == 1:
        if 0 <= exact < 2**63:
            return exact.numerator, unit
    if unit == "s" and exact >= 0:
        for literal_unit in ("ns", "us", "ms", "s"):
            scaled = exact * _DURATION_SI_DIVISORS[literal_unit]
            try:
                literal = float(scaled)
            except OverflowError:
                continue
            if literal == scaled:
                return literal, literal_unit
    return None


def _exact_duration_divisor(
    exact: Fraction, unit: str | None, dtype: types.Type
) -> expr.Expr | None:
    if isinstance(dtype, types.Duration):
        if (literal := _exact_qasm_duration_literal(exact, unit)) is not None:
            magnitude, clock = literal
            return expr.lift(getattr(Duration, clock)(magnitude))
    elif unit is None:
        if isinstance(dtype, types.Uint) and (
            exact.denominator == 1
            and 0 < exact
            and exact.numerator.bit_length() <= min(dtype.width, _WORD_BITS)
        ):
            return expr.Value(exact.numerator, dtype)
        if isinstance(dtype, types.Float):
            try:
                number = float(exact)
            except OverflowError:
                return None
            if number == exact and number != 0:
                return expr.Value(number, dtype)
    return None


def _repair_qasm_duration_divisors(node: expr.Expr) -> tuple[expr.Expr, bool]:
    """Replace proved exact divisors that native arithmetic cannot evaluate."""
    if isinstance(node, expr.Binary):
        left, right = node.left, node.right
        updated_left, unavailable_left = _repair_qasm_duration_divisors(left)
        updated_right, unavailable_right = _repair_qasm_duration_divisors(right)
        if (
            node.op is expr.Binary.Op.DIV
            and (value := _qasm_duration_value(updated_right)) is not None
        ):
            exact, rounded, unit = value
            if exact != 0 and (rounded is None or rounded == 0):
                replacement = _exact_duration_divisor(exact, unit, right.type)
                if replacement is None:
                    unavailable_right = True
                else:
                    updated_right, unavailable_right = replacement, False
        if updated_left is not left or updated_right is not right:
            node = expr.Binary(node.op, updated_left, updated_right, node.type)
        return node, unavailable_left or unavailable_right
    if isinstance(node, expr.Cast | expr.Unary):
        operand = node.operand
        updated, unavailable = _repair_qasm_duration_divisors(operand)
        if updated is not operand:
            node = (
                expr.Cast(updated, node.type, implicit=node.implicit)
                if isinstance(node, expr.Cast)
                else expr.Unary(node.op, updated, node.type)
            )
        return node, unavailable
    return node, False


def _exact_qasm_duration_quotient(
    exact: Fraction, unit: str | None
) -> expr.Expr | None:
    """Fallback to a portable quotient with separately representable operands."""
    from quport.schedule import _DURATION_SI_DIVISORS

    if exact < 0 or unit not in {"dt", "s"}:
        return None
    for clock in (("dt",) if unit == "dt" else ("ns", "us", "ms", "s")):
        scaled = exact * _DURATION_SI_DIVISORS.get(clock, 1)
        numerator, denominator = scaled.numerator, scaled.denominator
        try:
            magnitude = numerator if clock == "dt" else float(numerator)
            divisor = float(denominator)
        except OverflowError:
            continue
        if (
            magnitude != numerator
            or divisor != denominator
            or (clock == "dt" and numerator >= 2**63)
        ):
            continue
        literal = getattr(Duration, clock)(magnitude)
        quotient = expr.div(literal, divisor)
        if (value := _qasm_duration_value(quotient)) is not None:
            proved, rounded, proved_unit = value
            if (
                proved == exact
                and rounded is not None
                and rounded >= 0
                and proved_unit == unit
            ):
                return quotient
    return None


def _qasm_constant_duration(
    duration: expr.Expr,
) -> tuple[int | float | expr.Expr, str] | None:
    """Find an exact literal or repair a duration with no native evaluation."""
    from qiskit.qasm3.exceptions import QASM3ExporterError

    value = _qasm_duration_value(duration)
    if value is None:
        return None
    exact, rounded, unit = value
    if exact < 0:
        return None
    if rounded is None:
        if (literal := _exact_qasm_duration_literal(exact, unit)) is not None:
            return literal
        repaired, unavailable = _repair_qasm_duration_divisors(duration)
        if not unavailable and (proof := _qasm_duration_value(repaired)) is not None:
            if (
                proof[0] == exact
                and proof[1] is not None
                and proof[1] >= 0
                and proof[2] == unit
            ):
                return repaired, "expr"
        if (quotient := _exact_qasm_duration_quotient(exact, unit)) is not None:
            return quotient, "expr"
        raise QASM3ExporterError("cannot represent the exact duration in OpenQASM 3")

    pending = [duration]
    while pending:
        operand = pending.pop()
        if operand.type.kind is not types.Duration:
            # A lossy scalar cast can change the duration even when its
            # result can be expressed as a single time literal.
            scalar = _qasm_duration_value(operand)
            if scalar is None or scalar[0] != scalar[1]:
                return None
        elif isinstance(operand, expr.Binary):
            pending.extend((operand.left, operand.right))
        elif isinstance(operand, expr.Cast | expr.Unary):
            pending.append(operand.operand)
    if unit == "dt" and exact != rounded:
        return None
    if unit == "s" and (rounded < 0 or (exact == 0) != (rounded == 0)):
        return None
    return _exact_qasm_duration_literal(exact, unit)


def _qasm_duration_parts(
    duration: Any, unit: str, *, legacy_picoseconds: bool = False
) -> tuple[Any, str]:
    """Use the same portable spelling for exported and recorded durations."""
    if isinstance(duration, expr.Value) and isinstance(duration.value, Duration):
        literal = duration.value
        duration, unit = literal.value(), literal.unit()
    elif isinstance(duration, expr.Expr) and duration.type.kind is types.Duration:
        folded = _qasm_constant_duration(duration) if duration.const else None
        if folded is None:
            from qiskit.qasm3.exceptions import QASM3ExporterError

            repaired, unavailable = _repair_qasm_duration_divisors(duration)
            if unavailable:
                raise QASM3ExporterError(
                    "cannot represent the exact OpenQASM 3 duration divisor"
                )
            # Older Qiskit versions leave a box's unit unset for expressions.
            return repaired, "expr"
        duration, unit = folded
    if unit != "ps" or not legacy_picoseconds:
        if (wide := _wide_si_duration(duration, unit)) is not None:
            return _qasm_constant_duration(wide) or (wide, "expr")
    if duration is not None and unit == "ps":
        # OpenQASM spells picoseconds in nanoseconds. Older Qiskit exporters
        # used the inverse conversion for this unit.
        nanoseconds = duration / 1000
        if not legacy_picoseconds:
            try:
                exact = Fraction(duration)
                seconds_operand = float(duration)
                if (
                    Fraction(nanoseconds) * 1000 != exact
                    and Fraction(seconds_operand) == exact
                ):
                    # One division in seconds preserves both the exact value
                    # and the binary64 evaluation of the picosecond operand.
                    return expr.div(Duration.s(seconds_operand), 10**12), "expr"
            except (ArithmeticError, TypeError, ValueError):
                pass
        return nanoseconds, "ns"
    return duration, unit


def _require_finite_qasm_number(value: object, *, label: str) -> None:
    """Reject values without a finite real literal in the emitted program."""
    message = f"{label} must be a finite real value in OpenQASM 3"
    if isinstance(value, Duration):
        value = value.value()
    if isinstance(value, ParameterExpression) and not value.parameters:
        try:
            value = float(value)
        except (ArithmeticError, TypeError, ValueError) as exc:
            raise ValueError(message) from exc
    if isinstance(value, (complex, np.complexfloating)) or (
        isinstance(value, (float, np.floating)) and not math.isfinite(value)
    ):
        raise ValueError(message)


def _qasm3_dumps_with_phase(
    circuit: QuantumCircuit,
    *,
    input_names: Mapping[Parameter, str],
    tracked_inputs: Sequence[Parameter],
    inherited_aliases: Set[str],
) -> tuple[str, dict[Parameter, str]]:
    """Export circuit phases and instantiated custom gates with Qiskit's builder."""
    from contextlib import contextmanager
    from itertools import count

    from qiskit import qasm3
    from qiskit.circuit.library import CU3Gate, CUGate, RGate
    from qiskit.qasm3 import ast
    from qiskit.qasm3.exceptions import QASM3ExporterError
    from qiskit.qasm3.exporter import (
        BuildScope,
        QASM3Builder,
        SymbolTable,
        _ExprBuilder,
        _gate_canonical_form,
    )
    from qiskit.qasm3.printer import BasicPrinter

    gate_parameter_prefix = _QASM3_GATE_PARAMETER_PREFIX
    parameter_stems = {
        stem
        for parameter in circuit.parameters
        for stem in _qasm3_name_stems(parameter.name)
    }
    parameter_stems.update(input_names.values())
    while any(stem.startswith(gate_parameter_prefix) for stem in parameter_stems):
        gate_parameter_prefix = "_" + gate_parameter_prefix
    gate_contexts = count()
    gate_signatures: dict[int, tuple[Gate, tuple[object, ...]]] = {}
    instantiated_gates: dict[int, tuple[Gate, Gate]] = {}
    instantiated_formals: dict[int, tuple[Parameter, ...]] = {}
    canonical_formal_slots: dict[int, tuple[Parameter, ...]] = {}
    unitary_gates: dict[int, tuple[UnitaryGate, np.ndarray, Gate]] = {}
    mcphase_identifiers: dict[tuple[str, int, int], ast.Identifier] = {}
    active_definitions: set[int] = set()
    switch_assignments: set[int] = set()
    inherited_alias_reservation = object()
    classical_backing_name: str | None = None
    free_inputs = set(_qasm_free_parameters(circuit))

    @contextmanager
    def visiting_definition(gate: Gate) -> Iterator[None]:
        identity = id(gate)
        if identity in active_definitions:
            raise QASM3ExporterError(f"recursive definition of gate {gate.name!r}")
        active_definitions.add(identity)
        try:
            yield
        finally:
            active_definitions.remove(identity)

    def instantiated_gate(gate: Gate) -> Gate:
        identity = id(gate)
        if identity in instantiated_gates:
            return instantiated_gates[identity][1]
        operation = _qasm_pauli_gate(gate) if type(gate) is PauliGate else gate
        controlled_pauli = _qasm_controlled_pauli_gate(gate)
        if controlled_pauli is not None:
            operation = controlled_pauli
        if type(gate) is DiagonalGate:
            diagonal = _qasm_diagonal_gate(gate)
            if diagonal is None:
                raise QASM3ExporterError(
                    f"cannot export the executed definition of gate '{gate.name}'"
                )
            operation = diagonal
        elif type(gate) is QFTGate:
            operation = _qasm_qft_gate(gate)
        body = operation.definition
        if (verified := _verified_qasm_gate_template(gate)) is not None:
            template, _ = verified
            operation = Gate(gate.name, gate.num_qubits, gate.params, label=gate.label)
            operation.definition = template.body
            instantiated_formals[id(operation)] = template.formals
        elif body is not None and body.num_parameters:
            parameters = list(body.parameters)
            arguments = gate.params
            same_arguments = len(arguments) == len(parameters) and all(
                isinstance(argument, Parameter) and argument == parameter
                for argument, parameter in zip(arguments, parameters, strict=True)
            )
            inputs = {
                argument for argument in arguments if isinstance(argument, Parameter)
            }
            if (
                not same_arguments
                and type(gate) in (Gate, ControlledGate)
                and inputs == set(parameters)
                and all(
                    isinstance(argument, ParameterExpression)
                    and argument.parameters
                    and argument.parameters <= inputs
                    or type(argument) in (float, int)
                    and finite_phase_angle(argument) is not None
                    for argument in arguments
                )
            ):
                # Each free input has a bare slot. Keep every authored slot
                # while the body retains its instantiated expression trees.
                arity = len(arguments)
                formals = canonical_formal_slots.get(arity)
                if formals is None:
                    formals = tuple(ParameterVector("quport_control_arg", arity))
                    canonical_formal_slots[arity] = formals
                operation = Gate(
                    gate.name, gate.num_qubits, arguments, label=gate.label
                )
                bindings: dict[Parameter, Parameter] = {}
                for argument, formal in zip(arguments, formals, strict=True):
                    if isinstance(argument, Parameter):
                        bindings.setdefault(argument, formal)
                if type(gate) is Gate:
                    # Name the existing free parameters in call order without
                    # binding or modifying a shared authored definition.
                    originals = {
                        formal: argument for argument, formal in bindings.items()
                    }
                    operation.definition = body
                    instantiated_formals[id(operation)] = tuple(
                        originals.get(formal, formal) for formal in formals
                    )
                else:
                    operation.definition = _assign_qasm_input_identities(body, bindings)
                    if len(formals) != len(parameters):
                        instantiated_formals[id(operation)] = formals
            elif not same_arguments and set(parameters) <= _argument_parameters(gate):
                # A copied or partially bound circuit-to-gate definition already
                # contains the original call expressions. Pass only the free
                # parameters it still needs, by identity and in definition order.
                operation = Gate(
                    gate.name, gate.num_qubits, parameters, label=gate.label
                )
                operation.definition = body
            elif len(arguments) != len(parameters) or (
                type(gate) is Gate and not same_arguments
            ):
                raise QASM3ExporterError(
                    f"gate '{gate.name}' has free definition parameters outside its call"
                )
        instantiated_gates[identity] = (gate, operation)
        return operation

    def unitary_for_export(
        instruction: CircuitInstruction, operation: UnitaryGate
    ) -> Gate:
        renamed = operation.name != "unitary"
        matrix = _qasm_unitary_matrix(instruction, operation)
        if matrix is None:
            if not renamed or operation.definition is None:
                return operation
            # A renamed Python unitary can supply a definition even when its
            # effective matrix is unavailable.
            portable = Gate(
                operation.name, operation.num_qubits, [], label=operation.label
            )
            portable.definition = operation.definition
            return portable

        identity = id(operation)
        previous = unitary_gates.get(identity)
        if previous is not None and _arrays_equal(previous[1], matrix):
            return previous[2]
        native = UnitaryGate(
            matrix,
            label=operation.label,
            check_input=False,
            num_qubits=operation.num_qubits,
        )
        portable = _qasm_unitary_gate(native)
        portable.name = operation.name
        unitary_gates[identity] = (operation, matrix, portable)
        return portable

    def gate_signature(gate: Gate) -> tuple[object, ...]:
        if isinstance(gate, _DeferredControlledPhaseGate | _DeferredScalarPhaseGate):
            state = (
                gate.ctrl_state
                if isinstance(gate, _DeferredControlledPhaseGate)
                else None
            )
            return (
                state,
                gate.factors,
                gate.operations,
                tuple(gate.params),
            )
        if gate._standard_gate is not None:
            # A controlled global phase may be lowered to a standard rotation.
            return (gate._standard_gate, tuple(gate.params)) if gate.params else ()
        identity = id(gate)
        if identity in gate_signatures:
            return gate_signatures[identity][1]
        if (body := gate.definition) is not None:
            with visiting_definition(gate):
                nested = tuple(
                    (position, parameters)
                    for position, item in enumerate(body.data)
                    if isinstance(item.operation, Gate)
                    and (parameters := gate_signature(item.operation))
                )
                signature: tuple[object, ...] = (
                    (body.global_phase, nested)
                    if _has_qasm3_phase(body) or nested
                    else ()
                )
        else:
            signature = ()
        gate_signatures[identity] = (gate, signature)
        return signature

    def has_native_mcphase_definition(gate: MCPhaseGate) -> bool:
        if gate._definition is None:
            return True
        stock = MCPhaseGate(
            gate.params[0], gate.num_ctrl_qubits, ctrl_state=gate.ctrl_state
        )
        return bool(gate.definition == stock.definition) and gate_signature(
            gate
        ) == gate_signature(stock)

    class PhaseSymbols(SymbolTable):
        def __init__(self) -> None:
            super().__init__()
            self.parameter_aliases: dict[Parameter, str] = {}

        def new_context(self) -> PhaseSymbols:
            context = PhaseSymbols()
            context.gates = self.gates
            context.standard_gate_idents = self.standard_gate_idents
            context.user_gate_idents = self.user_gate_idents
            return context

        def can_shadow_symbol(self, name: str) -> bool:
            # Local declarations are hoisted ahead of earlier statements in
            # a block. Keep earlier uses of global wires and inputs intact.
            resource = self.variables[0].get(name)
            return (
                name != classical_backing_name
                # Legacy exporters also register loop binders globally.
                and not (isinstance(resource, Parameter) and resource in free_inputs)
                and not isinstance(
                    resource, (ClassicalRegister, QuantumRegister, Clbit, Qubit)
                )
                and bool(super().can_shadow_symbol(name))
            )

        def escaped_declarable_name(
            self, name: str, *, allow_rename: bool, unique: bool = False
        ) -> str:
            if allow_rename and _qasm3_needs_safe_identifier(name):
                name = _qasm3_symbol_alias(name)
            identifier: str = super().escaped_declarable_name(
                name, allow_rename=allow_rename, unique=unique
            )
            return identifier

        def register_variable(
            self,
            name: str,
            variable: object,
            *,
            allow_rename: bool,
            force_global: bool = False,
            allow_hardware_qubit: bool = False,
        ) -> ast.Identifier:
            if isinstance(variable, Parameter):
                name = self.parameter_aliases.get(variable, name)
                if (
                    variable in input_names
                    and self.variables[0].get(name) is inherited_alias_reservation
                ):
                    del self.variables[0][name]
                if (
                    variable in input_names
                    and name in inherited_aliases
                    and not _QASM3_IDENTIFIER.fullmatch(name)
                    and not self.symbol_defined(name)
                ):
                    # QuPort already checked this identifier from an older
                    # file. Qiskit accepts a narrower Unicode alphabet.
                    scope = 0 if force_global else -1
                    inherited_identifier = ast.Identifier(name)
                    self.variables[scope][name] = variable
                    self.objects[scope][variable] = inherited_identifier
                    return inherited_identifier
            identifier: ast.Identifier = super().register_variable(
                name,
                variable,
                allow_rename=allow_rename,
                force_global=force_global,
                allow_hardware_qubit=allow_hardware_qubit,
            )
            return identifier

        def register_gate(
            self,
            name: str,
            source: Gate,
            params: Iterable[ast.Identifier],
            qubits: Iterable[ast.Identifier],
            body: ast.QuantumBlock,
        ) -> ast.Identifier:
            if any(
                stem.startswith(gate_parameter_prefix)
                for stem in _qasm3_name_stems(name)
            ):
                name = "_" + name
            identifier: ast.Identifier = super().register_gate(
                name, source, params, qubits, body
            )
            return identifier

        def get_gate(self, gate: Gate) -> ast.Identifier | None:
            identifier: ast.Identifier | None = super().get_gate(gate)
            if identifier is not None and gate._standard_gate is None:
                info = self.gates[identifier.string]
                canonical = None if info is None else info.canonical
                if (
                    canonical is not None
                    and canonical is not gate
                    and gate_signature(gate) != gate_signature(canonical)
                ):
                    # Qiskit can equate same-name definitions with small but
                    # nonzero differences in their phases or rotation angles.
                    exact: ast.Identifier | None = self.user_gate_idents.get(id(gate))
                    return exact
            return identifier

    class QuantumGlobalPhase(ast.QuantumInstruction):
        def __init__(
            self,
            terms: Iterable[tuple[ast.Expression, str | None, tuple[int, ...]]],
            controls: Sequence[tuple[int, ast.Expression]] = (),
        ) -> None:
            self.terms = tuple(terms)
            self.controls = controls

    class ClassicalBitBacking(ast.ClassicalDeclaration):
        pass

    class UnsignedForLoop(ast.ForLoopStatement):
        def __init__(self, statement: ast.ForLoopStatement, width: int) -> None:
            # Legacy AST loop nodes have no type field.
            self.indexset = statement.indexset
            self.parameter = statement.parameter
            self.body = statement.body
            self.width = width

    class ClassicalExprBuilder(_ExprBuilder):
        def visit_value(self, node: expr.Value, /) -> ast.Expression:
            _require_finite_qasm_number(node.value, label="a classical literal")
            if isinstance(node.type, types.Uint) and isinstance(node.value, bool):
                # Legacy register conditions can lift a Python bool as Uint.
                return ast.IntegerLiteral(int(node.value))
            rendered: ast.Expression = super().visit_value(node)
            return rendered

        def _preserve_width(
            self, node: expr.Expr, rendered: ast.Expression, *, literal: bool = False
        ) -> ast.Expression:
            if not isinstance(node.type, types.Uint):
                return rendered
            width = node.type.width
            if (literal and isinstance(node, expr.Value)) or (
                isinstance(node, expr.Var)
                and isinstance(node.var, ClassicalRegister)
                and node.var.size < width
            ):
                if (
                    isinstance(rendered, ast.Cast)
                    and isinstance(rendered.type, ast.UintType)
                    and rendered.type.size == width
                ):
                    return rendered
                return ast.Cast(ast.UintType(width), rendered)
            return rendered

        def visit_cast(self, node: expr.Cast, /) -> ast.Expression:
            rendered: ast.Expression = super().visit_cast(node)
            if not node.implicit:
                return rendered
            operand, destination = node.operand, node.type
            source = operand.type
            # The surrounding OpenQASM operator can interpret a bare operand
            # in its original type. Spell safe implicit conversions explicitly.
            if isinstance(destination, types.Bool) and isinstance(source, types.Uint):
                return ast.Cast(
                    ast.BoolType(),
                    self._preserve_width(operand, rendered, literal=True),
                )
            if isinstance(destination, types.Uint) and (
                isinstance(source, types.Bool)
                or isinstance(source, types.Uint)
                and source.width <= destination.width
            ):
                return ast.Cast(
                    ast.UintType(destination.width),
                    self._preserve_width(operand, rendered),
                )
            return rendered

        @staticmethod
        def _contextual_truth(
            node: expr.Expr, rendered: ast.Expression
        ) -> ast.Expression:
            if (
                isinstance(node, expr.Cast)
                and node.implicit
                and isinstance(node.type, types.Bool)
                and isinstance(node.operand.type, types.Uint)
                and isinstance(rendered, ast.Cast)
            ):
                operand: ast.Expression = rendered.operand
                return operand
            return rendered

        def visit_unary(self, node: expr.Unary, /) -> ast.Unary:
            rendered: ast.Unary = super().visit_unary(node)
            if node.op is expr.Unary.Op.BIT_NOT:
                rendered.operand = self._preserve_width(
                    node.operand, rendered.operand, literal=True
                )
            elif node.op is expr.Unary.Op.LOGIC_NOT and isinstance(
                node.operand, expr.Cast
            ):
                value = node.operand.operand
                if isinstance(value, expr.Var) and value.standalone:
                    # A declared variable already supplies the type of !'s operand.
                    rendered.operand = self._contextual_truth(
                        node.operand, rendered.operand
                    )
            return rendered

        def visit_binary(self, node: expr.Binary, /) -> ast.Binary:
            rendered: ast.Binary = super().visit_binary(node)
            operator = node.op.name
            if operator not in _WIDTH_SENSITIVE_BINARY:
                return rendered
            # Widen the inputs before arithmetic, since widening the result
            # cannot recover bits that overflowed in a narrower calculation.
            left, right = node.left, node.right
            shift = operator in _SHIFT_OPERATORS
            # Constant pairs would otherwise be evaluated as untyped arithmetic.
            constant_pair = (
                not shift
                and isinstance(left, expr.Value)
                and isinstance(right, expr.Value)
            )
            rendered.left = self._preserve_width(
                left, rendered.left, literal=shift or constant_pair
            )
            rendered.right = self._preserve_width(
                right, rendered.right, literal=constant_pair
            )
            return rendered

    class ValueExprBuilder(ClassicalExprBuilder):
        def visit_var(self, node: expr.Var, /) -> ast.Expression:
            rendered: ast.Expression = super().visit_var(node)
            return self._preserve_width(node, rendered)

        def visit_binary(self, node: expr.Binary, /) -> ast.Binary:
            rendered = super().visit_binary(node)
            left, right = node.left, node.right
            if (
                node.op.name in _COMPARISON_OPERATORS
                and isinstance(left, expr.Value)
                and isinstance(right, expr.Value)
                and isinstance(left.type, types.Uint)
                and left.type == right.type
                and type(left.value) is int
                and type(right.value) is int
                and min(left.value, right.value) >= 0
                and max(1, left.value.bit_length(), right.value.bit_length())
                < left.type.width
            ):
                # A single typed literal anchors the width of the comparison.
                rendered.left = self._preserve_width(left, rendered.left, literal=True)
            return rendered

        def visit_index(self, node: expr.Index, /) -> ast.Index:
            target, index = node.target, node.index
            if (
                isinstance(target, expr.Var)
                and isinstance(target.var, ClassicalRegister)
                and isinstance(index, expr.Value)
                and type(index.value) is int
                and 0 <= index.value < target.var.size
            ):
                # The bit already exists in the register. Keep the direct read.
                direct: ast.Index = ast.Index(
                    super().visit_var(target), index.accept(self)
                )
                return direct
            rendered: ast.Index = super().visit_index(node)
            rendered.target = self._preserve_width(
                target, rendered.target, literal=True
            )
            rendered.index = self._preserve_width(index, rendered.index)
            return rendered

    class DurationExprBuilder(ClassicalExprBuilder):
        def visit_value(self, node: expr.Value, /) -> ast.Expression:
            if isinstance(node.value, Duration) and node.value.unit() == "ps":
                _require_finite_qasm_number(node.value, label="a duration")
                duration, _ = _qasm_duration_parts(node, "expr")
                if isinstance(duration, expr.Expr):
                    return duration.accept(self)
                return ast.DurationLiteral(duration, ast.DurationUnit.NANOSECOND)
            return super().visit_value(node)

        def visit_cast(self, node: expr.Cast, /) -> ast.Expression:
            if node.implicit and isinstance(node.type, _QASM_TIMING_CAST_TYPES):
                # A duration operand can require a particular numeric type
                # even when its surrounding operator permits another type.
                node = expr.Cast(node.operand, node.type)
            return super().visit_cast(node)

    legacy_loop_indices: list[Parameter] = []

    class PhaseBuilder(QASM3Builder):
        def _ordered_bit_declarations(
            self,
            declarations: list[Any],
            positions: Mapping[
                Qubit | Clbit | QuantumRegister | ClassicalRegister, int
            ],
        ) -> list[Any]:
            ranks = {
                self.symbols.get_variable(resource).string: index
                for resource, index in positions.items()
            }
            return sorted(declarations, key=lambda node: ranks[node.identifier.string])

        def build_quantum_declarations(self) -> list[Any]:
            declarations: list[Any] = super().build_quantum_declarations()
            if not declarations:
                return declarations
            positions = _qasm_declaration_positions(self.scope.circuit)
            if positions is None:
                raise _QasmQubitOrderError(
                    "OpenQASM declarations would change the physical qubit indices"
                )
            return self._ordered_bit_declarations(declarations, positions)

        def hoist_classical_register_declarations(self) -> None:
            nonlocal classical_backing_name
            circuit = self.scope.circuit
            declarations = self._global_classical_forward_declarations
            if _has_overlapping_cregs(circuit):
                if any(not len(register) for register in circuit.cregs):
                    raise ValueError("OpenQASM cannot export an empty classical alias")
                aliases = [
                    self.symbols.register_variable(
                        register.name, register, allow_rename=True
                    )
                    for register in circuit.cregs
                ]
                taken = set(self.symbols.variables[0])
                for scope in _routing_scopes(circuit):
                    taken.update(_qasm3_resource_stems(scope))
                    for item in scope.data:
                        loop = item.operation
                        if isinstance(loop, ForLoopOp) and loop.params[1] is not None:
                            taken.update(_qasm3_name_stems(loop.params[1].name))
                name = _fresh_register_name("quport_classical_bits", taken)
                backing = self.symbols.register_variable(
                    name, object(), allow_rename=False
                )
                classical_backing_name = backing.string
                declarations.append(
                    ClassicalBitBacking(ast.BitArrayType(circuit.num_clbits), backing)
                )
                bit_positions = {bit: index for index, bit in enumerate(circuit.clbits)}
                for bit, index in bit_positions.items():
                    self.symbols.set_object_ident(
                        ast.SubscriptedIdentifier(
                            backing.string, ast.IntegerLiteral(index)
                        ),
                        bit,
                    )
                for alias, register in zip(aliases, circuit.cregs, strict=True):
                    selected = ast.IndexSet(
                        [ast.IntegerLiteral(bit_positions[bit]) for bit in register]
                    )
                    declarations.append(
                        ast.AliasStatement(
                            alias, ast.SubscriptedIdentifier(backing.string, selected)
                        )
                    )
                return
            start = len(declarations)
            super().hoist_classical_register_declarations()
            positions = _qasm_declaration_positions(circuit, classical=True)
            if positions is not None:
                declarations[start:] = self._ordered_bit_declarations(
                    declarations[start:], positions
                )

        def build_expression(self, node: expr.Expr) -> ast.Expression:
            rendered: ast.Expression = node.accept(
                ClassicalExprBuilder(self._lookup_variable_for_expression)
            )
            return rendered

        def _build_value(self, node: expr.Expr) -> ast.Expression:
            rendered: ast.Expression = node.accept(
                ValueExprBuilder(self._lookup_variable_for_expression)
            )
            return rendered

        def _build_predicate(self, node: expr.Expr) -> ast.Expression:
            # An if or while supplies the outer truth conversion itself.
            return ClassicalExprBuilder._contextual_truth(node, self._build_value(node))

        def define_gate(self, gate: Gate) -> ast.Identifier:
            if type(gate) in (RGate, CU3Gate):
                return self._define_rotation(gate)
            with visiting_definition(gate):
                if (formals := instantiated_formals.get(id(gate))) is not None:
                    definition = gate.definition
                    assert definition is not None
                    return self._define_parameterized_gate(gate, definition, formals)
                identifier: ast.Identifier = super().define_gate(gate)
                return identifier

        def _define_rotation(self, gate: Gate) -> ast.Identifier:
            canonical: Gate = _gate_canonical_form(gate)
            definition = QuantumCircuit(canonical.num_qubits)
            if isinstance(canonical, RGate):
                angle, axis = canonical.params
                # Conjugating RX by RZ avoids the quarter-turn offset of U.
                definition.rz(-axis, 0)
                definition.rx(angle, 0)
                definition.rz(axis, 0)
            else:
                assert isinstance(canonical, CU3Gate)
                # CU implements the same controlled matrix at zero phase.
                # Its direct spelling keeps both azimuths independent.
                definition.append(
                    CUGate(*canonical.params, 0, ctrl_state=canonical.ctrl_state),
                    [0, 1],
                )
            return self._define_parameterized_gate(
                canonical, definition, canonical.params
            )

        def _define_parameterized_gate(
            self, gate: Gate, definition: QuantumCircuit, formals: Sequence[Parameter]
        ) -> ast.Identifier:
            with self.new_context(definition, formals=formals):
                parameters = [
                    self.symbols.register_variable(param.name, param, allow_rename=True)
                    for param in formals
                ]
                wires = [
                    self.symbols.register_variable(
                        f"{self.gate_qubit_prefix}_{index}", qubit, allow_rename=True
                    )
                    for index, qubit in enumerate(definition.qubits)
                ]
                body = ast.QuantumBlock(self.build_current_scope())
            identifier: ast.Identifier = self.symbols.register_gate(
                gate.name, gate, parameters, wires, body
            )
            return identifier

        def _build_native_mcphase(
            self, gate: MCPhaseGate, qubits: Sequence[Qubit]
        ) -> ast.QuantumGateCall:
            key = (gate.name, gate.num_ctrl_qubits, gate.ctrl_state)
            identifier = mcphase_identifiers.get(key)
            if identifier is None:
                # The SDK definition already embeds the initial call expression.
                # Use a fresh formal before emitting that expression at the call.
                angle = Parameter("phase")
                canonical = MCPhaseGate(
                    angle, gate.num_ctrl_qubits, ctrl_state=gate.ctrl_state
                )
                identifier = self._define_parameterized_gate(
                    gate, canonical.definition, (angle,)
                )
                mcphase_identifiers[key] = identifier
            statement: ast.QuantumGateCall = ast.QuantumGateCall(
                identifier,
                [self._lookup_bit(qubit) for qubit in qubits],
                parameters=[
                    ast.StringifyAndPray(self._rebind_scoped_parameters(gate.params[0]))
                ],
            )
            return statement

        @contextmanager
        def new_context(
            self, body: QuantumCircuit, *, formals: Sequence[Parameter] | None = None
        ) -> Iterator[BuildScope]:
            # The Qiskit importer sorts formal parameters by name and can fail
            # to bind multiple formals that share names with their call arguments.
            scope_index = next(gate_contexts)
            parameters = list(body.parameters) if formals is None else formals
            width = len(str(len(parameters)))
            with super().new_context(body) as scope:
                self.symbols.parameter_aliases = {
                    parameter: f"{gate_parameter_prefix}{scope_index}_{index:0{width}d}"
                    for index, parameter in enumerate(parameters)
                }
                yield scope

        def _phase_expression(
            self,
            phase: float | ParameterExpression,
            *,
            operations: tuple[_DeferredPhaseOperation, ...] = (),
        ) -> ast.Expression:
            # Use Qiskit's scoped expression spelling without rounding decimal
            # phases to nearby special angles, including zero.
            scoped = self._rebind_scoped_parameters(phase)
            _require_finite_qasm_number(scoped, label="a phase angle")
            source = _qasm_phase_text(scoped, wire=True)
            source = _qasm_phase_with_arithmetic(source, operations)
            # Qiskit prints asin/acos/atan, while OpenQASM spells them with arc.
            expression: ast.Expression = ast.StringifyAndPray(
                re.sub(r"(?<!\w)a(?=(?:sin|cos|tan)\()", "arc", source)
            )
            return expression

        def _phase_term(
            self, phase: float | ParameterExpression, binding: _PhaseBinding
        ) -> tuple[ast.Expression, str | None, tuple[int, ...]]:
            if not isinstance(phase, ParameterExpression) or not phase.parameters:
                return self._phase_expression(phase), None, ()
            return (
                self._phase_expression(phase),
                _QASM_PHASE_BINDING_COMMENTS[binding],
                (),
            )

        def _deferred_phase_term(
            self, gate: _DeferredScalarPhaseGate | _DeferredControlledPhaseGate
        ) -> tuple[ast.Expression, str, tuple[int, ...]]:
            binding = gate.phase_binding
            comment = _QASM_PHASE_BINDING_COMMENTS[binding]
            if binding == "deferred-chain":
                comment = f"{comment} {len(gate.operations)}"
            return (
                self._phase_expression(gate.params[0], operations=gate.operations),
                comment,
                gate.factors,
            )

        def build_current_scope(self) -> list[ast.Statement]:
            body = self.scope.circuit
            statements: list[ast.Statement] = super().build_current_scope()
            stores = [
                item.operation
                for item in body.data
                if isinstance(item.operation, Store)
            ]
            if stores:
                # Filter by statement identity: an authored store can target a
                # register that is also declared at the start of the program.
                assignments = [
                    statement
                    for statement in statements
                    if isinstance(statement, ast.AssignmentStatement)
                    and id(statement) not in switch_assignments
                ]
                if len(stores) != len(assignments):
                    raise QASM3ExporterError(
                        "cannot identify OpenQASM store assignments"
                    )
                for store, statement in zip(stores, assignments, strict=True):
                    value = store.rvalue
                    if (
                        isinstance(value, expr.Value)
                        and isinstance(value.type, types.Uint)
                        and type(value.value) is float
                    ):
                        # Some SDKs store a wide Uint literal as binary64.
                        # Print the exact integer actually held by that value.
                        integer = _stored_uint_literal(value.value, value.type.width)
                        if integer is None:
                            raise QASM3ExporterError(
                                "a classical store requires an unsigned integer value"
                            )
                        statement.rvalue = ast.IntegerLiteral(integer)
                    else:
                        statement.rvalue = self._build_value(value)
                    if isinstance(store.lvalue, expr.Index) and isinstance(
                        statement.lvalue, ast.Index
                    ):
                        statement.lvalue.index = self._build_value(store.lvalue.index)
            if _has_qasm3_phase(body):
                # An early break or continue must carry the body's phase too.
                statements.insert(
                    0,
                    QuantumGlobalPhase([self._phase_term(body.global_phase, "header")]),
                )
            return statements

        def _wide_legacy_condition(
            self, instruction: CircuitInstruction
        ) -> tuple[CircuitInstruction, ast.Binary | None]:
            operation = instruction.operation
            condition = operation.condition
            if not (
                isinstance(condition, tuple)
                and isinstance(condition[0], ClassicalRegister)
                and type(condition[1]) is int
                and condition[1] >= 0
                and condition[1].bit_length() > _WORD_BITS
            ):
                return instruction, None
            register, value = condition
            # The native builder can coerce a wide integer through binary64.
            # Give it a temporary condition to build the unchanged blocks.
            operation = operation.copy()
            operation.condition = (register, 0)
            predicate = ast.Binary(
                ast.Binary.Op.EQUAL,
                self.build_expression(expr.lift(register)),
                ast.IntegerLiteral(value),
            )
            return instruction.replace(operation=operation), predicate

        def build_if_statement(
            self, instruction: CircuitInstruction
        ) -> ast.BranchingStatement:
            native, predicate = self._wide_legacy_condition(instruction)
            branch: ast.BranchingStatement = super().build_if_statement(native)
            condition = instruction.operation.condition
            if predicate is not None:
                branch.condition = predicate
            elif isinstance(condition, expr.Expr):
                branch.condition = self._build_predicate(condition)
            otherwise = branch.false_body
            if otherwise is not None and all(
                isinstance(statement, QuantumGlobalPhase) and not statement.terms
                for statement in otherwise.statements
            ):
                # The importer drops an empty else block. A zero phase keeps
                # it present without adding quantum or classical operands.
                otherwise.statements.append(
                    QuantumGlobalPhase([(ast.IntegerLiteral(0), None, ())])
                )
            return branch

        def build_while_loop(
            self, instruction: CircuitInstruction
        ) -> ast.WhileLoopStatement:
            native, predicate = self._wide_legacy_condition(instruction)
            loop: ast.WhileLoopStatement = super().build_while_loop(native)
            condition = instruction.operation.condition
            if predicate is not None:
                loop.condition = predicate
            elif isinstance(condition, expr.Expr):
                loop.condition = self._build_predicate(condition)
            return loop

        def build_duration(self, duration: Any, unit: str) -> ast.Expression | None:
            if isinstance(duration, ParameterExpression) and duration.parameters:
                raise ValueError(
                    "OpenQASM 3 durations must resolve at compile time. "
                    "Bind the duration parameters before export."
                )
            duration, unit = _qasm_duration_parts(duration, unit)
            _require_finite_qasm_number(duration, label="a duration")
            if unit == "expr" and isinstance(duration, expr.Expr):
                rendered: ast.Expression = duration.accept(
                    DurationExprBuilder(self._lookup_variable_for_expression)
                )
                return rendered
            return super().build_duration(duration, unit)

        def build_for_loop(
            self, instruction: CircuitInstruction
        ) -> ast.ForLoopStatement:
            values, index, body = instruction.operation.params
            if isinstance(index, Parameter):
                legacy_loop_indices.append(index)
            try:
                loop: ast.ForLoopStatement = super().build_for_loop(instruction)
            finally:
                if isinstance(index, Parameter):
                    legacy_loop_indices.pop()
            width = _unused_uint_loop_width(index, values, body)
            return UnsignedForLoop(loop, width) if width is not None else loop

        def build_switch_statement(
            self, instruction: CircuitInstruction
        ) -> Iterable[ast.Statement]:
            operation = instruction.operation
            assert isinstance(operation, SwitchCaseOp)
            # Qiskit declares the parent temporary before exporting its cases,
            # which may create additional temporaries in the same global list.
            declarations = self._global_classical_forward_declarations
            first = len(declarations)
            statements = list(super().build_switch_statement(instruction))
            target = operation.target
            if statements and isinstance(statements[0], ast.AssignmentStatement):
                assignment = statements[0]
                switch_assignments.add(id(assignment))
                if isinstance(target, expr.Expr):
                    assignment.rvalue = self._build_value(target)
            target_type = expr.lift(target).type
            if not isinstance(target_type, types.Uint) or (
                target_type.width < 32 and not isinstance(target, expr.Value)
            ):
                return statements

            declaration = declarations[first] if first < len(declarations) else None
            if (
                len(statements) != 2
                or not isinstance(statements[0], ast.AssignmentStatement)
                or not isinstance(statements[1], ast.SwitchStatement)
                or not isinstance(declaration, ast.ClassicalDeclaration)
                or not isinstance(declaration.type, ast.IntType)
                or declaration.type.size is not None
                or declaration.initializer is not None
                or declaration.identifier is not statements[0].lvalue
                or declaration.identifier is not statements[1].target
            ):
                raise QASM3ExporterError(
                    "cannot preserve the width of this OpenQASM switch selector"
                )
            unsigned = ast.UintType(target_type.width)
            declaration.type = unsigned
            statements[0].rvalue = ast.Cast(unsigned, statements[0].rvalue)
            return statements

        def build_gate_call(self, instruction: CircuitInstruction) -> ast.Statement:
            operation = instruction.operation
            if isinstance(operation, UnitaryGate):
                operation = unitary_for_export(instruction, operation)
                instruction = instruction.replace(operation=operation)
            if type(operation) is PermutationGate:
                # Pass the parameterless SWAP decomposition as the instruction
                # itself. Qiskit 2.2 otherwise reads the call's angle arguments
                # from the original instruction's packed permutation array.
                operation = operation._qasm_decomposition()
                instruction = instruction.replace(operation=operation)
            if isinstance(operation, _DeferredControlledPhaseGate):
                return QuantumGlobalPhase(
                    [self._deferred_phase_term(operation)],
                    [
                        ((operation.ctrl_state >> index) & 1, self._lookup_bit(qubit))
                        for index, qubit in enumerate(instruction.qubits)
                    ],
                )
            if not operation.num_qubits:
                # An OpenQASM gate definition must declare at least one wire.
                return QuantumGlobalPhase(
                    (
                        self._deferred_phase_term(term)
                        if isinstance(term, _DeferredScalarPhaseGate)
                        else self._phase_term(*term)
                    )
                    for term in _qasm_scalar_terms(operation)
                )
            statement: ast.Statement
            if type(operation) is MCPhaseGate and has_native_mcphase_definition(
                operation
            ):
                statement = self._build_native_mcphase(operation, instruction.qubits)
            else:
                if type(operation) in (
                    Gate,
                    ControlledGate,
                    PauliGate,
                    DiagonalGate,
                    MCPhaseGate,
                    QFTGate,
                ):
                    updated = instantiated_gate(operation)
                    if updated is not operation:
                        instruction = instruction.replace(operation=updated)
                statement = super().build_gate_call(instruction)
            if isinstance(statement, ast.QuantumGateCall):
                for parameter in statement.parameters:
                    if isinstance(parameter, ast.StringifyAndPray):
                        value = _closed_gate_parameter(parameter.obj)
                        _require_finite_qasm_number(value, label="a gate angle")
                        if isinstance(value, ParameterExpression) and not isinstance(
                            value, Parameter
                        ):
                            value = _qasm_gate_argument_text(
                                value, wire=True, loop_indices=legacy_loop_indices
                            )
                        parameter.obj = value
            return statement

    class PhasePrinter(BasicPrinter):
        def _visit_DurationLiteral(self, node: ast.DurationLiteral) -> None:
            value = node.value
            if (
                node.unit is not ast.DurationUnit.SAMPLE
                and isinstance(value, (float, np.floating))
                and math.isfinite(value)
                and abs(value) >= 2**53
            ):
                # The shortest floating-point spelling can denote a different
                # exact integer when the OpenQASM loader reads it back.
                node = ast.DurationLiteral(int(value), node.unit)
            super()._visit_DurationLiteral(node)

        def _visit_ClassicalBitBacking(self, node: ClassicalBitBacking) -> None:
            self._start_line()
            self.stream.write(_QASM_CLASSICAL_BACKING_COMMENT + "\n")
            super()._visit_ClassicalDeclaration(node)

        def _visit_QuantumGateCall(self, node: ast.QuantumGateCall) -> None:
            if any(
                isinstance(parameter, ast.StringifyAndPray)
                and isinstance(parameter.obj, str)
                and _QASM_GATE_MATH_SYNTAX.search(parameter.obj)
                for parameter in node.parameters
            ):
                self._start_line()
                self.stream.write(_QASM_GATE_MATH_COMMENT + "\n")
            super()._visit_QuantumGateCall(node)

        def _visit_UnsignedForLoop(self, node: UnsignedForLoop) -> None:
            self._start_line()
            self.stream.write(f"for uint[{node.width}] ")
            self.visit(node.parameter)
            self.stream.write(" in ")
            if isinstance(node.indexset, ast.Range):
                self.stream.write("[")
                self.visit(node.indexset)
                self.stream.write("]")
            else:
                self.visit(node.indexset)
            self.stream.write(" ")
            self.visit(node.body)
            self._end_line()

        def _visit_QuantumGlobalPhase(self, node: QuantumGlobalPhase) -> None:
            for expression, comment, factors in node.terms:
                if comment is not None:
                    self._start_line()
                    self.stream.write(comment + "\n")
                self._start_line()
                for state, controls in groupby(
                    node.controls, key=operator.itemgetter(0)
                ):
                    count = sum(1 for _ in controls)
                    modifier = "ctrl" if state else "negctrl"
                    self.stream.write(
                        modifier if count == 1 else f"{modifier}({count})"
                    )
                    self.stream.write(" @ ")
                for factor in reversed(factors):
                    exponent = str(factor)
                    if 10**16 <= abs(factor) <= float_info.max:
                        rounded = float(factor)
                        if rounded == factor:
                            exponent = repr(rounded)
                    self.stream.write(f"pow({exponent}) @ ")
                self.stream.write("gphase(")
                self.visit(expression)
                self.stream.write(")")
                for index, (_, qubit) in enumerate(node.controls):
                    self.stream.write(", " if index else " ")
                    self.visit(qubit)
                self._end_statement()

    # Qiskit's symbolic angle formatting rounds near-zero rotations to zero
    # and angles near a multiple of pi to that multiple.
    exporter = qasm3.Exporter(disable_constants=True)
    builder = PhaseBuilder(
        circuit,
        includeslist=exporter.includes,
        basis_gates=exporter.basis_gates,
        disable_constants=exporter.disable_constants,
        allow_aliasing=exporter.allow_aliasing,
        experimental=exporter.experimental,
    )
    builder.symbols = PhaseSymbols()
    builder.symbols.parameter_aliases.update(input_names)
    # Reserve prior aliases before Qiskit visits parameters in name order.
    # A new input can escape to an inherited alias despite a distinct origin.
    builder.symbols.variables[0].update(
        dict.fromkeys(inherited_aliases, inherited_alias_reservation)
    )
    with StringIO() as stream:
        PhasePrinter(
            stream, indent=exporter.indent, experimental=exporter.experimental
        ).visit(builder.build_program())
        return stream.getvalue(), {
            parameter: builder.symbols.get_variable(parameter).string
            for parameter in tracked_inputs
        }


def _render_remote_ops_json(
    remote_ops: Iterable[RemoteOp],
    *,
    circuits: Mapping[int, QuantumCircuit] | None = None,
) -> str:
    """Validate remote operations and return their manifest's text."""
    operations: list[RemoteOp] = []
    payload: list[dict[str, Any]] = []
    for idx, op in enumerate(remote_ops):
        if not isinstance(op, RemoteOp):
            raise ValueError(f"remote_ops[{idx}] must be a RemoteOp")
        payload.append(op.to_dict())
        if circuits is not None:
            operations.append(op)
    if circuits is not None:
        for ordinal, positions in _check_bundle_markers(circuits, operations).items():
            record = payload[ordinal]
            record["qpu0_marker"] = positions[record["qpu0"]]
            record["qpu1_marker"] = positions[record["qpu1"]]
            record["markers"] = [
                {"qpu": qpu, "marker": position} for qpu, position in positions.items()
            ]
    return _encodable(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        label="the remote-operation manifest",
    )


def write_distributed_program(
    program: DistributedProgram,
    path: _PathLike,
    *,
    include_empty_circuits: bool = True,
) -> dict[str, Path]:
    """Write a distributed program bundle to a directory.

    The bundle contains one OpenQASM 3 file per local QPU circuit plus a
    standards-compliant ``remote_ops.json`` manifest.  The returned mapping uses
    stable artifact keys (``qpu_<id>`` and ``remote_ops``) so callers can report
    or post-process generated files without re-deriving filenames.  A program
    an earlier bundle left in the directory -- a ``qpu_<id>.qasm`` for a QPU
    this one does not write, or a routed ``qpu_<id>_routed.qasm`` -- is removed,
    as are the ``layout.json`` and schedule summaries a CLI run left: the
    directory holds one bundle. The writer records missing marker positions
    from unique barrier labels and checks stated positions against the labels
    before OpenQASM 3 drops them. Every artifact must be representable before
    any file is written, with local qubit indices preserved by the OpenQASM
    declarations. On Windows, read-only regular artifacts are refused before
    replacement. With ``include_empty_circuits=False``, a circuit with no
    instructions is still kept if it has a phase or a nonidentity placement.
    """
    if not isinstance(program, DistributedProgram):
        raise ValueError("program must be a DistributedProgram")
    if not isinstance(include_empty_circuits, bool):
        raise ValueError("include_empty_circuits must be a boolean")

    out_dir = _coerce_output_path(path, label="path")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError("path must be a directory or a path that does not exist")

    entries: dict[int, QuantumCircuit] = {}
    for qpu, circuit in program.local_circuits.items():
        qpu_id = _validate_manifest_int(qpu, label="local circuit QPU id")
        if not isinstance(circuit, QuantumCircuit):
            raise ValueError(f"local_circuits[{qpu!r}] must be a QuantumCircuit")
        if (
            not include_empty_circuits
            and not circuit.data
            and not _has_qasm3_phase(circuit)
            and _nonidentity_qasm_routing_layout(circuit, qpu_id) is None
        ):
            continue
        entries[qpu_id] = circuit

    # Render every artifact, and check that it encodes, before writing any of
    # them: a bad manifest found after the programs were written would leave
    # new programs beside a stale manifest that no longer matches them.
    rendered: dict[str, str] = {}
    for qpu_id, circuit in sorted(entries.items()):
        try:
            text = qasm3_text(
                circuit, _input_names=program.qasm_input_names, _routing_qpu=qpu_id
            )
        except _QasmQubitOrderError as exc:
            raise ValueError(f"{exc} in the program for QPU {qpu_id}") from exc
        rendered[f"qpu_{qpu_id}"] = _encodable(
            text, label=f"the program for QPU {qpu_id}"
        )
    files = {f"{key}.qasm": text for key, text in rendered.items()}
    files["remote_ops.json"] = _render_remote_ops_json(
        program.remote_ops, circuits=entries
    )
    _write_bundle_files(out_dir, files)
    written = {key: out_dir / f"{key}.qasm" for key in rendered}
    written["remote_ops"] = out_dir / "remote_ops.json"
    return written


def _preflight_bundle_output(out_dir: _PathLike) -> None:
    """Check an existing destination before spending time building its artifacts."""
    directory = Path(out_dir)
    if not directory.is_dir():
        return
    staging = directory / ".quport-write"
    try:
        staging.lstat()
    except FileNotFoundError:
        pass
    else:
        raise OSError(
            f"bundle write already in progress or pending recovery: {staging}"
        )
    _existing_bundle_files(directory, {})


def _write_bundle_files(out_dir: _PathLike, files: Mapping[str, str]) -> None:
    """Publish a bundle, restoring its previous entries if publication fails."""
    requested_directory = Path(out_dir)
    requested_directory.mkdir(parents=True, exist_ok=True)
    directory = requested_directory.resolve(strict=True)
    observed_directory = directory.stat()
    verify_output_directory(requested_directory, observed_directory)
    # One directory entry coordinates all publishers, including other CLI
    # processes. Use the resolved path for recovery if a symlink is retargeted.
    # Keep staging if restoration fails so the originals stay available.
    staging = directory / ".quport-write"
    try:
        staging.mkdir()
    except FileExistsError as exc:
        raise OSError(
            f"bundle write already in progress or pending recovery: {staging}"
        ) from exc

    observed_staging = staging.lstat()

    def verify_staging() -> None:
        # A rename can leave a different directory at either path. Backups
        # and cleanup belong to the entry created for this publication only.
        verify_output_directory(directory, observed_directory)
        current = _stat_output_entry(staging)
        if (
            current is None
            or not stat.S_ISDIR(current.st_mode)
            or not os.path.samestat(observed_staging, current)
        ):
            raise OSError(
                f"bundle staging directory changed during publication: {staging}"
            )

    def verify_destination() -> None:
        verify_output_directory(requested_directory, observed_directory)
        verify_staging()

    ready = staging / "new"
    previous = staging / "previous"
    existing: dict[Path, os.stat_result] = {}
    prepared: dict[str, os.stat_result] = {}
    installed: dict[str, os.stat_result] = {}
    publishing = False
    remove_staging = True
    try:
        verify_destination()
        existing = _existing_bundle_files(directory, files)
        ready.mkdir()
        previous.mkdir()
        for name, content in files.items():
            verify_staging()
            artifact = ready / name
            artifact.write_text(content, encoding="utf-8")
            prepared[name] = artifact.lstat()
        verify_destination()
        # Move directory entries, including symlinks and hard links, without
        # changing their referents. Moving stale entries here also makes their
        # removal part of the same rollback as the replacements.
        moved_links: dict[tuple[int, int], os.stat_result] = {}
        for path, observed in existing.items():
            verify_staging()
            identity = (observed.st_dev, observed.st_ino)
            observed = moved_links.get(identity, observed)
            if not _same_output_entry(
                observed, _stat_output_entry(path), check_change_time=True
            ):
                raise OSError(f"bundle artifact changed before publication: {path}")
            backup = previous / path.name
            path.replace(backup)
            # Renaming one hard link changes the inode's change time for all
            # its names. Use the new observation for later links to this file.
            if observed.st_nlink > 1:
                moved = _stat_output_entry(backup)
                if moved is None or not _same_output_entry(observed, moved):
                    raise OSError(f"bundle artifact changed during backup: {path}")
                moved_links[identity] = moved
        verify_destination()
        publishing = True
        for name, observed in prepared.items():
            verify_staging()
            path = directory / name
            if _stat_output_entry(path) is not None:
                raise OSError(f"bundle artifact changed before publication: {path}")
            (ready / name).replace(path)
            current = _stat_output_entry(path)
            if current is None or not _same_output_entry(observed, current):
                raise OSError(f"bundle artifact changed during publication: {path}")
            installed[name] = current
        for name, observed in installed.items():
            path = directory / name
            if not _same_output_entry(
                observed, _stat_output_entry(path), check_change_time=True
            ):
                raise OSError(f"bundle artifact changed during publication: {path}")
        # An independent save can bring back a stale artifact after backup.
        expected_names = {os.path.normcase(name) for name in prepared}
        for path in directory.iterdir():
            if (
                is_bundle_file(path.name)
                and os.path.normcase(path.name) not in expected_names
            ):
                raise OSError(f"bundle artifact changed during publication: {path}")
        verify_destination()
    except BaseException:
        remove_staging = False
        _restore_bundle_files(
            directory,
            ready,
            previous,
            tuple(existing),
            prepared if publishing else {},
            installed,
            verify_staging=verify_staging,
        )
        remove_staging = True
        raise
    finally:
        if remove_staging:
            verify_staging()
            shutil.rmtree(staging)


def _restore_bundle_files(
    directory: Path,
    ready: Path,
    previous: Path,
    existing: Sequence[Path],
    prepared: Mapping[str, os.stat_result],
    installed: Mapping[str, os.stat_result],
    *,
    verify_staging: Callable[[], None],
) -> None:
    """Restore every recoverable entry, retaining backups for blocked ones."""
    try:
        verify_staging()
    except OSError as exc:
        raise OSError(
            f"could not restore the previous bundle from {previous}: {exc}"
        ) from exc
    failure: OSError | None = None
    prepared_entries = {
        os.path.normcase(name): entry for name, entry in prepared.items()
    }
    installed_entries = {
        os.path.normcase(name): entry for name, entry in installed.items()
    }
    # An interrupt can arrive after a rename took effect and before Python
    # resumed. Backups that exist are the originals that actually moved.
    # A file without a post-rename observation still has its staged identity.
    for path in reversed(existing):
        backup = previous / path.name
        try:
            verify_staging()
            if _stat_output_entry(backup) is None:
                continue
            current = _stat_output_entry(path)
            name = os.path.normcase(path.name)
            published = installed_entries.get(name)
            # Absence after an observed install is an independent removal.
            if (
                current is not None or published is not None
            ) and not _same_output_entry(
                published or prepared_entries.get(name),
                current,
                check_change_time=published is not None,
            ):
                raise OSError(f"bundle artifact changed before rollback: {path}")
            backup.replace(path)
        except OSError as exc:
            failure = failure or exc

    # Restoring an original replaces the newly published entry in one step.
    # Only remove newly published files that never had an original.
    old_names = {os.path.normcase(path.name) for path in existing}
    for name, staged_entry in prepared.items():
        if os.path.normcase(name) in old_names:
            continue
        try:
            verify_staging()
            if _stat_output_entry(ready / name) is not None:
                continue
            path = directory / name
            current = _stat_output_entry(path)
            published = installed.get(name)
            if current is not None and not _same_output_entry(
                published or staged_entry,
                current,
                check_change_time=published is not None,
            ):
                raise OSError(f"bundle artifact changed before rollback: {path}")
            path.unlink(missing_ok=True)
        except OSError as exc:
            failure = failure or exc
    if failure is not None:
        raise OSError(
            f"could not restore the previous bundle from {previous}: {failure}"
        ) from failure


#: The summaries ``quport compile-dist`` writes beside its programs and manifest.
_COMPILE_SUMMARIES = ("schedule.json", "schedule_trace.json", "entanglement_plan.json")

#: Every file a bundle may hold, by name, besides its programs.
BUNDLE_FILES = ("remote_ops.json", "layout.json", *_COMPILE_SUMMARIES)

_PROGRAM_NAME = re.compile(r"qpu_(?:0|[1-9][0-9]*)(?:_routed)?\.qasm")


def is_bundle_file(name: str) -> bool:
    """True for a name a bundle's files may have: a program, manifest or summary."""
    return bool(_PROGRAM_NAME.fullmatch(name)) or name in BUNDLE_FILES


def _existing_bundle_files(
    directory: Path, files: Mapping[str, str]
) -> dict[Path, os.stat_result]:
    """Record current and stale artifacts while leaving unrelated entries alone."""
    paths = {os.path.normcase(name): directory / name for name in files}
    for candidate in sorted(directory.iterdir()):
        if is_bundle_file(candidate.name):
            paths.setdefault(os.path.normcase(candidate.name), candidate)

    existing = {}
    for path in paths.values():
        try:
            entry = path.lstat()
        except FileNotFoundError:
            continue
        mode = entry.st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
            raise ValueError(f"bundle artifact path is not a regular file: {path}")
        # Windows can move a read-only file into staging but cannot delete
        # that backup after publication. Refuse it before moving any artifact.
        # Check the directory entry and leave link referents untouched.
        if stat.S_ISREG(mode) and (
            getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_READONLY
        ):
            raise PermissionError(f"cannot replace read-only bundle artifact {path}")
        existing[path] = entry
    return existing


#: Prefix of the label QuPort puts on the barriers that mark remote operations.
#:
#: Barrier labels are transpiler metadata: they survive routing, they are
#: remapped along with the qubit they sit on, and they are not emitted by the
#: OpenQASM writers. That makes them the right carrier for the one thing a
#: routed program cannot otherwise tell you -- which physical qubit a given
#: remote operation ended up on.
REMOTE_BARRIER_LABEL_PREFIX = "quport_remote_"


def remote_barrier_label(ordinal: int) -> str:
    """Return the barrier label marking remote operation ``ordinal``."""
    return f"{REMOTE_BARRIER_LABEL_PREFIX}{_validate_manifest_int(ordinal, label='remote operation ordinal')}"


def _is_barrier(operation: object) -> bool:
    """True for Qiskit's barrier, recognised by class rather than by name.

    A custom gate called ``barrier`` is a gate, and the transpiler keeps it as
    one; treating it as a barrier would drop it from every program.
    """
    return isinstance(operation, Barrier)


def _barrier_statements(operation: object) -> int:
    """Barrier statements ``operation`` puts in an emitted program.

    A barrier is one. A control-flow operation is emitted with its bodies
    inline, so it contributes every barrier inside them; anything else none.
    Marker indices count exactly these, so that a consumer counting barrier
    statements in the OpenQASM file lands on the same one.
    """
    if _is_barrier(operation):
        return 1
    if isinstance(operation, ControlFlowOp):
        return sum(
            _barrier_statements(instruction.operation)
            for block in operation.blocks
            for instruction in block.data
        )
    return 0


def _remote_barrier_ordinal(operation: object) -> int | None:
    """Return the remote-op ordinal a barrier marks, or None if it marks none."""
    if not _is_barrier(operation):
        return None
    label = getattr(operation, "label", None)
    if not isinstance(label, str) or not label.startswith(REMOTE_BARRIER_LABEL_PREFIX):
        return None
    suffix = label[len(REMOTE_BARRIER_LABEL_PREFIX) :]
    if not suffix.isascii() or not suffix.isdecimal():
        return None
    return int(suffix)


def _positioned_barriers(
    circuit: QuantumCircuit,
) -> Iterator[tuple[int, CircuitInstruction]]:
    """Top-level barriers with positions that also count nested statements."""
    position = 0
    for instruction in circuit.data:
        if _is_barrier(instruction.operation):
            yield position, instruction
        position += _barrier_statements(instruction.operation)


def _legacy_three_qpu_markers(
    operation: RemoteOp, labeled: Mapping[int, Sequence[int]]
) -> bool:
    """Check whether the labels establish a missing third marker's order."""
    if (
        operation.operands
        or operation.markers
        or operation.control is not None
        or operation.definition_sha256 is not None
        or operation.params
        or operation.clbits
        or len(labeled) != 3
        or operation.qpu0 not in labeled
        or operation.qpu1 not in labeled
        or any(len(positions) != 1 for positions in labeled.values())
    ):
        return False

    from qiskit.circuit.library import get_standard_gate_name_mapping

    gate = get_standard_gate_name_mapping().get(operation.name)
    return (
        isinstance(gate, Gate)
        and is_standard_gate(gate)
        and gate.num_qubits == 3
        and not gate.params
    )


def _check_bundle_markers(
    circuits: Mapping[int, QuantumCircuit], remote_ops: Sequence[RemoteOp]
) -> dict[int, dict[int, int]]:
    """Validate marker references and recover positions supplied only by labels."""
    sites = {
        qpu: dict(_positioned_barriers(circuit)) for qpu, circuit in circuits.items()
    }
    labels: dict[int, dict[int, list[int]]] = {}
    for qpu, barriers in sites.items():
        for barrier_position, barrier in barriers.items():
            ordinal = _remote_barrier_ordinal(barrier.operation)
            if ordinal is not None:
                if ordinal >= len(remote_ops):
                    raise ValueError(
                        f"program for QPU {qpu} has an unexpected marker for "
                        f"remote operation {ordinal}"
                    )
                labels.setdefault(ordinal, {}).setdefault(qpu, []).append(
                    barrier_position
                )
    claimed: set[tuple[int, int]] = set()
    source_indices: set[int] = set()
    indices_without_phases: set[int] = set()
    recovered: dict[int, dict[int, int]] = {}
    for ordinal, operation in enumerate(remote_ops):
        if operation.index in source_indices:
            raise ValueError(
                f"multiple remote operations name source instruction {operation.index}"
            )
        source_indices.add(operation.index)
        offset = operation.index_without_phases
        if offset is not None:
            if offset in indices_without_phases:
                raise ValueError(
                    f"multiple remote operations give index_without_phases {offset}"
                )
            indices_without_phases.add(offset)
        qubits: dict[int, list[int]] = {}
        if operation.operands:
            for qpu, phys in operation.operands:
                qubits.setdefault(qpu, []).append(phys)
        else:
            qubits = {
                operation.qpu0: [operation.q0_phys],
                operation.qpu1: [operation.q1_phys],
            }
        involved = list(
            dict.fromkeys([*qubits, *(qpu for qpu, _ in operation.markers)])
        )
        labeled = labels.get(ordinal, {})
        legacy_third = None
        if extra := labeled.keys() - involved:
            if len(extra) != 1 or not _legacy_three_qpu_markers(operation, labeled):
                raise ValueError(
                    f"remote operation {ordinal} has marker labels on unlisted "
                    f"QPUs {sorted(extra)}; record all operands and markers"
                )
            (legacy_third,) = extra
            involved.append(legacy_third)
        marker_at = _manifest_marker_positions(ordinal, operation, involved)
        inferred = False
        for qpu in involved:
            circuit = circuits.get(qpu)
            if circuit is None:
                raise ValueError(
                    f"remote operation {ordinal} references QPU {qpu}, "
                    "but the bundle has no program for it"
                )
            position = marker_at.get(qpu)
            matches = labeled.get(qpu, [])
            if position is None:
                if len(matches) != 1:
                    raise ValueError(
                        f"remote operation {ordinal} on QPU {qpu} has no marker "
                        "position or uniquely labeled marker"
                    )
                position = marker_at[qpu] = matches[0]
                inferred = True
            if (qpu, position) in claimed:
                raise ValueError(
                    f"multiple remote operations reference barrier {position} on QPU {qpu}"
                )
            claimed.add((qpu, position))
            marker = sites[qpu].get(position)
            if marker is None:
                raise ValueError(
                    f"remote operation {ordinal} references missing marker "
                    f"at barrier {position} on QPU {qpu}"
                )
            if _remote_barrier_ordinal(marker.operation) not in (None, ordinal):
                raise ValueError(
                    f"barrier {position} on QPU {qpu} labels a different remote operation"
                )
            if matches and matches != [position]:
                raise ValueError(
                    f"marker position {position} on QPU {qpu} disagrees with "
                    f"the labeled barriers for remote operation {ordinal}: {matches}"
                )
            expected = qubits.get(qpu, [])
            actual = [circuit.find_bit(bit).index for bit in marker.qubits]
            if (
                not actual
                or actual[: len(expected)] != expected
                or (operation.operands and len(actual) > len(expected) + 1)
                or (legacy_third is not None and len(actual) > 2)
                or (
                    qpu == legacy_third
                    and actual[0] in (operation.q0_phys, operation.q1_phys)
                )
            ):
                raise ValueError(
                    f"barrier {position} on QPU {qpu} does not mark the operands "
                    f"of remote operation {ordinal}"
                )
        if inferred:
            recovered[ordinal] = {qpu: marker_at[qpu] for qpu in involved}
    return recovered


def remap_remote_ops_to_routed(
    remote_ops: Sequence[RemoteOp],
    local_routed: Mapping[int, QuantumCircuit],
) -> list[RemoteOp]:
    """Re-express remote operations in the labelling of *routed* local programs.

    Why this is needed
    ------------------
    :func:`split_into_qpus` records each remote operation's physical qubits as
    they stand in the circuit it split. Routing each local program afterwards
    can permute qubits inside a QPU -- it always does unless the intra-QPU
    topology is a clique -- so those indices stop pointing at the state they
    named. Shipping the original manifest next to routed programs would tell a
    consumer to wire the remote gate to the wrong qubit.

    The routed circuits already hold the answer: the transpiler remaps the
    synchronization barriers along with everything else, so the barrier marking
    a remote operation sits on exactly the qubit that operation must use. This
    function reads those barriers back, identifying them by the label
    :func:`remote_barrier_label` attached at split time.

    Returns
    -------
    list[RemoteOp]
        The same operations, in the same order, with ``q0_phys``, ``q1_phys``
        and ``operands`` replaced by their post-routing positions, and
        ``qpu0_marker``, ``qpu1_marker`` and ``markers`` by where each marker
        now sits among the routed program's barriers -- routing can move a
        marker past another barrier. Every other field, including the global
        instruction ``index``, is unchanged.

    Raises
    ------
    ValueError
        If the routed programs and the manifest disagree on a marker's
        presence, QPU or operand count.
    """
    if not isinstance(local_routed, Mapping):
        raise ValueError("local_routed must be a mapping of QPU id to circuit")
    entries = _validate_manifest_sequence(remote_ops, label="remote_ops")

    # Remote operation -> QPU -> (routed physical qubits, barrier position)
    markers: dict[int, dict[int, tuple[list[int], int]]] = {}
    for qpu, circuit in local_routed.items():
        qpu_id = _validate_manifest_int(qpu, label="local circuit QPU id")
        if not isinstance(circuit, QuantumCircuit):
            raise ValueError(f"local_routed[{qpu!r}] must be a QuantumCircuit")
        positions = {qubit: index for index, qubit in enumerate(circuit.qubits)}
        for position, instruction in _positioned_barriers(circuit):
            ordinal = _remote_barrier_ordinal(instruction.operation)
            if ordinal is None:
                continue
            if ordinal >= len(entries):
                raise ValueError(
                    f"routed program for QPU {qpu_id} references unknown "
                    f"remote operation {ordinal}"
                )
            on_qpu = markers.setdefault(ordinal, {})
            if qpu_id in on_qpu:
                raise ValueError(
                    f"remote operation {ordinal} is marked twice on QPU {qpu_id}"
                )
            on_qpu[qpu_id] = (
                [positions[qubit] for qubit in instruction.qubits],
                position,
            )

    out: list[RemoteOp] = []
    for ordinal, op in enumerate(entries):
        if not isinstance(op, RemoteOp):
            raise ValueError(f"remote_ops[{ordinal}] must be a RemoteOp")
        # split_into_qpus emits each marker over that QPU's operands in operand
        # order, so its leading qubits are where routing left them: q0_phys and
        # q1_phys are the first on their QPUs, and the operands are read off in
        # turn, QPU by QPU.
        recorded_markers = _validate_manifest_pairs(op.markers, label="markers")
        recorded_operands = _validate_manifest_pairs(op.operands, label="operands")
        operand_qpus = [qpu for qpu, _ in recorded_operands]
        marker_qpus = [qpu for qpu, _ in recorded_markers]
        endpoints = [
            _validate_manifest_int(op.qpu0, label="remote operation qpu0"),
            _validate_manifest_int(op.qpu1, label="remote operation qpu1"),
        ]
        involved = list(dict.fromkeys(operand_qpus or marker_qpus or endpoints))
        if involved[:2] != endpoints:
            raise ValueError(
                f"remote operation {ordinal} names QPUs {endpoints} as its "
                f"first endpoints, but its recorded QPUs are {involved}"
            )
        _manifest_marker_positions(ordinal, op, involved)
        on_qpu = markers.get(ordinal, {})
        # Endpoint-only records never specified all involved QPUs, so only
        # check for extra markers when the operation records its full sides.
        extra = on_qpu.keys() - involved
        if extra and (recorded_markers or recorded_operands):
            raise ValueError(
                f"remote operation {ordinal} has markers on unexpected "
                f"QPUs {sorted(extra)}"
            )
        found = {qpu: _routed_marker(on_qpu, ordinal, qpu) for qpu in involved}
        operands = _marked_operands(
            ordinal, operand_qpus, {qpu: marked for qpu, (marked, _) in found.items()}
        )
        out.append(
            replace(
                op,
                q0_phys=found[op.qpu0][0][0],
                q1_phys=found[op.qpu1][0][0],
                qpu0_marker=found[op.qpu0][1],
                qpu1_marker=found[op.qpu1][1],
                operands=tuple(zip(operand_qpus, operands)),
                markers=tuple((qpu, found[qpu][1]) for qpu, _ in recorded_markers),
            )
        )
    return out


def _routed_marker(
    markers: Mapping[int, tuple[list[int], int]], ordinal: int, qpu: int
) -> tuple[list[int], int]:
    """Return the routed qubits and barrier position of one QPU's marker."""
    entry = markers.get(qpu)
    if entry is None or not entry[0]:
        raise ValueError(
            f"routed program for QPU {qpu} has no marker for remote operation "
            f"{ordinal}; the manifest and the routed circuits are out of step"
        )
    return entry


def _merge_local_phases(
    circuit: QuantumCircuit,
    phases: Sequence[float | ParameterExpression],
    scalar_phases: Sequence[float],
) -> None:
    """Combine routed phases without losing a phase from another program."""
    if not scalar_phases and len(phases) <= 1:
        if phases:
            circuit.global_phase = phases[0]
        return

    numeric = list(scalar_phases)
    scalars: list[float | ParameterExpression] = []
    for phase in phases:
        if isinstance(phase, ParameterExpression):
            scalars.append(phase)
        else:
            numeric.append(phase)
    if any(not math.isfinite(value) for value in numeric):
        for phase in phases:
            circuit.global_phase += phase
        for phase in scalar_phases:
            circuit.append(GlobalPhaseGate(phase), [])
        return

    total = sum(map(Fraction, numeric), Fraction())
    if scalar_phases:
        # A gate's angle need not have Qiskit's header normalization. A binary
        # approximation to a full turn cannot accurately reduce a raw angle.
        corrections = split_raw_phase(total)
    else:
        rounded = 0.0
        for value in numeric:
            rounded = (rounded + value) % math.tau
        principal, corrections = split_numeric_phase(total)
        if not scalars and principal == rounded:
            circuit.global_phase = principal
        elif principal:
            scalars.append(principal)

    # Independent factors avoid symbolic simplification. Applying a recovered
    # offset last also avoids rounding it away in an intermediate gate product.
    for phase in (*scalars, *corrections):
        circuit.append(GlobalPhaseGate(phase), [])


class _MissingLocalMeasurement(ValueError):
    """A per-QPU program lost a direct measurement from the mapped circuit."""


def _remote_marker_bounds_by_wire(
    remote_at: Mapping[int, list[int]],
    ordinal_at: Mapping[int, int],
    marker_at: Mapping[tuple[int, int], int],
    arch: MultiQPUArchitecture,
) -> dict[int, list[tuple[int, int, int]]]:
    """Index the earliest and latest program markers on each mapped wire."""
    by_wire: dict[int, list[tuple[int, int]]] = {}
    for source, operands in remote_at.items():
        ordinal = ordinal_at[source]
        for wire in operands:
            program = marker_at.get((ordinal, arch.qpu_of_phys(wire)))
            if program is not None:
                by_wire.setdefault(wire, []).append((source, program))

    bounds = {}
    for wire, pairs in by_wire.items():
        sources = [source for source, _ in pairs]
        programs = [program for _, program in pairs]
        future = tuple(accumulate(reversed(programs), min))
        bounds[wire] = list(
            zip(sources, accumulate(programs, max), reversed(future), strict=True)
        )
    return bounds


@cache
def _fixed_clifford_gates() -> dict[str, tuple[Gate, np.ndarray]]:
    """Use the SDK's packed matrices for its fixed one-wire Clifford gates."""
    from qiskit.circuit.library import get_standard_gate_name_mapping

    standard = get_standard_gate_name_mapping()
    return {
        name: (gate, matrix)
        for name in ("id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg")
        if isinstance(gate := standard[name], Gate)
        and (matrix := CircuitInstruction(gate).matrix) is not None
    }


def _literal_bool_box_branch(box: BoxOp) -> Sequence[CircuitInstruction] | None:
    """Select the branch of a closed box with one literal Boolean assignment."""
    (body,) = box.blocks
    if (
        box.num_qubits != 1
        or box.num_clbits
        or box.duration is not None
        or body.num_input_vars
        or body.num_captured_vars
        or body.num_declared_vars != 1
        or body.num_stretches
        or len(body.data) != 2
    ):
        return None
    (variable,) = body.iter_declared_vars()
    initialize, conditional = (item.operation for item in body.data)
    if not (
        type(initialize) is Store
        and initialize.lvalue == variable
        and isinstance(value := initialize.rvalue, expr.Value)
        and isinstance(value.type, types.Bool)
        and type(value.value) in (bool, int)
        and value.value in (0, 1)
        and type(conditional) is IfElseOp
        and conditional.condition == variable
        and conditional.num_qubits == 1
        and not conditional.num_clbits
    ):
        return None
    chosen = int(not value.value)
    return conditional.blocks[chosen].data if chosen < len(conditional.blocks) else ()


def _append_fixed_clifford_leaf(
    canonical: QuantumCircuit, item: CircuitInstruction
) -> bool:
    """Append a checked native gate or one flat, bound Clifford definition."""
    operation = item.operation
    if _is_barrier(operation):
        return True
    if len(item.qubits) != 1 or item.clbits:
        return False

    leaves: Sequence[CircuitInstruction] = (item,)
    if type(operation) is Gate:
        definition = operation._definition
        if (
            not isinstance(definition, QuantumCircuit)
            or definition.num_qubits != 1
            or definition.num_clbits
            or definition.num_vars
            or definition.num_stretches
            or definition.num_parameters
            or finite_phase_angle(definition.global_phase) is None
            or operation.params
            or _has_custom_matrix(operation)
            or item.matrix is not None
        ):
            return False
        leaves = definition.data

    native = _fixed_clifford_gates()
    for leaf in leaves:
        gate = leaf.operation
        if _is_barrier(gate):
            continue
        recognized = native.get(gate.name)
        if len(leaf.qubits) != 1 or leaf.clbits or recognized is None:
            return False
        native_gate, matrix = recognized
        if type(gate) not in (
            type(native_gate),
            native_gate.base_class,
        ) or not np.array_equal(leaf.matrix, matrix):
            return False
        canonical.append(native_gate, [0])
    return True


def _isolated_clifford_action(
    instructions: Iterable[CircuitInstruction],
) -> Clifford | None:
    """Prove an isolated wire's action up to global phase when it is Clifford."""
    canonical = QuantumCircuit(1)
    for item in instructions:
        operation = item.operation
        unitary_items = (
            _literal_bool_box_branch(operation) if type(operation) is BoxOp else (item,)
        )
        if unitary_items is None or not all(
            _append_fixed_clifford_leaf(canonical, leaf) for leaf in unitary_items
        ):
            return None
    return Clifford(canonical)


def _check_isolated_store_wires(
    mapped: QuantumCircuit,
    placements: Mapping[int, tuple[int, int]],
    data: Mapping[int, Sequence[CircuitInstruction]],
    queues: Mapping[int, Mapping[int, deque[int]]],
) -> None:
    """Compare proved actions without inferring identities of local gates."""
    source: dict[Qubit, list[CircuitInstruction]] = {
        mapped.qubits[wire]: [] for wire in placements
    }
    for item in mapped.data:
        for qubit in item.qubits:
            if qubit in source:
                source[qubit].append(item)
    for wire, (qpu, physical) in placements.items():
        expected = _isolated_clifford_action(source[mapped.qubits[wire]])
        if expected is None:
            continue
        actual = _isolated_clifford_action(
            data[qpu][index] for index in queues[qpu][physical]
        )
        if actual is not None and actual != expected:
            raise ValueError(
                f"program for QPU {qpu} changed the isolated Clifford action on source "
                f"wire {wire} with a scoped classical store"
            )


def reassemble_distributed_program(
    mapped: QuantumCircuit,
    local_routed: Mapping[int, QuantumCircuit],
    remote_ops: Sequence[RemoteOp],
    arch: MultiQPUArchitecture,
    *,
    restore_layout: bool = True,
    routing_permutation: Sequence[int] | None = None,
) -> QuantumCircuit:
    """Merge per-QPU programs and a remote-op manifest back into one circuit.

    This is the inverse of :func:`split_into_qpus` and the check that the pieces
    a distributed compile emits still describe the circuit they came from. The
    reassembled circuit is not meant to be executed -- the whole point of
    distributed compilation is that these programs run on separate devices --
    but it is directly comparable with the mapped circuit, which is what
    :func:`quport.protocol.verify_distributed_program` does with it.

    Ordering
    --------
    A distributed program is a **partial** order, not a linear one. Within a QPU
    the constraint is per *qubit*: two instructions touching disjoint qubits may
    run in either order, and routing routinely emits them in an order that
    differs from the manifest's. Merging therefore follows qubit dataflow --
    an instruction runs once it is first in line on every qubit it touches --
    and a remote operation runs once its marker leads on every QPU it involves.

    Classical bits are dataflow too, and they cross QPUs: a conditional on one
    QPU can read a bit measured on another. The per-QPU programs do not record
    that order -- each sees only its own accesses -- so it is taken from
    ``mapped``: an instruction that touches a classical bit runs only once every
    earlier access to that bit, on whichever QPU, has run.

    That is also the contract a consumer of the artifacts has to honour: reading
    each program strictly linearly can deadlock, because two QPUs can list the
    same pair of remote operations in opposite orders when they sit on disjoint
    qubits.

    Parameters
    ----------
    mapped:
        The circuit the programs were split from. Its width, its classical bits
        and registers, the order in which its instructions access each
        classical bit, and the operations named by ``remote_ops[k].index`` are
        used -- the last is how parameters and custom gates survive the round
        trip exactly. When recorded, ``index_without_phases`` identifies the
        same instruction after OpenQASM folds scalar gates. Its other operations
        are taken from the programs. A reloaded control block may reorder its
        formal qubits when the manifest records ``source_operands``.
    local_routed:
        Per-QPU programs, routed or not. Both are accepted; an unrouted program
        simply has an identity layout. If OpenQASM omitted a barrier's label,
        its manifest position identifies it. Loose bits and renamed classical
        registers from OpenQASM are matched in declaration order. Symbolic
        inputs read from OpenQASM recover their source parameter identities.
        Each program's global phase is included in the merged circuit.
    remote_ops:
        The manifest matching ``local_routed``. Pass
        :attr:`~quport.compiler.DistributedCompileResult.routed_remote_ops` for
        routed programs and ``program.remote_ops`` for unrouted ones.
    restore_layout:
        Apply each live QPU program's initial placement and undo its final
        permutation so the result starts and ends in the mapped circuit's
        qubit labelling. Without this, the result retains the programs' physical
        wire order.
    routing_permutation:
        Where every physical qubit of the mapped circuit ends after local
        routing, including ancillas. Pass the ``routing_permutation`` field of
        ``layout.json`` for reloaded OpenQASM programs. The permutation must
        preserve QPU blocks and agree with nontrivial layouts in live programs.
        This parameter requires ``restore_layout=True``.

    Raises
    ------
    ValueError
        If the manifest or its markers fail to match the mapped operations,
        or the programs impose contradictory orders on remote operations or
        classical bits. An invalid or conflicting routing permutation also
        raises ``ValueError``.
    """
    if not isinstance(mapped, QuantumCircuit):
        raise ValueError("mapped must be a QuantumCircuit")
    if not isinstance(local_routed, Mapping):
        raise ValueError("local_routed must be a mapping of QPU id to circuit")
    if not isinstance(arch, MultiQPUArchitecture):
        raise ValueError("arch must be a MultiQPUArchitecture")
    if not isinstance(remote_ops, Sequence) or isinstance(
        remote_ops, str | bytes | bytearray | memoryview
    ):
        raise ValueError("remote_ops must be a sequence of RemoteOp")
    if routing_permutation is not None and not restore_layout:
        raise ValueError("routing_permutation requires restore_layout=True")
    mapped = _packed_operand_view(mapped)
    reject_classical_storage(mapped, what="reassemble_distributed_program")
    _reject_unscoped_loop_exits(mapped)
    mapped_at = {qubit: index for index, qubit in enumerate(mapped.qubits)}
    clbit_declarations = _qasm_clbit_declarations(mapped)
    phase_names = cache(partial(_qasm_phase_input_names, mapped))
    remote_at: dict[int, list[int]] = {}
    indices_without_phases: list[int] = []
    for index, instruction in enumerate(mapped.data):
        if _is_qasm_scalar_gate(instruction.operation):
            continue
        indices_without_phases.append(index)
        if _is_barrier(instruction.operation):
            continue
        physical = [mapped_at[qubit] for qubit in instruction.qubits]
        if len({arch.qpu_of_phys(qubit) for qubit in physical}) > 1:
            remote_at[index] = physical

    # A manifest read back from JSON is a list of dicts, and one from other
    # programs can name instructions the circuit does not have; both would
    # otherwise fail deep inside the merge.
    named: set[int] = set()
    raw_indices: set[int] = set()
    source_indices: list[int] = []
    marker_qpus_by_ordinal: list[list[int]] = []
    permutations: list[list[int] | None] = []
    phase_upgrades_by_ordinal: dict[int, _VerifiedPhaseUpgrades] = {}
    restore_phase_precision = _symbolic_phase_scale_loses_small_inputs()
    declared_markers: dict[tuple[int, int], int] = {}
    source_input_names: dict[Parameter, str] = {}
    source_inputs: dict[str, Parameter] = {}
    for entry, op in enumerate(remote_ops):
        if not isinstance(op, RemoteOp):
            raise ValueError(f"remote_ops[{entry}] must be a RemoteOp")
        raw_index = _validate_manifest_int(op.index, label=f"remote_ops[{entry}].index")
        if raw_index in raw_indices:
            raise ValueError(
                f"remote_ops[{entry}] names instruction {raw_index}, as an earlier entry does"
            )
        raw_indices.add(raw_index)
        index = raw_index
        offset = _manifest_index_without_phases(op, raw_index)
        if offset is not None:
            if offset >= len(indices_without_phases):
                raise ValueError(
                    f"remote_ops[{entry}] gives index_without_phases {offset}, "
                    "which the mapped circuit does not have"
                )
            index = indices_without_phases[offset]
        if index >= len(mapped.data):
            raise ValueError(
                f"remote_ops[{entry}] names instruction {index}, which the "
                "mapped circuit does not have"
            )
        if index in named:
            raise ValueError(
                f"remote_ops[{entry}] names instruction {index}, as an earlier "
                "entry does"
            )
        mapped_operands = remote_at.get(index)
        if mapped_operands is None:
            raise ValueError(f"remote_ops[{entry}] names a local instruction {index}")
        source_operands = _manifest_source_operands(op)
        wires = None
        permutation = None
        if source_operands:
            if not isinstance(mapped.data[index].operation, ControlFlowOp) or set(
                source_operands
            ) != set(mapped_operands):
                raise ValueError(
                    f"remote_ops[{entry}] source_operands do not match "
                    f"the mapped control instruction {index}"
                )
            slots = {phys: slot for slot, phys in enumerate(source_operands)}
            permutation = [slots[phys] for phys in mapped_operands]
            wires = list(zip(mapped_operands, permutation))
        marker_qpus = [
            arch.qpu_of_phys(phys) for phys in source_operands or mapped_operands
        ]
        first, second, *_ = dict.fromkeys(marker_qpus)
        endpoints = (
            _validate_manifest_int(op.qpu0, label=f"remote_ops[{entry}].qpu0"),
            _validate_manifest_int(op.qpu1, label=f"remote_ops[{entry}].qpu1"),
        )
        if endpoints != (first, second):
            raise ValueError(
                f"remote operation {entry} names QPUs {endpoints}, but "
                f"its first operands on distinct QPUs are on {(first, second)}"
            )
        named.add(index)
        source_indices.append(index)
        marker_qpus_by_ordinal.append(marker_qpus)
        permutations.append(permutation)
        phase_upgrades: _VerifiedPhaseUpgrades | None = (
            {} if restore_phase_precision else None
        )
        operation_inputs = _check_manifest_describes(
            entry,
            op,
            mapped,
            index,
            wires=wires,
            declarations=clbit_declarations,
            phase_names=phase_names,
            phase_upgrades=phase_upgrades,
        )
        if phase_upgrades:
            phase_upgrades_by_ordinal[entry] = phase_upgrades
        for parameter, name in operation_inputs.items():
            if (
                source_input_names.setdefault(parameter, name) != name
                or source_inputs.setdefault(name, parameter) != parameter
            ):
                raise ValueError(
                    f"remote_ops[{entry}] gives conflicting OpenQASM input aliases"
                )
        manifest_positions = _manifest_marker_positions(
            entry, op, list(dict.fromkeys(marker_qpus))
        )
        for qpu, position in manifest_positions.items():
            marker_key = (qpu, position)
            if marker_key in declared_markers:
                raise ValueError(
                    f"remote operations {declared_markers[marker_key]} and {entry} "
                    f"both name barrier {position} on QPU {qpu}"
                )
            declared_markers[marker_key] = entry
    if missing := remote_at.keys() - named:
        raise ValueError(f"remote_ops is missing mapped instructions {sorted(missing)}")
    for qpu in local_routed:
        qpu_id = _validate_manifest_int(qpu, label="local circuit QPU id")
        if qpu_id >= arch.cfg.n_qpus:
            raise ValueError(f"local circuit QPU id {qpu_id} is out of range")

    width = max(arch.n_phys, len(mapped.qubits))
    name = _fresh_register_name("q", (creg.name for creg in mapped.cregs))
    out = QuantumCircuit(QuantumRegister(width, name))
    # Carry the classical side across, so measurements and conditioned
    # operations land on the bits they named in the circuit that was split.
    if mapped.clbits:
        out.add_bits(mapped.clbits)
    for creg in mapped.cregs:
        out.add_register(creg)
    clbit_at = {clbit: index for index, clbit in enumerate(mapped.clbits)}

    def clbit_index(clbit: Any) -> int:
        """Return the merged circuit's index for a program's classical bit."""
        try:
            return clbit_at[clbit]
        except KeyError:  # pragma: no cover - defensive
            raise ValueError(
                "a per-QPU program uses classical bits the mapped circuit "
                "does not have"
            ) from None

    qpus = sorted(local_routed)
    data: dict[int, list[CircuitInstruction]] = {}
    index_of: dict[int, dict[Any, int]] = {}
    queues: dict[int, dict[int, deque[int]]] = {}
    # Per QPU, each classical bit's accesses in program order, like ``queues``
    # for qubits.
    clbit_queues: dict[int, dict[int, deque[int]]] = {}
    classical_at: dict[int, list[list[int]]] = {}
    retired: dict[int, list[bool]] = {}
    marker_at: dict[tuple[int, int], int] = {}
    marker_qubits: dict[tuple[int, int], list[int]] = {}
    # Where each marker sits among its program's barrier statements, which is
    # how a consumer of the emitted files, whose barriers carry no labels,
    # finds it.
    marker_position: dict[tuple[int, int], int] = {}
    phases: list[float | ParameterExpression] = []
    scalar_phases: list[float] = []
    local_measurements: Counter[tuple[int, int]] = Counter()
    local_stores: set[tuple[int, int]] = set()
    owned_store_queues: dict[tuple[int, int | None], deque[int]] = {}
    first_wired_store: dict[int, int] = {}

    def carried_clbits(instruction: Any) -> list[Any]:
        """Map an instruction's classical arguments onto the merged circuit."""
        return [out.clbits[clbit_index(clbit)] for clbit in instruction.clbits]

    mapped_parameters = set(mapped.parameters)
    original_program: DistributedProgram | None = None
    for qpu in qpus:
        circuit = local_routed[qpu]
        if not isinstance(circuit, QuantumCircuit):
            raise ValueError(f"local_routed[{qpu!r}] must be a QuantumCircuit")
        circuit = _packed_operand_view(circuit)
        input_claim = None
        if _QASM_COORDINATED_INPUTS_KEY in circuit.metadata:
            if inputs := _qasm_free_parameters(circuit):
                input_claim = _coordinated_qasm_input_claim(
                    circuit.metadata[_QASM_COORDINATED_INPUTS_KEY],
                    inputs,
                    allow_bound=True,
                )
        reject_classical_storage(circuit, what="reassemble_distributed_program")
        _reject_unscoped_loop_exits(circuit)
        if any(bit not in clbit_at for bit in circuit.clbits):
            circuit = _rebind_qasm_clbits(circuit, mapped)
        if input_claim is not None or any(
            parameter not in mapped_parameters for parameter in circuit.parameters
        ):
            if original_program is None:
                original_program = split_into_qpus(mapped, arch)
            circuit = _rebind_qasm_parameters(
                circuit,
                original_program.local_circuits[qpu],
                source_input_names,
                original_program.qasm_input_names or {},
                input_claim,
            )
        # Use the rebound phase so symbolic inputs match the merged gates.
        if _has_qasm3_phase(circuit):
            phases.append(circuit.global_phase)
        instructions = list(circuit.data)
        positions = {qubit: index for index, qubit in enumerate(circuit.qubits)}
        block = arch.block_of_qpu(qpu)
        owned = set(block.compute + block.comm)
        per_qubit: dict[int, deque[int]] = {}
        per_clbit: dict[int, deque[int]] = {}
        classical_at[qpu] = []
        barriers_before = 0
        for index, instruction in enumerate(instructions):
            operation = instruction.operation
            ordinal = _remote_barrier_ordinal(operation)
            if ordinal is None and _is_barrier(operation):
                # An ordinary label does not override an explicit position.
                ordinal = declared_markers.get((qpu, barriers_before))
            qubits = [positions[qubit] for qubit in instruction.qubits]
            if ordinal is not None or not is_directive(operation):
                if foreign := set(qubits) - owned:
                    raise ValueError(
                        f"program for QPU {qpu} acts on physical qubits "
                        f"{sorted(foreign)} outside its block"
                    )
            if ordinal is not None:
                if (
                    ordinal >= len(marker_qpus_by_ordinal)
                    or qpu not in marker_qpus_by_ordinal[ordinal]
                ):
                    raise ValueError(
                        f"program for QPU {qpu} has an unexpected marker for "
                        f"remote operation {ordinal}"
                    )
                if (ordinal, qpu) in marker_at:
                    raise ValueError(
                        f"remote operation {ordinal} is marked twice on QPU {qpu}"
                    )
                marker_at[(ordinal, qpu)] = index
                marker_qubits[(ordinal, qpu)] = qubits
                marker_position[(ordinal, qpu)] = barriers_before
            barriers_before += _barrier_statements(operation)
            for qubit in qubits:
                per_qubit.setdefault(qubit, deque()).append(index)
            clbit_indices = [
                clbit_index(clbit)
                for clbit in _executed_classical_accesses(instruction)
            ]
            if isinstance(operation, Measure):
                local_measurements[qpu, clbit_indices[0]] += 1
            elif _has_store(operation, reachable_only=True):
                local_stores.add((qpu, index))
                if not clbit_indices:
                    if qubits:
                        first_wired_store.setdefault(qpu, index)
                    for store_wire in tuple(qubits) or (None,):
                        owned_store_queues.setdefault(
                            (qpu, store_wire), deque()
                        ).append(index)
            classical_at[qpu].append(clbit_indices)
            for clbit in clbit_indices:
                per_clbit.setdefault(clbit, deque()).append(index)
        data[qpu] = instructions
        index_of[qpu] = positions
        queues[qpu] = per_qubit
        clbit_queues[qpu] = per_clbit
        retired[qpu] = [False] * len(instructions)

    for (qpu, position), ordinal in declared_markers.items():
        actual = marker_position.get((ordinal, qpu))
        if actual != position:
            where = "has none" if actual is None else f"has it at barrier {actual}"
            raise ValueError(
                f"remote operation {ordinal} puts its marker at barrier "
                f"{position} on QPU {qpu}, but that program {where}; the "
                "manifest does not match these programs"
            )
    marker_instructions = {(qpu, index) for (_, qpu), index in marker_at.items()}

    # Derive classical ownership in source order. A local instruction that
    # routing decomposed accounts for every access its definition makes. Match
    # surviving occurrences against a copy of the routed queues so that two
    # instances of the same instruction can be treated differently.
    unmatched = {
        qpu: {bit: deque(indices) for bit, indices in bit_queues.items()}
        for qpu, bit_queues in clbit_queues.items()
    }
    ordinal_at = {index: ordinal for ordinal, index in enumerate(source_indices)}
    clbit_owners: list[list[tuple[str, int]]] = [[] for _ in mapped.clbits]
    source_measurements: Counter[tuple[int, int]] = Counter()
    measurement_accesses: dict[int, dict[int, int | None]] = {}
    verified_loop_accesses: set[tuple[int, int]] = set()
    other_source_accesses: set[tuple[int, int]] = set()
    differing_guards: list[tuple[int, list[int]]] = []
    register_layouts = (
        {tuple(clbit_at[bit] for bit in register) for register in mapped.cregs}
        if local_stores
        else set()
    )
    owned_store_placement: dict[int, list[int]] = {}
    owned_store_layout: tuple[list[int], list[int]] | None = None
    known_final_placement: set[int] = set()
    terminal_store_placement: set[int] = set()
    stationary_store_wires: dict[int, tuple[int, int]] = {}
    remote_marker_bounds = (
        _remote_marker_bounds_by_wire(remote_at, ordinal_at, marker_at, arch)
        if first_wired_store
        else {}
    )
    mapped_placement_boundaries: dict[int, list[int]] = {}
    if remote_marker_bounds:
        for source_position, source_item in enumerate(mapped.data):
            if not _is_multiwire_operation(source_item):
                continue
            boundary_owners = {
                arch.qpu_of_phys(mapped_at[qubit]) for qubit in source_item.qubits
            }
            for owner_qpu in boundary_owners.intersection(first_wired_store):
                mapped_placement_boundaries.setdefault(owner_qpu, []).append(
                    source_position
                )
    placement_boundaries: dict[int, list[int]] = {}
    checked_anchors: dict[int, list[int]] = {}

    def routed_operands(ordinal: int) -> list[int]:
        if ordinal in checked_anchors:
            return checked_anchors[ordinal]
        operands = _remote_operands(
            ordinal,
            remote_ops[ordinal],
            marker_qpus_by_ordinal[ordinal],
            marker_qubits,
        )
        permutation = permutations[ordinal]
        return (
            operands
            if permutation is None
            else [operands[slot] for slot in permutation]
        )

    def placement_beside_marker(
        qpu: int, source_wire: int, source: int, *, after: bool
    ) -> tuple[int, int, int] | None:
        """Prove placement in a single-wire interval beside a remote marker."""
        if (ordinal := ordinal_at.get(source)) is None:
            return None
        operands = remote_at[source]
        if source_wire not in operands or any(
            (ordinal, owner) not in marker_at
            for owner in marker_qpus_by_ordinal[ordinal]
        ):
            return None
        marker = marker_at[ordinal, qpu]
        actual_operands = routed_operands(ordinal)
        checked_anchors[ordinal] = actual_operands
        placed = actual_operands[operands.index(source_wire)]
        if qpu not in placement_boundaries:
            placement_boundaries[qpu] = [
                index
                for index, item in enumerate(data[qpu])
                if _is_multiwire_operation(item) or (qpu, index) in marker_instructions
            ]
        boundaries = placement_boundaries[qpu]
        boundary = bisect_left(boundaries, marker)
        if after:
            begin = marker
            end = (
                boundaries[boundary + 1]
                if boundary + 1 < len(boundaries)
                else len(data[qpu])
            )
        else:
            begin = boundaries[boundary - 1] if boundary else -1
            end = marker
        return placed, begin, end

    def marker_placement(
        qpu: int, source_wire: int, current_wire: int, position: int
    ) -> tuple[int, int, int] | None:
        source_boundaries = mapped_placement_boundaries.get(qpu, [])
        slot = bisect_left(source_boundaries, position)
        windows = []
        for boundary, after in ((slot - 1, True), (slot, False)):
            if (
                0 <= boundary < len(source_boundaries)
                and (
                    evidence := placement_beside_marker(
                        qpu, source_wire, source_boundaries[boundary], after=after
                    )
                )
                is not None
            ):
                windows.append(evidence)
        candidates = [
            (window, head[0])
            for window in windows
            if (head := owned_store_queues.get((qpu, window[0])))
            and window[1] < head[0] < window[2]
        ]
        if candidates:
            anchor, index = candidates[0]
            if any(candidate[0] != anchor[0] for candidate, _ in candidates[1:]) or any(
                placed != anchor[0] and begin < index < end
                for placed, begin, end in windows
            ):
                raise ValueError(
                    f"remote marker placements disagree for the scoped classical store "
                    f"at instruction {position} on QPU {qpu}"
                )
            return anchor

        # A candidate on the initial or final wire cannot override a marker
        # whose interval covers that instruction. Either its proved wire has
        # the occurrence, or the ordinary queue-head checks reject it.
        if head := owned_store_queues.get((qpu, current_wire)):
            return next(
                (window for window in windows if window[1] < head[0] < window[2]), None
            )
        return None

    for position, instruction in enumerate(mapped.data):
        accesses = [clbit_at[bit] for bit in _executed_classical_accesses(instruction)]
        ordinal = ordinal_at.get(position)
        operation = instruction.operation
        if not accesses:
            if ordinal is not None or not _has_store(operation, reachable_only=True):
                continue
            physical = [mapped_at[qubit] for qubit in instruction.qubits]
            qpu = arch.qpu_of_phys(physical[0]) if physical else _QPU_WITHOUT_QUBITS
            if physical and qpu not in owned_store_placement:
                if owned_store_layout is None:
                    owned_store_layout = _local_routing_positions(
                        local_routed, arch, declared=routing_permutation
                    )
                initial, ending = owned_store_layout
                if routing_permutation is not None or (
                    qpu in local_routed
                    and _local_program_routing_positions(local_routed[qpu], qpu)
                    is not None
                ):
                    known_final_placement.add(qpu)
                # A single-wire suffix cannot transfer state between wires.
                # Its proved final placement also holds at each event in it.
                terminal = (
                    qpu in known_final_placement
                    and qpu in first_wired_store
                    and not any(
                        _is_multiwire_operation(item)
                        and any(
                            arch.qpu_of_phys(mapped_at[qubit]) == qpu
                            for qubit in item.qubits
                        )
                        for item in islice(mapped.data, position, None)
                    )
                    and not any(
                        _is_multiwire_operation(item)
                        for item in islice(data[qpu], first_wired_store[qpu], None)
                    )
                )
                if terminal:
                    terminal_store_placement.add(qpu)
                owned_store_placement[qpu] = ending if terminal else initial
            placement = owned_store_placement.get(qpu, [])
            footprint = {placement[wire] for wire in physical}
            anchor = None
            if len(physical) == 1:
                (source_wire,) = physical
                current_wire = placement[source_wire]
                anchor = marker_placement(qpu, source_wire, current_wire, position)
                if anchor is not None:
                    if anchor[0] != current_wire:
                        if qpu in terminal_store_placement:
                            raise ValueError(
                                f"the final placement for QPU {qpu} disagrees with a "
                                f"remote marker placement for scoped classical store at instruction {position}"
                            )
                        if restore_layout and qpu not in known_final_placement:
                            raise ValueError(
                                f"program for QPU {qpu} needs a final routing layout to "
                                f"restore the scoped classical store at instruction {position}"
                            )
                    footprint = {anchor[0]}
            store_heads = [
                owned_store_queues.get((qpu, slot))
                for slot in tuple(footprint) or (None,)
            ]
            first_store = store_heads[0]
            matches_store = False
            if (
                first_store
                and (anchor is None or anchor[1] < first_store[0] < anchor[2])
                and all(queue and queue[0] == first_store[0] for queue in store_heads)
            ):
                actual = data[qpu][first_store[0]]
                matches_store = footprint == {
                    index_of[qpu][qubit] for qubit in actual.qubits
                } and _local_classical_effects(
                    instruction, clbit_at, register_layouts
                ) == _local_classical_effects(
                    actual, clbit_at, register_layouts
                )
            if not matches_store:
                raise ValueError(
                    f"program for QPU {qpu} changed the physical operands, order, "
                    f"or effects of instruction {position} with a scoped classical store"
                )
            assert first_store
            for wire in physical:
                if bounds := remote_marker_bounds.get(wire):
                    slot = bisect_left(bounds, position, key=operator.itemgetter(0))
                    if (slot and first_store[0] <= bounds[slot - 1][1]) or (
                        slot < len(bounds) and first_store[0] >= bounds[slot][2]
                    ):
                        raise ValueError(
                            f"program for QPU {qpu} moved instruction {position} with "
                            f"a scoped classical store across a remote marker on source wire {wire}"
                        )
            if len(physical) == 1 and owned_store_layout is not None:
                (source_wire,) = physical
                start, end = owned_store_layout
                if (
                    footprint == {start[source_wire]}
                    and start[source_wire] == end[source_wire]
                ):
                    stationary_store_wires[source_wire] = (qpu, start[source_wire])
            local_stores.remove((qpu, first_store[0]))
            for queue in store_heads:
                assert queue
                queue.popleft()
            continue
        if ordinal is None:
            qpu = (
                arch.qpu_of_phys(mapped_at[instruction.qubits[0]])
                if instruction.qubits
                else _QPU_WITHOUT_QUBITS
            )
            owner = ("local", qpu)
            primitive: Mapping[int, int] | None = None
            if isinstance(operation, Measure):
                primitive = {accesses[0]: 1}
            elif isinstance(operation, IfElseOp) and not _has_classical_branch_work(
                operation
            ):
                primitive = {}
            routed = data.get(qpu, [])
            pending_local = unmatched.get(qpu, {})
            if _has_store(operation, reachable_only=True):
                head = pending_local.get(accesses[0])
                if (
                    not head
                    or (qpu, head[0]) not in local_stores
                    or any(
                        not (queue := pending_local.get(bit)) or queue[0] != head[0]
                        for bit in accesses
                    )
                    or _local_classical_effects(instruction, clbit_at, register_layouts)
                    != _local_classical_effects(
                        routed[head[0]], clbit_at, register_layouts
                    )
                ):
                    raise ValueError(
                        f"program for QPU {qpu} changed the classical effects "
                        f"of instruction {position} containing a classical store"
                    )
                local_stores.remove((qpu, head[0]))
            if isinstance(operation, IfElseOp) and _different_retained_local_guard(
                instruction, clbit_at, routed, pending_local
            ):
                differing_guards.append((qpu, accesses))
            replayed = _routed_structured_accesses(
                instruction, clbit_at, routed, pending_local
            )
            if replayed is None:
                accesses = _routed_classical_accesses(
                    operation, accesses, routed, pending_local
                )
                if not isinstance(operation, Measure):
                    other_source_accesses.update((qpu, bit) for bit in accesses)
            else:
                accesses, primitive = replayed
                verified_loop_accesses.update((qpu, bit) for bit in accesses)
            for bit in set(accesses):
                count = None if primitive is None else primitive.get(bit, 0)
                if count:
                    source_measurements[qpu, bit] += count
                measurement_accesses.setdefault(bit, {})[len(clbit_owners[bit])] = count
        else:
            owner = ("remote", ordinal)
        for bit in accesses:
            clbit_owners[bit].append(owner)
    if differing_guards:
        source_access_counts = {
            bit: Counter(clbit_owners[bit])
            for bit in {bit for _, accesses in differing_guards for bit in accesses}
        }
        for qpu, accesses in differing_guards:
            # A head can also come from an earlier opaque unroll or a later
            # conditional left after optimization. Require one non-measurement
            # occurrence on both sides before attributing a changed guard.
            if all(
                source_access_counts[bit]["local", qpu]
                == len(clbit_queues[qpu][bit])
                == source_measurements[qpu, bit] + 1
                == local_measurements[qpu, bit] + 1
                for bit in accesses
            ):
                raise ValueError(
                    "a routed local if_else has a different classical guard"
                )
    if local_stores:
        qpu, _ = min(local_stores)
        raise ValueError(f"program for QPU {qpu} has an unexpected classical store")
    if stationary_store_wires:
        _check_isolated_store_wires(mapped, stationary_store_wires, data, queues)
    clbit_cursor = [0] * len(clbit_owners)

    # When a QPU has a single run of accesses, it can keep the bit until its
    # program finishes those accesses even if routing changed their count.
    local_runs: list[dict[int, int]] = []
    for bit, owners in enumerate(clbit_owners):
        runs: dict[int, int] = {}
        previous: tuple[str, int] | None = None
        for owner in owners:
            if owner != previous and owner[0] == "local":
                runs[owner[1]] = runs.get(owner[1], 0) + 1
            previous = owner
        local_runs.append(runs)

        expected_writes = measurement_accesses.get(bit)
        if not expected_writes:
            continue
        # When a QPU returns to a bit, successive runs are separated by an
        # access elsewhere. A later write cannot satisfy an earlier run's
        # measurement dependency, and a proven read-only run cannot write.
        occurrences = {
            qpu: iter(clbit_queues.get(qpu, {}).get(bit, ()))
            for qpu, count in runs.items()
            if count > 1
        }
        if not occurrences:
            continue
        offset = 0
        for (kind, qpu), run in groupby(owners):
            length = sum(1 for _ in run)
            if kind == "local" and qpu in occurrences:
                observed = sum(
                    isinstance(data[qpu][index].operation, Measure)
                    for index in islice(occurrences[qpu], length)
                )
                counts = [
                    expected_writes.get(index, 0)
                    for index in range(offset, offset + length)
                ]
                required = sum(count for count in counts if count is not None)
                if observed < required:
                    raise _MissingLocalMeasurement(
                        f"program for QPU {qpu} is missing a mapped measurement "
                        f"into classical bit {bit} in one of its access runs"
                    )
                if observed > required and None not in counts:
                    raise ValueError(
                        f"program for QPU {qpu} has an unexpected measurement "
                        f"into classical bit {bit} in one of its access runs"
                    )
            offset += length

    def owns_next(owner: tuple[str, int], clbits: Iterable[int]) -> bool:
        """True when ``owner`` makes the next access to each of these bits."""
        for clbit in clbits:
            owners = clbit_owners[clbit]
            cursor = clbit_cursor[clbit]
            if cursor >= len(owners) or owners[cursor] != owner:
                return False
        return True

    def leads(qpu: int, index: int) -> bool:
        """True when this instruction is first in line on every bit it uses.

        That is every qubit and classical bit in its own program, and, for a
        classical bit, across all programs as well.
        """
        instruction = data[qpu][index]
        if not all(
            queues[qpu][index_of[qpu][qubit]][0] == index
            for qubit in instruction.qubits
        ):
            return False
        clbits = classical_at[qpu][index]
        return all(
            clbit_queues[qpu][clbit][0] == index for clbit in clbits
        ) and owns_next(("local", qpu), clbits)

    def advance(clbits: Iterable[int]) -> None:
        for clbit in clbits:
            clbit_cursor[clbit] += 1

    def advance_local(qpu: int, clbits: Iterable[int]) -> None:
        """Move past a local access, or past the QPU's whole single run."""
        owner = ("local", qpu)
        for clbit in clbits:
            if local_runs[clbit].get(qpu, 0) != 1:
                clbit_cursor[clbit] += 1
                continue
            if clbit_queues[qpu][clbit]:
                continue
            owners = clbit_owners[clbit]
            cursor = clbit_cursor[clbit]
            while cursor < len(owners) and owners[cursor] == owner:
                cursor += 1
            clbit_cursor[clbit] = cursor

    def retire(qpu: int, index: int) -> None:
        retired[qpu][index] = True
        instruction = data[qpu][index]
        for qubit in instruction.qubits:
            queues[qpu][index_of[qpu][qubit]].popleft()
        clbits = classical_at[qpu][index]
        for clbit in clbits:
            clbit_queues[qpu][clbit].popleft()
        advance_local(qpu, clbits)

    def takes_part(instruction: Any) -> bool:
        """True unless the instruction is a directive acting on no qubit.

        An instruction without qubits still has its classical effect -- a
        condition whose body routing emptied of qubits still carries its body --
        so it is merged like any other, ordered by its classical bits alone.
        """
        operation = instruction.operation
        return (
            bool(instruction.qubits)
            or isinstance(operation, Store)
            or not is_directive(operation)
        )

    final = None
    if restore_layout:
        initial, final = (
            _local_routing_positions(local_routed, arch, declared=routing_permutation)
            if owned_store_layout is None
            else owned_store_layout
        )
        # Input states start in the mapped wire order. Apply the initial
        # placement by restoring the inverse permutation before any gates.
        inverse_initial = [0] * len(initial)
        for source, destination in enumerate(initial):
            inverse_initial[destination] = source
        _append_layout_restoration(out, inverse_initial)

    remaining = {qpu: sum(1 for inst in data[qpu] if takes_part(inst)) for qpu in qpus}
    pending = set(range(len(remote_ops)))

    while any(remaining.values()) or pending:
        progressed = False

        for qpu in qpus:
            for index, instruction in enumerate(data[qpu]):
                if retired[qpu][index] or not takes_part(instruction):
                    continue
                if (qpu, index) in marker_instructions:
                    continue
                if not leads(qpu, index):
                    continue
                operation = instruction.operation
                if (
                    type(operation) is GlobalPhaseGate
                    and operation.label is None
                    and (angle := finite_phase_angle(operation.params[0])) is not None
                ):
                    scalar_phases.append(angle)
                elif isinstance(operation, Store) or not is_directive(operation):
                    out.append(
                        operation,
                        [out.qubits[index_of[qpu][q]] for q in instruction.qubits],
                        carried_clbits(instruction),
                    )
                retire(qpu, index)
                remaining[qpu] -= 1
                progressed = True

        for ordinal in sorted(pending):
            source = mapped.data[source_indices[ordinal]]
            # An operation is charged to the QPUs its own operands sit on, which
            # is the set `split_into_qpus` emitted markers for. Reading it from
            # the operation rather than from the manifest's two endpoints is what
            # lets an operation on three or more qubits be rebuilt at all.
            marker_qpus = marker_qpus_by_ordinal[ordinal]
            sides: list[tuple[int, int]] = []
            for qpu in dict.fromkeys(marker_qpus):
                marker = marker_at.get((ordinal, qpu))
                if marker is None:
                    raise ValueError(
                        f"program for QPU {qpu} has no marker for remote "
                        f"operation {ordinal}"
                    )
                sides.append((qpu, marker))
            if any(
                retired[qpu][marker] or not leads(qpu, marker) for qpu, marker in sides
            ):
                continue
            source_clbits = [
                clbit_at[clbit] for clbit in _executed_classical_accesses(source)
            ]
            if not owns_next(("remote", ordinal), source_clbits):
                continue
            operands = routed_operands(ordinal)
            operation = source.operation
            if (upgrades := phase_upgrades_by_ordinal.get(ordinal)) is not None:
                operation = _apply_verified_phase_upgrades(operation, upgrades)
            out.append(
                operation,
                [out.qubits[operand] for operand in operands],
                carried_clbits(source),
            )
            for qpu, marker in sides:
                retire(qpu, marker)
                remaining[qpu] -= 1
            advance(source_clbits)
            pending.discard(ordinal)
            progressed = True

        if not progressed:
            raise ValueError(
                "per-QPU programs impose contradictory orders on their remote "
                "operations or classical bits; the programs and the manifest "
                "are out of step"
            )

    if final is not None:
        _append_layout_restoration(out, final)

    # A single owner run permits its classical access count to change when
    # routing expands a custom instruction. It still needs the source's
    # direct measurements, even if no later operation consumes their results.
    for qpu, bit in source_measurements - local_measurements:
        raise _MissingLocalMeasurement(
            f"program for QPU {qpu} is missing a mapped measurement "
            f"into classical bit {bit}"
        )
    # Proven loop and box effects fix the accesses even when the QPU owns the
    # bit in a single run.
    for qpu, bit in sorted(verified_loop_accesses - other_source_accesses):
        if unmatched[qpu][bit] or (
            local_measurements[qpu, bit] > source_measurements[qpu, bit]
        ):
            raise ValueError(
                f"program for QPU {qpu} has an unexpected measurement or other "
                f"access to classical bit {bit}"
            )

    _merge_local_phases(out, phases, scalar_phases)
    # Binding a returned circuit must preserve the source programs' bodies.
    return _detach_parameterized_blocks(out) if out.num_parameters else out


def _expression_classical_bits(node: expr.Expr) -> Iterator[Clbit]:
    yield from (wire for wire in iter_expression_wires(node) if isinstance(wire, Clbit))


def _is_multiwire_operation(item: CircuitInstruction) -> bool:
    return len(item.qubits) > 1 and not _is_barrier(item.operation)


def _is_loop_exit_tail_leaf(item: CircuitInstruction) -> bool:
    """Recognize ordinary leaf work allowed in a direct loop exit's dead tail."""
    if isinstance(item.operation, Measure):
        return len(item.qubits) == len(item.clbits) == 1
    return isinstance(item.operation, Store) or (
        isinstance(item.operation, Gate | Barrier) and bool(item.qubits)
    )


def _without_dead_loop_leaves(block: QuantumCircuit) -> Iterator[CircuitInstruction]:
    items = iter(block.data)
    for item in items:
        yield item
        if isinstance(item.operation, BreakLoopOp | ContinueLoopOp):
            tail = tuple(items)
            if not all(map(_is_loop_exit_tail_leaf, tail)):
                yield from tail
            return


def _classical_accesses(
    instruction: CircuitInstruction,
    *,
    include_idle: bool = True,
    reachable_only: bool = False,
) -> tuple[Clbit, ...]:
    """Include classical reads and writes absent from explicit operands."""
    clbits: tuple[Clbit, ...] = instruction.clbits
    operation = instruction.operation
    if isinstance(operation, Store):
        return tuple(
            dict.fromkeys(
                (
                    *clbits,
                    *_expression_classical_bits(operation.lvalue),
                    *_expression_classical_bits(operation.rvalue),
                )
            )
        )
    if reachable_only and _is_inactive_control(operation):
        return ()
    if isinstance(operation, IfElseOp | WhileLoopOp):
        condition = operation.condition
        reads = (
            tuple(dict.fromkeys(_expression_classical_bits(condition)))
            if isinstance(condition, expr.Expr)
            else condition_resources(condition).clbits
        )
    elif isinstance(operation, SwitchCaseOp):
        target = operation.target
        if isinstance(target, expr.Expr):
            reads = tuple(dict.fromkeys(_expression_classical_bits(target)))
        elif isinstance(target, Clbit):
            reads = (target,)
        else:
            reads = tuple(target)
    elif isinstance(operation, ControlFlowOp):
        reads = ()
    elif not include_idle and isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
        return ()
    else:
        return clbits
    if include_idle:
        return clbits + tuple(bit for bit in reads if bit not in clbits)

    # OpenQASM gives a block only the classical wires its body or selector
    # uses. A source circuit can still carry idle formal clbits, so the merge
    # must find the same accesses on both sides of a round trip. Block bits
    # are scoped independently and refer to the outer wires by position.
    used = dict.fromkeys(reads)
    blocks = (
        _reachable_control_blocks(operation) if reachable_only else operation.blocks
    )
    for block in blocks:
        outside = dict(zip(block.clbits, clbits, strict=True))
        if reachable_only:
            items: Iterable[CircuitInstruction] = _scope_until_loop_exit(block)
        elif isinstance(operation, ForLoopOp | WhileLoopOp):
            items = _without_dead_loop_leaves(block)
        else:
            items = block.data
        for item in items:
            for bit in _classical_accesses(
                item, include_idle=False, reachable_only=reachable_only
            ):
                used[outside.get(bit, bit)] = None
    return tuple(bit for bit in clbits if bit in used) + tuple(
        bit for bit in used if bit not in clbits
    )


def _executed_classical_accesses(instruction: CircuitInstruction) -> tuple[Clbit, ...]:
    """Use potential runtime accesses for ordering."""
    return _classical_accesses(instruction, include_idle=False, reachable_only=True)


def _typed_loop_index(operation: object) -> expr.Var | None:
    if isinstance(operation, ForLoopOp):
        index = operation.params[1]
        if isinstance(index, expr.Var):
            return index
    return None


def _loop_index_record(index: expr.Var) -> dict[str, Any]:
    assert isinstance(index.type, types.Uint)
    return {"kind": "loop_index", "type": "Uint", "width": index.type.width}


def _loop_values(
    values: range | tuple[int, ...],
) -> dict[str, int] | tuple[int, ...]:
    if not isinstance(values, range):
        return values
    if not values:
        return ()
    last = values[-1]
    if last == values.start:
        return (last,)
    # The exclusive stop can differ between ranges with the same values.
    return {"start": values.start, "last": last, "step": values.step}


def _loop_index_bound(values: range | tuple[int, ...]) -> int | None:
    if isinstance(values, range):
        return max(abs(values.start), abs(values[-1])) if values else 0
    if all(isinstance(value, (int, np.integer)) for value in values):
        return max((abs(int(value)) for value in values), default=0)
    return None


def _has_symbolic_phase_denominator(phase: ParameterExpression) -> bool:
    parameters = phase.parameters
    names = {parameter.name for parameter in parameters}
    bindings = {}
    for position, parameter in enumerate(parameters):
        name = _fresh_register_name(f"_quport_phase_{position}", names)
        names.add(name)
        bindings[parameter] = Parameter(name)
    try:
        expression = ast.parse(str(phase.subs(bindings)), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return False
    return any(
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and any(isinstance(term, ast.Name) for term in ast.walk(node.right))
        for node in ast.walk(expression)
    )


def _unused_uint_loop_width(
    index: Parameter | expr.Var | None,
    values: range | tuple[int, ...],
    body: QuantumCircuit,
) -> int | None:
    """Return the imported width if the same binder is still unused."""
    proof = _unused_uint_loop_declaration(index, values, body)
    return proof.width if proof is not None else None


def _carry_unused_uint_loop_declaration(source: ForLoopOp, updated: ForLoopOp) -> None:
    """Carry a verified declaration across a temporary export rewrite."""
    values, index, body = source.params
    width = _unused_uint_loop_width(index, values, body)
    if width is not None:
        values, index, body = updated.params
        body._quport_unused_uint_declaration = _UnusedUintDeclaration(
            index, values, width
        )


def _legacy_loop_index_record(
    index: Parameter | None,
    body: QuantumCircuit,
    *,
    values: range | tuple[int, ...],
    declared: object = ...,
) -> dict[str, str | int | bool] | None:
    if index is None or index not in body.parameters:
        if declared is ... or (
            isinstance(declared, Mapping) and declared.get("kind") == "loop_index"
        ):
            width = _unused_uint_loop_width(index, values, body)
            if width is not None:
                return {"kind": "loop_index", "type": "Uint", "width": width}
        return None
    record: dict[str, str | int | bool] = {"kind": "loop_parameter"}
    legacy = isinstance(declared, Mapping) and declared == record
    phase = body.global_phase
    if isinstance(phase, ParameterExpression) and index in phase.parameters:
        # The OpenQASM importer adds index - index to the body phase when
        # the loop has no use for its index. Renaming it leaves the phase
        # unchanged even when differentiating a rational phase gives a
        # symbolic zero and Qiskit retains the index in its parameter table.
        alias = Parameter(
            _fresh_register_name(
                "_quport_loop_index", (parameter.name for parameter in phase.parameters)
            )
        )
        if str(phase) == str(phase.subs({index: alias})):
            without_phase = body.copy()
            without_phase.global_phase = 0
            if index not in without_phase.parameters:
                # A variable denominator can keep a symbolic zero in the
                # derivative the old writer used to decide index usage.
                if legacy and _has_symbolic_phase_denominator(phase):
                    return record
                return None
    if not legacy:
        # New records verify semantic use even for phases whose coefficients
        # cannot be written in the manifest.
        record["used"] = True
    return record


def _remote_parameters(
    operation: object,
    *,
    include_structure: bool = True,
    declared_loop_index: object = ...,
) -> tuple[Any, ...]:
    params = tuple(getattr(operation, "params", ()))
    if isinstance(operation, Gate):
        return tuple(map(_effective_gate_parameter, params))
    if not isinstance(operation, ForLoopOp):
        return params
    values, index, body = params
    # Loading a circuit can assign a fresh UUID or name to the bound index.
    if isinstance(index, expr.Var):
        return _loop_values(values), _loop_index_record(index), body
    if include_structure:
        return (
            _loop_values(values),
            _legacy_loop_index_record(
                index, body, values=values, declared=declared_loop_index
            ),
            body,
        )
    return params


def _effective_gate_parameter(value: object) -> object:
    """Use a scalar or single symbol when OpenQASM already writes it that way."""
    if not isinstance(value, ParameterExpression) or isinstance(value, Parameter):
        return value
    if not value.parameters:
        return _closed_gate_parameter(value)
    text = _qasm_gate_argument_text(value)
    try:
        numeric = float(value)
    except (ArithmeticError, TypeError, ValueError):
        pass
    else:
        if math.isfinite(numeric) and _QASM_GATE_NUMBER.fullmatch(text):
            # Integer literals can preserve bits which float() would round.
            literal = int(text) if re.fullmatch(r"[+-]?[0-9]+", text) else float(text)
            if literal == numeric:
                return literal
    if len(value.parameters) == 1:
        (parameter,) = value.parameters
        if text == parameter.name and value == parameter:
            return parameter
    elif (scoped := _scoped_gate_argument(value)) is not None:
        spelling, inputs = scoped
        if spelling in inputs:
            return inputs[spelling]
    return value


def _scoped_gate_argument(
    value: ParameterExpression,
) -> tuple[str, dict[str, Parameter]] | None:
    """Render with fresh identifiers, so names cannot be mistaken for arithmetic."""
    names = {parameter.name for parameter in value.parameters}
    bindings = {
        parameter: Parameter(_fresh_register_name(f"_quport_argument_{index}", names))
        for index, parameter in enumerate(value.parameters)
    }
    try:
        spelling = _qasm_gate_argument_text(value.subs(bindings))
    except (ArithmeticError, CircuitError, RecursionError, TypeError, ValueError):
        return None
    return spelling, {alias.name: source for source, alias in bindings.items()}


def _classical_expression_record(
    node: expr.Expr,
    positions: Mapping[Clbit, int],
    indices: tuple[expr.Var, ...],
    local_scopes: tuple[tuple[expr.Var, ...], ...] = (),
) -> dict[str, Any]:
    """Describe a classical expression using its wire positions and bindings."""
    record: dict[str, Any] = {"type": type(node.type).__name__}
    if isinstance(node.type, types.Uint):
        record["width"] = node.type.width

    if isinstance(node, expr.Var):
        variable = node.var
        try:
            if isinstance(variable, Clbit):
                return record | {"kind": "bit", "index": positions[variable]}
            if isinstance(variable, ClassicalRegister):
                return record | {
                    "kind": "register",
                    "indices": [positions[bit] for bit in variable],
                }
        except KeyError as exc:
            raise ValueError(
                "remote control reads an undeclared classical bit"
            ) from exc
        for depth, index in enumerate(reversed(indices)):
            if node == index:
                return _loop_index_record(index) | {"depth": depth}
        for depth, variables in enumerate(reversed(local_scopes)):
            for slot, local in enumerate(variables):
                if node == local:
                    record.update(kind="local-var", slot=slot)
                    if depth:
                        record["depth"] = depth
                    return record
    elif isinstance(node, expr.Value):
        value = node.value
        if isinstance(value, Duration):
            value = {"value": value.value(), "unit": value.unit()}
        elif (
            isinstance(node.type, types.Bool) and type(value) is int and value in (0, 1)
        ):
            value = bool(value)
        elif isinstance(node.type, types.Uint) and isinstance(value, bool):
            value = int(value)
        return record | {"kind": "value", "value": value}
    elif isinstance(node, expr.Cast):
        return record | {
            "kind": "cast",
            "implicit": node.implicit,
            "operand": _classical_expression_record(
                node.operand, positions, indices, local_scopes
            ),
        }
    elif isinstance(node, expr.Unary):
        return record | {
            "kind": "unary",
            "operator": node.op.name,
            "operand": _classical_expression_record(
                node.operand, positions, indices, local_scopes
            ),
        }
    elif isinstance(node, expr.Binary):
        return record | {
            "kind": "binary",
            "operator": node.op.name,
            "left": _classical_expression_record(
                node.left, positions, indices, local_scopes
            ),
            "right": _classical_expression_record(
                node.right, positions, indices, local_scopes
            ),
        }
    elif isinstance(node, expr.Index):
        return record | {
            "kind": "index",
            "target": _classical_expression_record(
                node.target, positions, indices, local_scopes
            ),
            "index": _classical_expression_record(
                node.index, positions, indices, local_scopes
            ),
        }
    raise ValueError(f"unsupported expression in remote control: {type(node).__name__}")


def _classical_condition_record(
    condition: expr.Expr | tuple[Clbit | ClassicalRegister, int],
    positions: Mapping[Clbit, int],
    indices: tuple[expr.Var, ...] = (),
    local_scopes: tuple[tuple[expr.Var, ...], ...] = (),
) -> dict[str, Any]:
    if isinstance(condition, expr.Expr):
        return _classical_expression_record(condition, positions, indices, local_scopes)
    target, value = condition
    if (
        isinstance(target, ClassicalRegister)
        and type(value) is int
        and value >= 0
        and value.bit_length() > _WORD_BITS
    ):
        # On SDKs that round a wide expr.Value via binary64, the legacy
        # tuple still has the original integer. Keep its exact literal record.
        left = expr.lift(target)
        width = max(len(target), value.bit_length())
        if width != len(target):
            left = expr.Cast(left, types.Uint(width), implicit=True)
        return {
            "kind": "binary",
            "type": "Bool",
            "operator": "EQUAL",
            "left": _classical_expression_record(
                left, positions, indices, local_scopes
            ),
            "right": {"kind": "value", "type": "Uint", "width": width, "value": value},
        }
    return _classical_expression_record(
        expr.lift_legacy_condition(condition), positions, indices, local_scopes
    )


def _canonical_uint_literal(record: object) -> object:
    """Use the smallest exact width for an explicitly width-independent operand."""
    if (
        not isinstance(record, Mapping)
        or record.keys() != {"kind", "type", "value", "width"}
        or record["kind"] != "value"
        or record["type"] != "Uint"
    ):
        return record
    value, width = record["value"], record["width"]
    if type(value) is not int or value < 0 or type(width) is not int:
        return record
    minimum = max(1, value.bit_length())
    if width < minimum:
        return record
    return dict(record) | {"width": minimum}


def _stored_uint_literal(value: object, width: int) -> int | None:
    """Read the exact unsigned integer stored by a native literal."""
    if type(value) is float and value.is_integer():
        value = int(value)
    if type(value) is int and value >= 0 and value.bit_length() <= width:
        return value
    return None


def _canonical_uint_literal_cast(record: object, width: object) -> object:
    """Use the cast spelling of a literal in fixed-width arithmetic."""
    if (
        not isinstance(record, Mapping)
        or record.get("type") != "Uint"
        or type(width) is not int
        or type(record.get("width")) is not int
        or record["width"] != width
        or width <= 0
    ):
        return record

    operand = _canonical_uint_literal(record)
    if operand is record:
        return record
    return {
        "kind": "cast",
        "type": "Uint",
        "width": width,
        "implicit": False,
        "operand": operand,
    }


def _record_index_width(record: object) -> int | None:
    if not isinstance(record, Mapping):
        return None
    if record.get("type") == "Bool" and "width" not in record:
        return 0
    if record.get("type") == "Uint":
        width = record.get("width")
        if type(width) is int and width > 0:
            return width
    return None


def _constant_index_value(record: object, index_bits: int) -> int | None:
    """Authenticate a literal bit index through typed classical operations."""
    if (
        not isinstance(record, Mapping)
        or (width := _record_index_width(record)) is None
    ):
        return None
    fields = {"kind", "type"}
    if width:
        fields.add("width")
    if record.keys() == fields | {"value"} and record["kind"] == "value":
        value = record["value"]
        if not width:
            # Qiskit releases use either bool or 0/1 for a Boolean literal.
            if type(value) in (bool, int) and value in (0, 1):
                return int(bool(value))
            return None
    elif (
        record.keys() == fields | {"implicit", "operand"}
        and record["kind"] == "cast"
        and type(record["implicit"]) is bool
    ):
        operand = record["operand"]
        if (
            width > 0
            and record["implicit"] is False
            and isinstance(operand, Mapping)
            and operand.keys() == {"kind", "type", "value"}
            and operand["kind"] == "value"
            and operand["type"] == "Float"
        ):
            return _integral_float_index(operand["value"], width)
        return _cast_index_value(
            _constant_index_value(operand, index_bits),
            width,
            implicit=record["implicit"],
        )
    elif (
        width == 0
        and record.keys() == fields | {"target", "index"}
        and record["kind"] == "index"
    ):
        target, index = record["target"], record["index"]
        target_width = _record_index_width(target)
        if not target_width or not _record_index_width(index):
            return None
        offset = _constant_index_value(index, index_bits)
        if offset is None or not 0 <= offset < target_width:
            return None
        word = _constant_index_value(target, index_bits)
        return None if word is None else (word >> offset) & 1
    elif (
        record.keys() == fields | {"operator", "operand"} and record["kind"] == "unary"
    ):
        operator_name, operand = record["operator"], record["operand"]
        if not isinstance(operator_name, str) or _record_index_width(operand) != width:
            return None
        value = _constant_index_value(operand, index_bits)
        if value is not None:
            return _negated_index_value(operator_name, value, width or None, index_bits)
        return None
    elif (
        record.keys() == fields | {"operator", "left", "right"}
        and record["kind"] == "binary"
    ):
        operator_name = record["operator"]
        left_operand, right_operand = record["left"], record["right"]
        if not isinstance(operator_name, str) or not _valid_index_binary_types(
            operator_name,
            width,
            _record_index_width(left_operand),
            _record_index_width(right_operand),
        ):
            return None
        left = _constant_index_value(left_operand, index_bits)
        right = _constant_index_value(right_operand, index_bits)
        if left is None or right is None:
            return None
        return _binary_index_value(operator_name, left, right, width, index_bits)
    else:
        return None
    if type(value) is int and value >= 0 and value.bit_length() <= width:
        return value
    return None


def _canonical_selector_record(
    node: object,
    register_layouts: set[tuple[int, ...]],
    indexed_register_bits: set[int],
) -> object:
    """Normalize selector spellings that an OpenQASM round trip can change."""
    if not isinstance(node, Mapping):
        return node
    kind = node.get("kind")
    if kind == "value" and node.keys() == {"kind", "type", "value"}:
        value = node["value"]
        if node["type"] == "Bool" and type(value) is int and value in (0, 1):
            # Older bundles can contain the SDK's integer representation of Bool.
            return dict(node) | {"value": bool(value)}
    if (
        kind == "value"
        and node.keys() == {"kind", "type", "width", "value"}
        and node["type"] == "Uint"
        and type(node["width"]) is int
        and node["width"] > 0
        and type(node["value"]) is bool
    ):
        # Older Qiskit could store a bool value in a legacy register condition.
        return dict(node) | {"value": int(node["value"])}
    if kind == "register" and node.keys() == {"kind", "type", "width", "indices"}:
        bits, width = node["indices"], node["width"]
        if (
            node["type"] == "Uint"
            and type(width) is int
            and isinstance(bits, (list, tuple))
            and 0 < len(bits) < width
            and all(type(bit) is int for bit in bits)
            and tuple(bits) in register_layouts
        ):
            return {
                "kind": "cast",
                "type": "Uint",
                "width": width,
                "implicit": False,
                "operand": dict(node) | {"width": len(bits)},
            }
    if kind == "index" and node.keys() == {"kind", "type", "target", "index"}:
        target, index = node["target"], node["index"]
        if (
            node["type"] == "Bool"
            and isinstance(target, Mapping)
            and target.keys() == {"kind", "type", "width", "indices"}
            and target["kind"] == "register"
            and target["type"] == "Uint"
            and isinstance(index, Mapping)
            and index.get("type") == "Uint"
        ):
            bits = target["indices"]
            if (
                isinstance(bits, (list, tuple))
                and type(target["width"]) is int
                and target["width"] >= len(bits)
                and all(type(bit) is int and bit >= 0 for bit in bits)
                and tuple(bits) in register_layouts
                and (slot := _constant_index_value(index, (len(bits) - 1).bit_length()))
                is not None
                and slot < len(bits)
            ):
                indexed_register_bits.update(bits)
                return {"kind": "bit", "type": "Bool", "index": bits[slot]}

    children: tuple[str, ...]
    if kind == "cast" or kind == "unary":
        children = ("operand",)
    elif kind == "binary":
        children = ("left", "right")
    elif kind == "index":
        children = ("target", "index")
    else:
        return node
    result = dict(node) | {
        child: _canonical_selector_record(
            node[child], register_layouts, indexed_register_bits
        )
        for child in children
        if child in node
    }
    # OpenQASM spells these literals as bare numbers. Casts use their
    # destination type, and indexing and shifts use only the count's value.
    if (
        kind == "cast"
        and result.get("type") in ("Bool", "Uint")
        and "operand" in result
    ):
        operand = result["operand"]
        if (
            result["type"] == "Bool"
            and result.get("implicit") is True
            and isinstance(operand, Mapping)
            and operand.get("type") == "Uint"
        ):
            result["operand"] = _canonical_uint_literal_cast(
                operand, operand.get("width")
            )
            result["implicit"] = False
        else:
            result["operand"] = _canonical_uint_literal(operand)
        operand, width = result["operand"], result.get("width")
        if (
            result["type"] == "Uint"
            and result.get("implicit") is True
            and type(width) is int
            and width > 0
            and isinstance(operand, Mapping)
            and (
                operand.get("type") == "Bool"
                or (
                    operand.get("type") == "Uint"
                    and type(operand.get("width")) is int
                    and 0 < operand["width"] <= width
                )
            )
        ):
            result["implicit"] = False
    elif kind == "index" and "index" in result:
        result["index"] = _canonical_uint_literal(result["index"])
        if isinstance(target := result.get("target"), Mapping):
            result["target"] = _canonical_uint_literal_cast(target, target.get("width"))
    elif (
        kind == "unary" and result.get("operator") == "BIT_NOT" and "operand" in result
    ):
        result["operand"] = _canonical_uint_literal_cast(
            result["operand"], result.get("width")
        )
    elif (
        kind == "binary"
        and result.get("operator") in _WIDTH_SENSITIVE_BINARY
        and "left" in result
        and "right" in result
    ):
        width = result.get("width")
        result["left"] = _canonical_uint_literal_cast(result["left"], width)
        if result["operator"] in _SHIFT_OPERATORS:
            result["right"] = _canonical_uint_literal(result["right"])
        else:
            result["right"] = _canonical_uint_literal_cast(result["right"], width)
    elif kind == "binary" and result.get("operator") in _COMPARISON_OPERATORS:
        left, right = result.get("left"), result.get("right")
        if (
            result["operator"] == "EQUAL"
            and result.get("type") == "Bool"
            and isinstance(left, Mapping)
            and isinstance(right, Mapping)
            and left.get("kind") == "value"
            and right.get("kind") == "register"
            and left.get("type") == right.get("type") == "Uint"
            and left.get("width") == right.get("width")
        ):
            # The legacy importer puts the register first in a tuple condition.
            result["left"], result["right"] = right, left
        for child in ("left", "right"):
            operand = result.get(child)
            if isinstance(operand, Mapping):
                result[child] = _canonical_uint_literal_cast(
                    operand, operand.get("width")
                )
    if (
        kind == "unary"
        and result.keys() == {"kind", "type", "operator", "operand"}
        and result["type"] == "Bool"
        and result["operator"] == "BIT_NOT"
        and isinstance(operand := result["operand"], Mapping)
        and operand.get("type") == "Bool"
    ):
        # Qiskit's legacy condition importer uses logical negation for ~bit.
        return result | {"operator": "LOGIC_NOT"}
    if (
        kind == "binary"
        and result.keys() == {"kind", "type", "operator", "left", "right"}
        and result["type"] == "Bool"
        and result["operator"] in ("EQUAL", "NOT_EQUAL")
    ):
        bit, literal = result["left"], result["right"]
        if isinstance(bit, Mapping) and bit.get("kind") == "value":
            bit, literal = literal, bit
        if (
            isinstance(bit, Mapping)
            and bit.keys() == {"kind", "type", "index"}
            and bit["kind"] == "bit"
            and bit["type"] == "Bool"
            and type(bit["index"]) is int
            and bit["index"] >= 0
            and isinstance(literal, Mapping)
            and literal.keys() == {"kind", "type", "value"}
            and literal["kind"] == "value"
            and literal["type"] == "Bool"
            and type(literal["value"]) in (bool, int)
            and literal["value"] in (0, 1)
        ):
            # The legacy importer represents a Boolean equality as a bit
            # condition, with a negation when the bit must be false.
            if literal["value"] == (result["operator"] == "EQUAL"):
                return bit
            return {
                "kind": "unary",
                "type": "Bool",
                "operator": "LOGIC_NOT",
                "operand": bit,
            }
    return result


def _wide_literal_words(value: Mapping[str, Any], width: int) -> dict[int, int] | None:
    """Read wide literals and their OpenQASM word assembly without large shifts."""
    if value.keys() == {"kind", "type", "width", "value"} and value["kind"] == "value":
        integer = _stored_uint_literal(value["value"], width)
        if integer is None:
            return None
        raw = integer.to_bytes((integer.bit_length() + 7) // 8, "little")
        word_bytes = _WORD_BITS // 8
        return {
            offset * 8: word
            for offset in range(0, len(raw), word_bytes)
            if (word := int.from_bytes(raw[offset : offset + word_bytes], "little"))
        }

    words: dict[int, int] = {}
    pending: list[object] = [value]
    while pending:
        part = pending.pop()
        if not isinstance(part, Mapping) or _record_index_width(part) != width:
            return None
        offset = 0
        if part.keys() == {"kind", "type", "width", "operator", "left", "right"} and (
            part["kind"] == "binary"
        ):
            if part["operator"] == "BIT_OR":
                pending.extend((part["left"], part["right"]))
                continue
            if part["operator"] != "SHIFT_LEFT":
                return None
            right = part["right"]
            if not _record_index_width(right):
                return None
            distance = _constant_index_value(right, _WORD_BITS)
            if distance is None or distance % _WORD_BITS:
                return None
            offset = distance
            part = part["left"]
        if not (
            isinstance(part, Mapping)
            and _record_index_width(part) == width
            and part.get("kind") in ("value", "cast")
            and (literal_word := _constant_index_value(part, _WORD_BITS)) is not None
            and literal_word.bit_length() <= _WORD_BITS
            and offset + literal_word.bit_length() <= width
            and offset not in words
        ):
            return None
        words[offset] = literal_word
    return words


def _canonical_store_value(target: object, value: object) -> object:
    """Compare wide integer literals and their exact OpenQASM word assembly."""
    if not (
        isinstance(target, Mapping)
        and (width := _record_index_width(target)) is not None
        and width > _WORD_BITS
        and isinstance(value, Mapping)
        and _record_index_width(value) == width
    ):
        return value
    if target.get("kind") == "local-var":
        words = _wide_literal_words(value, width)
        if words is None:
            return value
        # A lexical type can be wider than its stored value. Keep the
        # canonical form in words even when a shift is very far from zero.
        dtype: dict[str, Any] = {"type": "Uint", "width": width}
        terms: deque[dict[str, Any]] = deque()
        for offset, word in sorted(words.items()):
            if not word:
                continue
            term = dtype | {"kind": "value", "value": word}
            if offset:
                term = dtype | {
                    "kind": "binary",
                    "operator": "SHIFT_LEFT",
                    "left": term,
                    "right": {
                        "kind": "value",
                        "type": "Uint",
                        "width": offset.bit_length(),
                        "value": offset,
                    },
                }
            terms.append(term)
        while len(terms) > 1:
            terms.append(
                dtype
                | {
                    "kind": "binary",
                    "operator": "BIT_OR",
                    "left": terms.popleft(),
                    "right": terms.popleft(),
                }
            )
        return terms[0] if terms else dtype | {"kind": "value", "value": 0}
    if not (
        target.get("kind") == "register"
        and isinstance(bits := target.get("indices"), (tuple, list))
        and len(bits) == width
    ):
        return value
    if value.keys() == {"kind", "type", "width", "value"} and value["kind"] == "value":
        integer = _stored_uint_literal(value["value"], width)
    else:
        # The importer assembles wide constants with typed word operations.
        # The existing destination register bounds the size of that proof.
        integer = _constant_index_value(value, width)
    if integer is None:
        return value
    return {"kind": "value", "type": "Uint", "width": width, "value": integer}


def _canonical_switch_cases(cases: object, target: object) -> object:
    """Remove valid explicit labels sharing the last default branch."""
    if not isinstance(cases, (list, tuple)) or not cases:
        return cases
    default = cases[-1]
    if (
        not isinstance(default, (list, tuple))
        or len(default) < 2
        or default[-1] is not None
        or not isinstance(target, Mapping)
    ):
        return cases

    if target.get("type") == "Bool":
        width = 1
    elif target.get("type") == "Uint":
        declared_width = target.get("width")
        if type(declared_width) is not int or declared_width <= 0:
            return cases
        width = declared_width
    else:
        return cases

    seen: set[int] = set()
    for group in (*cases[:-1], default[:-1]):
        if not isinstance(group, (list, tuple)) or not group:
            return cases
        for label in group:
            if (
                type(label) is not int
                or label < 0
                or label.bit_length() > width
                or label in seen
            ):
                return cases
            seen.add(label)
    return [*cases[:-1], [None]]


def _dead_loop_measurement_bit(leaf: Mapping[str, Any]) -> int | None:
    """Identify one measured bit from a local or remote measurement record."""
    if not (
        leaf.keys() in ({"operation", "clbits"}, {"operation", "clbits", "qubits"})
        and leaf["operation"] == "measure"
        and isinstance(bits := leaf["clbits"], (tuple, list))
        and len(bits) == 1
        and type(bits[0]) is int
        and bits[0] >= 0
    ):
        return None
    if "qubits" in leaf and not (
        isinstance(wires := leaf["qubits"], (tuple, list))
        and len(wires) == 1
        and isinstance(wires[0], (tuple, list))
        and len(wires[0]) == 2
        and all(type(wire) is int and wire >= 0 for wire in wires[0])
    ):
        return None
    return bits[0]


def _split_dead_loop_records(
    record: Mapping[str, Any], nested: Sequence[object]
) -> tuple[Sequence[object], dict[int, Mapping[str, Any]]]:
    """Identify terminal leaf records after a direct loop jump."""
    if record.get("operation") not in ("for_loop", "while_loop"):
        return nested, {}
    for slot, entry in enumerate(nested):
        if not (
            isinstance(entry, Mapping)
            and type(entry.get("block")) is int
            and entry["block"] == 0
            and type(entry.get("instruction")) is int
            and isinstance(control := entry.get("control"), Mapping)
            and control.get("operation") in ("break_loop", "continue_loop")
        ):
            continue
        offset = entry["instruction"]
        dead: dict[int, Mapping[str, Any]] = {}
        for child in nested[slot + 1 :]:
            offset += 1
            if not (
                isinstance(child, Mapping)
                and child.keys() == {"block", "instruction", "control"}
                and type(child["block"]) is int
                and child["block"] == 0
                and type(child["instruction"]) is int
                and child["instruction"] == offset
                and isinstance(leaf := child["control"], Mapping)
                and (
                    (
                        (
                            leaf.keys() == {"qubits"}
                            or (
                                leaf.keys() == {"qubits", "operation"}
                                and leaf["operation"] == "barrier"
                            )
                        )
                        and isinstance(wires := leaf["qubits"], (tuple, list))
                        and bool(wires)
                        and all(
                            isinstance(pair, (tuple, list))
                            and len(pair) == 2
                            and all(type(wire) is int and wire >= 0 for wire in pair)
                            for pair in wires
                        )
                    )
                    or (
                        leaf.keys() == {"operation", "lvalue", "rvalue"}
                        and leaf["operation"] == "store"
                        and isinstance(leaf["lvalue"], Mapping)
                        and isinstance(leaf["rvalue"], Mapping)
                    )
                    or _dead_loop_measurement_bit(leaf) is not None
                )
            ):
                return nested, {}
            dead[offset] = leaf
        return nested[: slot + 1], dead
    return nested, {}


def _recorded_classical_bits(node: object) -> Iterator[int]:
    if isinstance(node, Mapping):
        match node.get("kind"):
            case "bit":
                if type(bit := node.get("index")) is int and bit >= 0:
                    yield bit
            case "register":
                indices = node.get("indices")
                if isinstance(indices, list | tuple):
                    yield from (bit for bit in indices if type(bit) is int and bit >= 0)
            case "unary" | "cast":
                yield from _recorded_classical_bits(node.get("operand"))
            case "binary":
                yield from _recorded_classical_bits(node.get("left"))
                yield from _recorded_classical_bits(node.get("right"))
            case "index":
                yield from _recorded_classical_bits(node.get("target"))
                yield from _recorded_classical_bits(node.get("index"))


def _canonical_control_record(
    record: object,
    register_layouts: set[tuple[int, ...]],
    indexed_register_bits: set[int],
    dead_classical_bits: set[int] | None = None,
    *,
    local_store_effects: bool = False,
) -> object:
    """Normalize control-flow spellings that OpenQASM may render differently."""
    if not isinstance(record, Mapping):
        return record
    result = dict(record)
    for selector in ("condition", "target"):
        if selector in result:
            result[selector] = _canonical_selector_record(
                result[selector], register_layouts, indexed_register_bits
            )
    if result.get("operation") == "store" and "lvalue" in result and "rvalue" in result:
        result["rvalue"] = _canonical_store_value(result["lvalue"], result["rvalue"])
    for operand in ("lvalue", "rvalue"):
        if operand in result:
            result[operand] = _canonical_selector_record(
                result[operand], register_layouts, set()
            )
    if "cases" in result and "target" in result:
        result["cases"] = _canonical_switch_cases(result["cases"], result["target"])
    nested = result.get("nested")
    if isinstance(nested, (tuple, list)):
        # The QASM loader can remove an unreachable tail while repairing exit
        # dependencies. Require the exact jump and reachable prefix on replay.
        nested, dead = _split_dead_loop_records(result, nested)
        dead_gates = {
            offset for offset, leaf in dead.items() if leaf.keys() == {"qubits"}
        }
        if dead_gates and isinstance(gates := result.get("body_gates"), (tuple, list)):
            result["body_gates"] = [
                gate
                for gate in gates
                if not (
                    isinstance(gate, Mapping)
                    and type(gate.get("block")) is int
                    and gate["block"] == 0
                    and type(offset := gate.get("instruction")) is int
                    and offset in dead_gates
                )
            ]
        if dead_classical_bits is not None:
            for leaf in dead.values():
                if (bit := _dead_loop_measurement_bit(leaf)) is not None:
                    dead_classical_bits.add(bit)
                if "lvalue" in leaf:
                    for field in ("lvalue", "rvalue"):
                        node = _canonical_selector_record(
                            leaf[field], register_layouts, set()
                        )
                        dead_classical_bits.update(_recorded_classical_bits(node))
        result["nested"] = [
            (
                dict(child)
                | {
                    "control": _canonical_control_record(
                        child["control"],
                        register_layouts,
                        indexed_register_bits,
                        dead_classical_bits,
                        local_store_effects=local_store_effects,
                    )
                }
                if isinstance(child, Mapping) and "control" in child
                else child
            )
            for child in nested
        ]
    if local_store_effects and result.get("operation") == "switch_case":
        # A selected switch arm has the same lexical scope whether its labels
        # share a block or each spell out the same effects. The block ordinal
        # in this generated local record is only a reference to those effects.
        effects_by_arm: list[list[object]] = [[] for _ in result["cases"]]
        for child in result.pop("nested", ()):
            effects_by_arm[child["block"]].append(
                {"instruction": child["instruction"], "control": child["control"]}
            )
        result["cases"] = {
            label: effects
            for labels, effects in zip(result["cases"], effects_by_arm, strict=True)
            for label in labels
        }
    return result


def _qasm3_padding_offsets(blocks: tuple[QuantumCircuit, ...]) -> set[int]:
    """Find zero-duration references on idle formal wires in the first body."""
    if not blocks:
        return set()
    first = blocks[0]
    trailing: dict[int, int] = {}
    for offset in range(len(first.data) - 1, -1, -1):
        item = first.data[offset]
        operation = item.operation
        if not (
            type(operation) is Delay
            and operation.unit == "dt"
            and operation.duration == 0
        ):
            break
        trailing[offset] = first.find_bit(item.qubits[0]).index
    if not trailing:
        return set()

    used_slots: set[int] = set()
    for block_index, block in enumerate(blocks):
        instructions = block.data[: min(trailing)] if block_index == 0 else block.data
        for item in instructions:
            operation = item.operation
            if isinstance(operation, BreakLoopOp | ContinueLoopOp):
                continue
            if isinstance(operation, Barrier) and not item.qubits:
                used_slots.update(range(block.num_qubits))
            else:
                used_slots.update(block.find_bit(qubit).index for qubit in item.qubits)
    occurrences = Counter(trailing.values())
    return {
        offset
        for offset, slot in trailing.items()
        if occurrences[slot] == 1 and slot not in used_slots
    }


# Gates emitted as OpenQASM stdgates.inc calls or the built-in U operation.
# Other Qiskit gates can reload as custom definitions without their class.
_QASM_BODY_GATES = frozenset(
    (
        "ccx ch cp crx cry crz cswap cu cx cy cz h id p rx ry rz "
        "s sdg swap sx t tdg u u1 u2 u3 x y z"
    ).split()
)
_BOUND_ROTATION_GATES: dict[
    str, type[RXXGate] | type[RYYGate] | type[RZXGate] | type[RZZGate]
] = {
    "rxx": RXXGate,
    "ryy": RYYGate,
    "rzx": RZXGate,
    "rzz": RZZGate,
}
_BOUND_ROTATION_TYPES = tuple(_BOUND_ROTATION_GATES.values())


def _control_gate_angle(argument: object) -> float | None:
    if isinstance(argument, ParameterExpression):
        try:
            # A canceled parameter or prior binding can leave a constant
            # expression that OpenQASM reloads directly as a number.
            argument = float(argument)
        except (ArithmeticError, TypeError, ValueError):
            return None
    angle = finite_phase_angle(argument)
    return 0.0 if angle == 0.0 else angle


def _loop_scale_kind(
    coefficient: int | float, *, direct: bool, index_bound: int | None
) -> str | None:
    if isinstance(coefficient, int) and not -(2**63) <= coefficient < 2**63:
        return None
    if not direct:
        integer = int(coefficient)
        # A nested integral scale can round differently when the exact
        # integer product is outside binary64's contiguous integer range.
        if (
            index_bound is None
            or coefficient != integer
            or not -(2**63) <= integer < 2**63
            or abs(integer) * index_bound <= 2**53
        ):
            return None
    return type(coefficient).__name__


def _control_body_gate(
    operation: Any,
    phase_names: Callable[[], Mapping[Parameter, str]] | None,
    indices: tuple[Parameter | None, ...],
    written_gate: Mapping[str, Any] | None,
    *,
    instruction: CircuitInstruction | None = None,
    parameterless: bool = False,
    loop_index: Parameter | None = None,
    loop_index_bounds: Mapping[Parameter, int | None] | None = None,
) -> dict[str, Any] | None:
    """Record a portable gate's name and angles or its closed definition."""
    if instruction is not None and (
        written_gate is not None
        and "unitaries" in written_gate
        or written_gate is None
        and type(operation) is UnitaryGate
    ):
        return _control_unitary_gate(
            instruction, written_gate, parameterless=parameterless
        )
    if written_gate is None and type(operation) in _BOUND_ROTATION_TYPES:
        return _bound_rotation_control_gate(operation)
    if (
        written_gate is not None
        and isinstance(name := written_gate.get("gate"), str)
        and name in _BOUND_ROTATION_GATES
    ):
        return _bound_rotation_control_gate(operation, name=name)
    if not is_standard_gate(operation) or operation.name not in _QASM_BODY_GATES:
        if phase_names is not None:
            if written_gate is None:
                name = (
                    operation.name
                    if _two_wire_phase_source_state(operation) is not None
                    else None
                )
            else:
                name = written_gate.get("gate")
            if (
                isinstance(name, str)
                and (state := _two_wire_phase_state(name)) is not None
                and (
                    name == operation.name or _qasm3_renamed_gate(name, operation.name)
                )
                and (
                    digest := _two_wire_phase_digest(
                        operation, state, phase_names, indices
                    )
                )
                is not None
                and (
                    written_gate is None
                    or digest == written_gate.get("definition_sha256")
                )
            ):
                return {"gate": name, "definition_sha256": digest}
        if type(operation) in (
            Gate,
            PauliGate,
            DiagonalGate,
            PermutationGate,
            QFTGate,
        ) and (written_gate is None or "definition_sha256" in written_gate):
            closed = _control_custom_gate(operation, parameterless=parameterless)
            if (
                closed is None
                and written_gate is None
                and instruction is not None
                and type(operation) is Gate
                and _contains_native_unitary(operation)
            ):
                return _control_unitary_gate(
                    instruction, None, parameterless=parameterless
                )
            return closed
        return None
    if operation.name == "id":
        # The OpenQASM importer constructs U(0, 0, 0) for stdgates.inc id.
        return {"gate": "u", "angles": [0.0, 0.0, 0.0]}
    written_angles = () if written_gate is None else written_gate.get("angles", ())
    angles: list[float | dict[str, Any] | None] = []
    for position, argument in enumerate(operation.params):
        angle: float | dict[str, Any] | None = _control_gate_angle(argument)
        written_angle = (
            written_angles[position]
            if isinstance(written_angles, (list, tuple))
            and position < len(written_angles)
            else None
        )
        if (
            angle is None
            and isinstance(argument, ParameterExpression)
            and phase_names is not None
            and (written_gate is None or isinstance(written_angle, Mapping))
        ):
            coefficient = _literal_gate_scale(argument)
            angle = _control_affine_angle(
                argument,
                phase_names,
                indices,
                portable=written_gate is None,
                loop_scale=coefficient if isinstance(coefficient, float) else None,
            )
            if (
                angle is not None
                and (
                    written_gate is None
                    or isinstance(written_angle, Mapping)
                    and "literal_scale" in written_angle
                )
                and coefficient is not None
            ):
                # Matching affine coefficients cannot establish the rounding
                # of intermediate operations in a more complicated expression.
                angle["literal_scale"] = True
                if loop_index_bounds is not None and (
                    not isinstance(written_angle, Mapping)
                    or "literal_scale_kind" in written_angle
                ):
                    (parameter,) = argument.parameters
                    kind = _loop_scale_kind(
                        coefficient,
                        direct=parameter == loop_index,
                        index_bound=loop_index_bounds.get(parameter),
                    )
                    if kind is not None:
                        angle["literal_scale_kind"] = kind
        angles.append(angle)
    return {"gate": operation.name, "angles": angles}


def _control_custom_gate(
    operation: Gate,
    *,
    parameterless: bool = False,
    unitary: (
        Callable[[CircuitInstruction, tuple[int, ...]], dict[str, str] | None] | None
    ) = None,
    unitary_paths: Set[tuple[int, ...]] = frozenset(),
    normalize_diagonal_wrappers: bool = False,
    stock_sxdg: bool = False,
) -> dict[str, str] | None:
    """Describe fully bound definitions over portable quantum gates."""
    active: set[int] = set()
    known: dict[tuple[int, bool], tuple[QuantumCircuit, dict[str, str]]] = {}
    unitary_leaves = 0

    def describe_box(
        box: BoxOp, wires: Sequence[int], path: tuple[int, ...]
    ) -> dict[str, Any] | None:
        (block,) = box.blocks
        if (
            getattr(box, "annotations", ())
            or block.num_clbits
            or block.num_vars
            or block.num_stretches
            or block.parameters
            or not wires
            or {qubit for item in block.data for qubit in item.qubits}
            != set(block.qubits)
        ):
            # A box's OpenQASM syntax has no explicit operand list. Idle
            # formal wires and nonportable scope data cannot be attested.
            return None
        duration = _control_duration(box.duration, box.unit)
        if box.duration is not None and (
            duration is None
            or (literal := finite_phase_angle(duration.get("value", 0))) is None
            or literal < 0
        ):
            return None
        positions = dict(zip(block.qubits, wires, strict=True))
        proof = records(block, positions, diagonal_name=False, path=path)
        if proof is None:
            return None
        body, phase = proof
        return {"box_duration": duration, "box_body": body, **phase}

    def records(
        definition: QuantumCircuit,
        positions: Mapping[Qubit, int],
        *,
        diagonal_name: bool,
        path: tuple[int, ...],
    ) -> tuple[list[dict[str, Any]], dict[str, list[str]]] | None:
        nonlocal unitary_leaves
        identity = id(definition)
        if identity in active:
            return None
        header = 0.0 if diagonal_name else _control_gate_angle(definition.global_phase)
        if header is None:
            return None
        phase = Fraction(header)
        active.add(identity)
        try:
            body: list[dict[str, Any]] = []
            for item in definition.data:
                operation = item.operation
                wires = [positions[q] for q in item.qubits]
                child: dict[str, Any] | None
                child_path = (*path, len(body)) if unitary is not None else ()
                if type(operation) is BoxOp:
                    child = describe_box(operation, wires, child_path)
                    # QASM can reorder a box's formal operands. Its contents
                    # already use the enclosing gate's ordered wire indices.
                    wires.sort()
                elif type(operation) is GlobalPhaseGate:
                    angle = _control_gate_angle(operation.params[0])
                    if angle is None:
                        return None
                    if not diagonal_name:
                        # OpenQASM can fold these scalar statements into the
                        # scope header or split a header into numeric terms.
                        phase += Fraction(angle)
                        continue
                    child = {"gate": "gphase", "angles": [angle]}
                elif isinstance(operation, _DeferredControlledPhaseGate):
                    if _control_gate_angle(operation.params[0]) is None:
                        return None
                    child = {
                        "deferred_controlled_phase": _deferred_controlled_phase_record(
                            operation
                        )
                    }
                else:
                    child = unitary(item, child_path) if unitary is not None else None
                    if child is None:
                        child = _control_body_gate(operation, None, (), {})
                    else:
                        unitary_leaves += 1
                if child is None:
                    child = visit(operation, child_path)
                if child is None or None in child.get("angles", ()):
                    return None
                body.append({"qubits": wires, **child})
            phase_record = (
                {"phase_exact": [hex(phase.numerator), hex(phase.denominator)]}
                if phase
                else {}
            )
            return body, phase_record
        finally:
            active.remove(identity)

    def visit(gate: Gate, path: tuple[int, ...]) -> dict[str, str] | None:
        plain = type(gate) is Gate
        if type(gate) is PermutationGate:
            if _saved_permutation_pattern(gate.params, gate.num_qubits) is None:
                return None
            # The native pattern is executable. Use the same SWAP-only body
            # that OpenQASM reloads as a plain, parameterless gate.
            gate = gate._qasm_decomposition()
        elif type(gate) is QFTGate:
            gate = _qasm_qft_gate(gate)
        if parameterless and (
            type(gate) is not Gate or gate.params or _has_custom_matrix(gate)
        ):
            return None
        if type(gate) is PauliGate:
            gate = _qasm_pauli_gate(gate)
        elif type(gate) is DiagonalGate:
            diagonal = _qasm_diagonal_gate(gate)
            if diagonal is None:
                return None
            gate = diagonal
        elif (controlled_pauli := _qasm_controlled_pauli_gate(gate)) is not None:
            gate = controlled_pauli
        if not isinstance(gate, Gate) or any(
            _control_gate_angle(argument) is None for argument in gate.params
        ):
            return None
        if type(gate) in (Gate, MCPhaseGate, MCXGate):
            # The executed closed definition of these gates is also what
            # OpenQASM emits. Older MCX synthesis uses an MCPhase body.
            definition = gate.definition
        elif (
            (native := gate.base_class) in (C3SXGate, CU1Gate, RC3XGate)
            or stock_sxdg
            and native is SXdgGate
        ) and is_standard_gate(gate):
            # Qiskit emits the stock primitives in wider MCX and RYY synthesis.
            # OpenQASM emits their stock definitions and reloads plain gates.
            # Fingerprint the stock body because the native matrix does not
            # read a replaced definition on the Python operation.
            definition = native(*gate.params).definition
        else:
            return None
        if (
            definition is None
            or not definition.num_qubits
            or definition.num_clbits
            or definition.parameters
            or parameterless
            and (
                definition.num_qubits != gate.num_qubits
                or definition.num_vars
                or definition.num_stretches
            )
        ):
            return None
        diagonal_name = gate.name == "diagonal" or _qasm3_renamed_gate(
            "diagonal", gate.name
        )
        if (
            diagonal_name
            and plain
            and normalize_diagonal_wrappers
            and (path in unitary_paths or _contains_native_unitary(gate))
        ):
            # An authored wrapper can have this name without being a native
            # diagonal synthesis. Its scalar phases may fold on QASM import.
            diagonal_name = False
        phase = 0.0
        if diagonal_name and _has_qasm3_phase(definition):
            global_phase = _control_gate_angle(definition.global_phase)
            if global_phase is None:
                return None
            phase = global_phase
        identity = id(definition)
        if identity in active:
            return None
        key = (identity, diagonal_name)
        # A shared, matrix-free subtree has the same digest at every position.
        # A persisted claim under this position still needs its own validation.
        if path not in unitary_paths and key in known:
            return known[key][1]

        positions = {qubit: index for index, qubit in enumerate(definition.qubits)}
        before = unitary_leaves
        proof = records(definition, positions, diagonal_name=diagonal_name, path=path)
        if proof is None:
            return None
        body, phase_record = proof

        # Source identifiers can be renamed in OpenQASM. The digest covers
        # the actual gate definitions and their ordered operands instead.
        payload: list[Any] = [definition.num_qubits, body]
        if phase:
            payload.append(phase)
        elif phase_record:
            payload.append(phase_record)
        encoded = json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        record = {"definition_sha256": hashlib.sha256(encoded).hexdigest()}
        # Keep definitions alive while memoizing by identity.
        if before == unitary_leaves:
            known[key] = (definition, record)
        return record

    try:
        return visit(operation, ())
    except RecursionError:
        return None


def _bound_rotation_control_gate(
    operation: object, *, name: str | None = None
) -> dict[str, Any] | None:
    """Verify a finite stock rotation call by its angle and executed body."""
    if not isinstance(operation, Gate) or type(operation) not in (
        Gate,
        *_BOUND_ROTATION_TYPES,
    ):
        return None
    if name is None:
        name = next(
            (
                family
                for family in _BOUND_ROTATION_GATES
                if _qasm3_renamed_gate(family, operation.name)
            ),
            None,
        )
    if (
        name is None
        or (native := _BOUND_ROTATION_GATES.get(name)) is None
        or type(operation) not in (native, Gate)
        or operation.num_qubits != 2
        or not _qasm3_renamed_gate(name, operation.name)
        or len(operation.params) != 1
        or (angle := _control_gate_angle(argument := operation.params[0])) is None
        or type(argument) is int
        and angle != argument
    ):
        return None
    stock = Gate(name, 2, [])
    stock.definition = native(angle).definition
    body = operation if type(operation) is Gate else stock
    if _has_custom_matrix(body):
        return None
    if native is RYYGate:
        proof = _ryy_rotation_proof(angle, use_sx=False)
        actual = _control_custom_gate(body, stock_sxdg=True)
        if actual is None or (
            actual != proof and actual != _ryy_rotation_proof(angle, use_sx=True)
        ):
            return None
    else:
        proof = _control_custom_gate(stock, parameterless=True)
        if body is not stock and _control_custom_gate(body) != proof:
            return None
    if proof is None:
        return None
    return {"gate": name, "angles": [angle], **proof}


def _ryy_rotation_proof(angle: float, *, use_sx: bool) -> dict[str, str] | None:
    """Describe the two stock RYY decompositions with their exact phases."""
    body = QuantumCircuit(2, name="ryy")
    if use_sx:
        body.sxdg([0, 1])
    else:
        body.rx(math.pi / 2, [0, 1])
    body.cx(0, 1)
    body.rz(angle, 1)
    body.cx(0, 1)
    if use_sx:
        body.sx([0, 1])
    else:
        body.rx(-math.pi / 2, [0, 1])
    # Return a common proof after either complete body has been checked so a
    # manifest can compare stock calls produced by different SDK versions.
    return _control_custom_gate(body.to_gate(), stock_sxdg=True)


def _portable_symbolic_gate_definition_digest(operation: object) -> str | None:
    """Describe a plain gate's direct portable body in its call-slot order."""
    if not isinstance(operation, Gate) or type(operation) is not Gate:
        return None
    slots: dict[Parameter, int] = {}
    for index, argument in enumerate(operation.params):
        if not isinstance(argument, Parameter) or argument in slots:
            return None
        slots[argument] = index
    if not slots:
        return None
    definition = operation.definition
    if (
        definition is None
        or definition.num_qubits != operation.num_qubits
        or definition.num_clbits
        or definition.num_vars
        or definition.num_stretches
        or set(definition.parameters) != slots.keys()
        or (phase := _control_gate_angle(definition.global_phase)) is None
    ):
        return None

    positions = {qubit: index for index, qubit in enumerate(definition.qubits)}
    body = []
    for item in definition.data:
        gate = item.operation
        if not is_standard_gate(gate) or gate.name not in _QASM_BODY_GATES:
            return None
        record = _control_body_gate(gate, None, (), {})
        assert record is not None
        for index, argument in enumerate(gate.params):
            if isinstance(argument, Parameter):
                if argument not in slots:
                    return None
                record["angles"][index] = {"slot": slots[argument]}
            elif (
                isinstance(argument, ParameterExpression)
                and argument.parameters
                or record["angles"][index] is None
            ):
                return None
        body.append({"qubits": [positions[qubit] for qubit in item.qubits], **record})

    payload = json.dumps(
        ["symbolic gate slots", operation.num_qubits, len(slots), phase, body],
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class _ReboundQasmGateStage:
    inputs: tuple[tuple[Parameter, Parameter], ...]
    operation: tuple[object, ...]


@dataclass(frozen=True)
class _QasmGateTemplate:
    body: QuantumCircuit
    formals: tuple[Parameter, ...]
    arguments: tuple[object, ...]
    instantiated: QuantumCircuit
    bindings: tuple[tuple[Parameter, int | float], ...] = ()
    rebound: _ReboundQasmGateStage | None = None


def _remember_qasm_gate_template(
    gate: Gate,
    body: QuantumCircuit,
    formals: tuple[Parameter, ...],
    *,
    literal_phase_source: bool,
) -> bool:
    """Keep original call slots when the bound body needs compound inputs."""
    definition = gate.definition
    if (
        type(gate) is not Gate
        or definition is None
        or set(definition.parameters).issubset(
            argument for argument in gate.params if isinstance(argument, Parameter)
        )
    ):
        return False
    global_phase = body.global_phase
    if isinstance(global_phase, ParameterExpression) and global_phase.parameters:
        if (
            not literal_phase_source
            or (phase := _control_gate_angle(global_phase)) is None
            or not _qasm_template_dummy_phase(body, phase)
        ):
            return False
        # Drop only the importer's known bookkeeping on copies. In particular,
        # a legacy dummy subtraction can become a dynamic expression after
        # binding its formal to a compound argument.
        body = body.copy()
        body.global_phase = phase
        definition = definition.copy()
        definition.global_phase = phase
    if _qasm_gate_template_signature(body, formals) is None:
        return False
    gate.definition = definition
    setattr(
        gate,
        "_quport_qasm_gate_template",
        _QasmGateTemplate(body, formals, tuple(gate.params), definition.copy()),
    )
    return True


def _qasm_template_dummy_phase(body: QuantumCircuit, phase: float) -> bool:
    value = body.global_phase
    assert isinstance(value, ParameterExpression)
    # An unused formal has no gate angle of its own. The importer inserts a
    # direct subtraction so Qiskit will still expose the formal to the caller.
    if any(
        argument.parameters & value.parameters
        for item in body.data
        for argument in item.operation.params
        if isinstance(argument, ParameterExpression)
    ):
        return False
    tree = _phase_replay_expression(
        value, legacy=hasattr(value, "_symbol_expr"), allow_snapshot=False
    )
    if tree is None:
        # Qiskit 2.2 records the native zero references with no arithmetic
        # replay. The caller has verified the source has only literal phases
        # and no primitive operation refers to these formals.
        replay = getattr(value, "_qpy_replay", None)
        return isinstance(replay, (list, tuple)) and not replay
    pending = [tree]
    literals = []
    names = {parameter.name for parameter in value.parameters}
    while pending:
        node = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            pending.extend((node.left, node.right))
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Sub)
            and isinstance(node.left, ast.Name)
            and isinstance(node.right, ast.Name)
            and node.left.id == node.right.id
            and node.left.id in names
        ):
            continue
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mult)
            and isinstance(node.left, ast.Name)
            and node.left.id in names
            and _phase_numeric_literal(node.right) == 0
        ):
            # Newer parameter backends store the same dummy as a zero product.
            continue
        elif (number := _phase_numeric_literal(node)) is not None:
            if number:
                literals.append(number)
        else:
            return False
    return literals == ([phase] if phase else [])


def _qasm_template_exact_binary_scales(tree: ast.expr) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div):
            continue
        literal = _phase_numeric_literal(node.right)
        divisor = finite_phase_angle(literal)
        if divisor is None or divisor != literal or abs(math.frexp(divisor)[0]) != 0.5:
            continue
        reciprocal = 1.0 / divisor
        if math.isfinite(reciprocal):
            # Older writers can print these divisions as multiplication. Both
            # spellings round the same exact binary scaling of the same operand.
            node.op = ast.Mult()
            node.right = ast.Constant(value=reciprocal)


def _qasm_gate_template_signature(
    body: QuantumCircuit, inputs: Sequence[Parameter]
) -> list[Any] | None:
    """Describe an executable standard-gate body without regrouping angles."""
    if (
        body.num_clbits
        or body.num_vars
        or body.num_stretches
        or isinstance(body.global_phase, ParameterExpression)
        and body.global_phase.parameters
        or (phase := _control_gate_angle(body.global_phase)) is None
    ):
        return None
    slots = {parameter: f"p{index}" for index, parameter in enumerate(inputs)}
    if len(slots) != len(inputs) or not set(body.parameters) <= slots.keys():
        return None
    positions = {qubit: index for index, qubit in enumerate(body.qubits)}
    instructions = []
    exact_phase = Fraction(phase)
    for item in body.data:
        gate = item.operation
        if type(gate) is GlobalPhaseGate:
            angle = _control_gate_angle(gate.params[0])
            if angle is None:
                return None
            exact_phase += Fraction(angle)
            continue
        if not item.is_standard_gate() or gate.name not in _QASM_BODY_GATES:
            return None
        record = _control_body_gate(gate, None, (), {})
        if record is None:
            return None
        for index, argument in enumerate(gate.params):
            if isinstance(argument, ParameterExpression) and argument.parameters:
                key = _qasm_template_argument_key(argument, slots)
                if key is None:
                    return None
                record["angles"][index] = key
            elif record["angles"][index] is None:
                return None
        instructions.append({"qubits": [positions[q] for q in item.qubits], **record})
    phase_record = [hex(exact_phase.numerator), hex(exact_phase.denominator)]
    return [body.num_qubits, len(inputs), phase_record, instructions]


def _qasm_template_argument_key(
    argument: ParameterExpression,
    slots: Mapping[Parameter, str],
    *,
    staged: bool = False,
) -> tuple[object, ...] | None:
    if isinstance(argument, Parameter):
        return ("input", name) if (name := slots.get(argument)) is not None else None
    tree = _phase_replay_expression(
        argument,
        legacy=hasattr(argument, "_symbol_expr"),
        allow_snapshot=False,
        parameter_name=lambda parameter: slots.get(parameter, ""),
    )
    if tree is None:
        return None
    _qasm_template_exact_binary_scales(tree)
    if staged:
        tree = _QasmStagedUnitScale().visit(tree)
    source = ast.unparse(tree)
    return _gate_expression_key(
        ast.parse(source, mode="eval").body, set(slots.values()), source
    )


class _QasmStagedUnitScale(ast.NodeTransformer):
    """Normalize the unit products that SDKs insert around a signed input."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        self.generic_visit(node)
        if isinstance(node.op, ast.Mult):
            for term, scale in ((node.left, node.right), (node.right, node.left)):
                if isinstance(term, ast.Name):
                    literal = _phase_numeric_literal(scale)
                    if literal == 1:
                        return term
                    if literal == -1:
                        return ast.UnaryOp(op=ast.USub(), operand=term)
        return node


def _verified_qasm_gate_template(
    operation: object,
) -> tuple[_QasmGateTemplate, list[Any]] | None:
    if not isinstance(operation, Gate) or type(operation) is not Gate:
        return None
    template = getattr(operation, "_quport_qasm_gate_template", None)
    if (
        not isinstance(template, _QasmGateTemplate)
        or (definition := operation.definition) is None
        or template.body.num_qubits != operation.num_qubits
        or len(template.formals) != len(operation.params)
        or not _argument_parameters(operation)
        or any(
            not isinstance(argument, ParameterExpression)
            and _control_gate_angle(argument) is None
            for argument in operation.params
        )
        or (signature := _qasm_gate_template_signature(template.body, template.formals))
        is None
    ):
        return None
    # A copied or edited instruction can retain the attachment without
    # executing it. Prove the current body matches the template at this call.
    inputs = tuple(sorted(_argument_parameters(operation), key=lambda p: p.name))
    if set(inputs) < _qasm_argument_parameters(template.arguments):
        # Rebinding a formal body to already-folded arguments can change how
        # the SDK evaluates its remaining symbols, even with identical text.
        return None
    try:
        expected = template.body.assign_parameters(
            dict(zip(template.formals, operation.params, strict=True)), strict=False
        )
        active = _qasm_gate_template_signature(definition, inputs)
        if active is None or active != _qasm_gate_template_signature(expected, inputs):
            return None
    except (
        ArithmeticError,
        CircuitError,
        KeyError,
        RecursionError,
        SyntaxError,
        ValueError,
    ):
        return None
    return template, signature


@dataclass(frozen=True)
class _QasmStagedGate:
    template: _QasmGateTemplate
    bindings: tuple[tuple[Parameter, int | float], ...]
    signature: list[Any]


def _verified_qasm_staged_gate(
    operation: object, *, input_names: Mapping[Parameter, str] | None = None
) -> _QasmStagedGate | None:
    if not isinstance(operation, Gate) or type(operation) is not Gate:
        return None
    template = getattr(operation, "_quport_qasm_gate_template", None)
    if not isinstance(template, _QasmGateTemplate):
        return None
    rebound = template.rebound
    if rebound is None:
        bindings = _prove_partial_numeric_binding(
            template.arguments,
            template.instantiated,
            operation,
            recorded=template.bindings,
        )
        if not bindings:
            return None
    else:
        if _rebound_qasm_gate_signature(operation) != rebound.operation:
            return None
        bindings = template.bindings
    body = _qasm_gate_template_signature(template.body, template.formals)
    if body is None:
        return None
    names = input_names or {}
    labels = {
        parameter: names.get(parameter, parameter.name)
        for parameter in _argument_parameters(operation)
    }
    if len(set(labels.values())) != len(labels):
        return None
    inputs = sorted(labels, key=labels.__getitem__)
    slots = {parameter: f"p{index}" for index, parameter in enumerate(inputs)}
    if rebound is not None:
        slots = {parameter: slots[target] for parameter, target in rebound.inputs}
    slots.update(
        {parameter: f"bound{index}" for index, (parameter, _) in enumerate(bindings)}
    )
    arguments = []
    for argument in template.arguments:
        key = (
            _qasm_template_argument_key(argument, slots, staged=True)
            if isinstance(argument, ParameterExpression) and argument.parameters
            else _control_gate_angle(argument)
        )
        if key is None:
            return None
        arguments.append(key)
    # Bind the original argument expressions and the numeric stage to the
    # manifest. Folding the annotated constants into a gate call is different.
    signature = [body, arguments, [repr(value) for _, value in bindings]]
    return _QasmStagedGate(template, bindings, signature)


def _rebound_qasm_gate_signature(operation: Gate) -> tuple[object, ...] | None:
    definition = operation.definition
    if definition is None or not _primitive_body(definition, operation.num_qubits):
        return None
    try:
        return _raw_operation_signature(operation)
    except (ArithmeticError, CircuitError, KeyError, RuntimeError, ValueError):
        return None


def _restore_qasm_staged_inputs(
    circuit: QuantumCircuit, staged: Mapping[str, int | float]
) -> QuantumCircuit:
    if not staged:
        return circuit
    parameters = {parameter.name: parameter for parameter in circuit.parameters}
    if not staged.keys() <= parameters.keys():
        raise ValueError("OpenQASM staged binding does not name an input")
    bindings = {parameters[name]: value for name, value in staged.items()}

    def remember(body: QuantumCircuit) -> None:
        for index, item in enumerate(body.data):
            operation = item.operation
            if isinstance(operation, ControlFlowOp):
                for block in operation.blocks:
                    remember(block)
            elif isinstance(
                template := getattr(operation, "_quport_qasm_gate_template", None),
                _QasmGateTemplate,
            ):
                inputs = _qasm_argument_parameters(template.arguments)
                recorded = tuple(
                    (parameter, value)
                    for parameter, value in bindings.items()
                    if parameter in inputs
                )
                if recorded:
                    setattr(
                        operation,
                        "_quport_qasm_gate_template",
                        replace(template, bindings=recorded),
                    )
                    body.data[index] = item.replace(operation=operation)

    remember(circuit)
    return circuit.assign_parameters(bindings)


def _stage_qasm_gate_bindings(
    circuit: QuantumCircuit,
) -> tuple[QuantumCircuit, dict[Parameter, int | float]]:
    """Restore calls before binding, using distinct inputs for staged constants."""
    taken = {parameter.name for parameter in circuit.parameters}
    bindings: dict[Parameter, int | float] = {}

    def scope(body: QuantumCircuit) -> QuantumCircuit:
        replacements = {}
        for index, item in enumerate(body.data):
            operation = item.operation
            if isinstance(operation, ControlFlowOp):
                blocks = operation.blocks
                children = tuple(scope(block) for block in blocks)
                if any(
                    old is not new for old, new in zip(blocks, children, strict=True)
                ):
                    updated = operation.replace_blocks(children)
                    updated.label = operation.label
                    replacements[index] = item.replace(operation=updated)
                continue
            staged = _verified_qasm_staged_gate(operation)
            if staged is None:
                continue
            if not bindings:
                # A lexical loop index need not appear in circuit.parameters.
                # Reserve its name before adding inputs to any loop body.
                _, loop_indices = _qasm_parameter_scopes(circuit)
                taken.update(parameter.name for parameter in loop_indices)
            template = staged.template
            aliases = (
                {
                    before: after
                    for before, after in template.rebound.inputs
                    if before != after
                }
                if template.rebound
                else {}
            )
            for parameter, value in staged.bindings:
                # Separate call placeholders keep the SDK's binding order
                # even when calls previously shared parameter identities.
                name = _fresh_register_name(
                    f"quport_bound_gate_{len(bindings):08d}", taken
                )
                taken.add(name)
                placeholder = Parameter(name)
                bindings[placeholder] = value
                aliases[parameter] = placeholder
            arguments = tuple(
                (
                    argument.subs(aliases, allow_unknown_parameters=True)
                    if isinstance(argument, ParameterExpression)
                    and argument.parameters & aliases.keys()
                    else argument
                )
                for argument in template.arguments
            )
            restored = Gate(
                operation.name, operation.num_qubits, arguments, label=operation.label
            )
            restored.definition = template.body.assign_parameters(
                dict(zip(template.formals, arguments, strict=True)), strict=False
            )
            setattr(
                restored,
                "_quport_qasm_gate_template",
                _QasmGateTemplate(
                    template.body,
                    template.formals,
                    arguments,
                    restored.definition,
                ),
            )
            replacements[index] = item.replace(operation=restored)
        if not replacements:
            return body
        rebuilt = body.copy_empty_like()
        if rebuilt.global_phase != body.global_phase:
            rebuilt.global_phase = 0
            rebuilt.append(GlobalPhaseGate(body.global_phase), [])
        for index, item in enumerate(body.data):
            rebuilt.append(replacements.get(index, item))
        return rebuilt

    return scope(circuit), bindings


def _portable_gate_definition_digest(
    operation: object, *, staged_input_names: Mapping[Parameter, str] | None = None
) -> str | None:
    if (controlled_pauli := _qasm_controlled_pauli_gate(operation)) is not None:
        assert isinstance(operation, ControlledGate)
        word = _controlled_pauli_word(operation.params, operation.num_qubits)
        record = _control_custom_gate(controlled_pauli)
        if word is not None and record is not None:
            return _controlled_pauli_definition_digest(
                record["definition_sha256"], word
            )
    if (
        type(operation) in (Gate, PauliGate, DiagonalGate, QFTGate)
        and (record := _control_custom_gate(operation)) is not None
    ):
        return record["definition_sha256"]
    if (
        staged := _verified_qasm_staged_gate(operation, input_names=staged_input_names)
    ) is not None:
        template_record = ["OpenQASM staged gate template", staged.signature]
    elif (digest := _portable_symbolic_gate_definition_digest(operation)) is not None:
        return digest
    elif (verified := _verified_qasm_gate_template(operation)) is not None:
        template_record = ["OpenQASM gate template", verified[1]]
    else:
        return None
    payload = json.dumps(
        template_record,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _controlled_pauli_word(params: object, width: int) -> str | None:
    if isinstance(params, (tuple, list)) and len(params) == 1:
        (word,) = params
        if isinstance(word, str) and 0 < len(word) < width and set(word) <= set("IXYZ"):
            return word
    return None


def _controlled_pauli_definition_digest(body: str, word: str) -> str:
    payload = json.dumps(["controlled Pauli", body, word], separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


# The portable bodies of Qiskit's historical closed MCX syntheses. The
# four-control body changed between 2.0 and 2.2, and the five- and six-control
# bodies changed in both 2.2 and 2.6. The same bodies keep their fingerprints
# when OpenQASM imports their nested operations as plain gates.
_LEGACY_MCX_BODY_DIGESTS = {
    4: frozenset(
        {
            "965c64bec92752c68c98ba40b3f824b9419737a7ca7df35d8f32953f19fcc6a8",
            "8a675061a8e75e8cfc9752216c24d4e9d6a4199ab86e01774b0e179c4820637f",
        }
    ),
    5: frozenset(
        {
            "e9d411d37b2a5d7f11dc00374d5c662b8edad11cc59112d3387fee3ae600baba",
            "2ca550d39ad1b96be7f16c8e9812f8e8ece834981e737bf4d94b55e9780bd955",
            "fb91e5604927c9c5b6bf35387cf685532aab60f3bb0e666de6cc1e18e01ba938",
        }
    ),
    6: frozenset(
        {
            "786f259a6495a4a5773862f1f56769afd8be953403e2228caa060841142f044e",
            "acd8cbe3f2cc1da7ab717b9926df11840157a631478431bbf598e1d0da0130d3",
            "94c70b8e15bbf0ce1b63f86e2a4c71c2ac7eec98549d8b14c7f5687faf68361a",
        }
    ),
}


@cache
def _stock_c3x_body_digest() -> str | None:
    from qiskit.synthesis.multi_controlled import synth_c3x

    stock = Gate("mcx", 4, [])
    stock.definition = synth_c3x()
    record = _control_custom_gate(stock)
    return None if record is None else record["definition_sha256"]


def _closed_plain_gate_definition(operation: object) -> QuantumCircuit | None:
    if not isinstance(operation, Gate) or type(operation) is not Gate:
        return None
    body = operation.definition
    if (
        operation.params
        or body is None
        or body.num_qubits != operation.num_qubits
        or body.num_clbits
        or body.num_vars
        or body.num_stretches
        or body.parameters
        or _control_gate_angle(body.global_phase) != 0.0
    ):
        return None
    return body


def _legacy_pauli_instructions(
    body: QuantumCircuit,
) -> list[tuple[CircuitInstruction, tuple[int, ...]]]:
    positions = {qubit: index for index, qubit in enumerate(body.qubits)}
    return [
        (item, tuple(positions[qubit] for qubit in item.qubits)) for item in body.data
    ]


def _legacy_pauli_body_matches(
    body: QuantumCircuit, word: str, controls: int, open_wires: tuple[int, ...]
) -> bool:
    actual = _legacy_pauli_instructions(body)
    if open_wires:
        flips = len(open_wires)
        if len(actual) != 2 * flips + 1:
            return False
        for segment in (actual[:flips], actual[flips + 1 :]):
            if any(
                wires != (wire,)
                or not item.is_standard_gate()
                or not is_standard_gate(item.operation, "x")
                for (item, wires), wire in zip(segment, open_wires, strict=True)
            ):
                return False
        core, wires = actual[flips]
        closed = _closed_plain_gate_definition(core.operation)
        if wires != tuple(range(body.num_qubits)) or closed is None:
            return False
        actual = _legacy_pauli_instructions(closed)

    # Qiskit writes the target operators in little-endian word order. Y and
    # Z are conjugations of a closed controlled X on the same target wire.
    expected: list[tuple[str, tuple[int, ...]]] = []
    control_wires = tuple(range(controls))
    controlled_x = "cx" if controls == 1 else "ccx" if controls == 2 else "mcx"
    for target, letter in enumerate(reversed(word), start=controls):
        if letter == "I":
            continue
        if not controls:
            expected.append((letter.lower(), (target,)))
            continue
        if letter in "YZ":
            expected.append(("sdg" if letter == "Y" else "h", (target,)))
        expected.append((controlled_x, (*control_wires, target)))
        if letter in "YZ":
            expected.append(("s" if letter == "Y" else "h", (target,)))

    if len(actual) != len(expected):
        return False
    for (item, actual_wires), (name, wires) in zip(actual, expected, strict=True):
        if actual_wires != wires:
            return False
        gate = item.operation
        if name != "mcx":
            if not item.is_standard_gate() or not is_standard_gate(gate, name):
                return False
        elif (
            type(gate) not in (Gate, MCXGate)
            or gate.params
            or (record := _control_custom_gate(gate)) is None
            or (
                record["definition_sha256"] != _stock_c3x_body_digest()
                if controls == 3
                else record["definition_sha256"]
                not in _LEGACY_MCX_BODY_DIGESTS[controls]
            )
        ):
            return False
    return True


def _verified_legacy_pauli_word(op: RemoteOp, operation: object) -> str | None:
    if (
        not isinstance(op.params, (list, tuple))
        or len(op.params) != 1
        or not isinstance(word := op.params[0], str)
        or not word
        or not set(word) <= set("IXYZ")
        or (body := _closed_plain_gate_definition(operation)) is None
    ):
        return None
    controls = body.num_qubits - len(word)
    if not 0 <= controls <= max(_LEGACY_MCX_BODY_DIGESTS):
        return None
    prefix = "c" * controls if controls <= 2 else f"c{controls}"
    stock_name = prefix + "pauli"
    open_wires: tuple[int, ...] = ()
    if op.name != stock_name:
        stem = stock_name + "_o"
        if not controls or not op.name.startswith(stem):
            return None
        suffix = op.name[len(stem) :]
        if not re.fullmatch(r"0|[1-9][0-9]?", suffix):
            return None
        state = int(suffix)
        if state >= (1 << controls) - 1:
            return None
        open_wires = tuple(wire for wire in range(controls) if not state & (1 << wire))
    if not _legacy_pauli_body_matches(body, word, controls, open_wires):
        return None
    return word


def _saved_permutation_pattern(params: object, width: int) -> tuple[int, ...] | None:
    if not isinstance(params, (list, tuple)) or len(params) != 1:
        return None
    (payload,) = params
    if isinstance(payload, np.ndarray):
        if payload.dtype.kind not in "iu" or payload.shape != (width,):
            return None
        pattern = tuple(map(int, payload))
    elif (
        isinstance(payload, Mapping)
        and payload.keys() == {"type", "repr"}
        and payload["type"] == "ndarray"
        and isinstance(written := payload["repr"], str)
        and written.startswith("[")
        and written.endswith("]")
    ):
        # Older manifests contain NumPy's full whitespace-separated array
        # spelling. Abbreviated arrays and non-integer tokens carry no proof.
        words = written[1:-1].split()
        digits = len(str(width - 1))
        if len(words) != width or any(
            not word.isascii() or not word.isdecimal() or len(word) > digits
            for word in words
        ):
            return None
        pattern = tuple(map(int, words))
    else:
        return None
    return pattern if set(pattern) == set(range(width)) else None


def _verified_saved_permutation(
    op: RemoteOp, operation: object
) -> tuple[int, ...] | None:
    """Match a native permutation payload to a reloaded SWAP-only definition."""
    if (
        op.name != "permutation"
        or not isinstance(operation, Gate)
        or (body := _closed_plain_gate_definition(operation)) is None
        or (pattern := _saved_permutation_pattern(op.params, body.num_qubits)) is None
    ):
        return None
    exported = f"permutation__{'_'.join(map(str, pattern))}_"
    if operation.name != op.name and not _qasm3_renamed_gate(exported, operation.name):
        return None
    actual = list(range(body.num_qubits))
    for item in body.data:
        if not item.is_standard_gate() or not is_standard_gate(item.operation, "swap"):
            return None
        left, right = (body.find_bit(bit).index for bit in item.qubits)
        actual[left], actual[right] = actual[right], actual[left]
    return pattern if tuple(actual) == pattern else None


def _generated_two_wire_phase_state(name: str) -> int | None:
    """Identify Qiskit's generated names for a two-wire controlled scalar."""
    match = re.fullmatch(r"cccircuit-[0-9]+(?:_o([012]))?", name)
    if match is None:
        return None
    return int(match[1] or 3)


def _two_wire_phase_state(name: str) -> int | None:
    # The native open CP selects control=0 and target=1.
    return 2 if name == "cp_o0" else _generated_two_wire_phase_state(name)


def _two_wire_phase_definition(operation: object) -> QuantumCircuit | None:
    if not isinstance(operation, Gate) or type(operation) not in (
        Gate,
        ControlledGate,
        MCPhaseGate,
    ):
        return None
    definition: QuantumCircuit | None = operation.definition
    if (
        definition is None
        or definition.num_qubits != 2
        or definition.num_clbits
        or _has_qasm3_phase(definition)
    ):
        return None
    return definition


def _two_wire_phase_argument(operation: object, state: int) -> object:
    """Find the sole phase after proving the two-wire wrapper's open controls."""
    gate: Any = operation
    if type(gate) is CPhaseGate:
        return gate.params[0] if state == (2 | gate.ctrl_state) else None
    if state != 3:
        outer = _two_wire_phase_definition(operation)
        flips = 2 - state.bit_count()
        if outer is None or len(outer.data) != 2 * flips + 1:
            return None
        open_wires = {
            qubit for bit, qubit in enumerate(outer.qubits) if not state & (1 << bit)
        }
        for side in (outer.data[:flips], outer.data[flips + 1 :]):
            if (
                any(
                    not is_standard_gate(item.operation) or item.operation.name != "x"
                    for item in side
                )
                or {item.qubits[0] for item in side} != open_wires
            ):
                return None
        gate = outer.data[flips].operation

    seen = set()
    while type(gate) is not CPhaseGate:
        definition = _two_wire_phase_definition(gate)
        if definition is None or len(definition.data) != 1 or id(gate) in seen:
            return None
        seen.add(id(gate))
        gate = definition.data[0].operation
    if gate.ctrl_state != 1:
        return None
    return gate.params[0]


def _generated_phase_parameter_token(parameter: Parameter) -> str:
    return f"input_{parameter.uuid.hex}"


def _generated_phase_expression(
    argument: ParameterExpression, *, live_wrapper: bool = False
) -> ast.expr | None:
    expression = _phase_replay_expression(
        argument,
        legacy=hasattr(argument, "_symbol_expr"),
        allow_snapshot=False,
        parameter_name=_generated_phase_parameter_token,
    )
    if (
        live_wrapper
        and isinstance(expression, ast.BinOp)
        and isinstance(expression.op, ast.Add)
        and _phase_numeric_literal(expression.left) == 0
    ):
        # Qiskit's floor control synthesis adds a zero circuit phase.
        expression = expression.right
    return expression


def _generated_phase_multiplier(
    expression: ast.expr, parameter: Parameter
) -> float | None:
    coefficient = _literal_parameter_scale(
        expression, _generated_phase_parameter_token(parameter)
    )
    multiplier = finite_phase_angle(coefficient)
    return multiplier if multiplier is not None and multiplier == coefficient else None


def _literal_gate_scale(argument: ParameterExpression) -> int | float | None:
    parameters = argument.parameters
    if len(parameters) != 1:
        return None
    (parameter,) = parameters
    coefficient = _literal_parameter_scale(
        _generated_phase_expression(argument),
        _generated_phase_parameter_token(parameter),
    )
    if coefficient in (0, 1) or finite_phase_angle(coefficient) != coefficient:
        return None
    return coefficient


def _portable_generated_phase_expression(
    argument: ParameterExpression, *, live_wrapper: bool
) -> bool:
    if isinstance(argument, Parameter):
        return True
    parameters = tuple(argument.parameters)
    if not 1 <= len(parameters) <= 2:
        return False
    expression = _generated_phase_expression(argument, live_wrapper=live_wrapper)
    if expression is None:
        return False

    def phase_parameter(node: ast.expr) -> Parameter | None:
        for parameter in parameters:
            if (
                isinstance(node, ast.Name)
                and node.id == _generated_phase_parameter_token(parameter)
                or _generated_phase_multiplier(node, parameter) is not None
            ):
                return parameter
        return None

    if isinstance(expression, ast.BinOp) and isinstance(
        expression.op, ast.Add | ast.Sub
    ):
        base, offset = expression.left, expression.right
        if len(parameters) == 2:
            first, second = phase_parameter(base), phase_parameter(offset)
            return first is not None and second is not None and first != second
        if (
            isinstance(expression.op, ast.Add)
            and _phase_numeric_literal(base) is not None
        ):
            base, offset = offset, base
        literal = _phase_numeric_literal(offset)
        if (
            (value := finite_phase_angle(literal)) is None
            or not value
            or value != literal
        ):
            return False
        expression = base
    return len(parameters) == 1 and phase_parameter(expression) is not None


def _two_wire_phase_digest(
    operation: object,
    state: int,
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...] = (),
) -> str | None:
    """Digest a proven control state and a phase with unambiguous evaluation order."""
    argument = _two_wire_phase_argument(operation, state)
    angle: float | dict[str, Any] | None = _control_gate_angle(argument)
    if (
        angle is None
        and isinstance(argument, ParameterExpression)
        and _portable_generated_phase_expression(
            argument, live_wrapper=type(operation) is ControlledGate
        )
    ):
        angle = _control_affine_angle(argument, phase_names, indices, portable=True)
    if angle is None:
        return None
    payload = json.dumps(
        ["generated two-wire phase", state, angle],
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _restore_two_wire_phase_precision(
    operation: object, state: int, indices: tuple[Parameter | None, ...] = ()
) -> Gate | None:
    """Restore a verified wrapper's single binary64 product on affected SDKs."""
    if not isinstance(operation, Gate) or type(operation) is not Gate:
        return None
    argument = _two_wire_phase_argument(operation, state)
    if not isinstance(argument, ParameterExpression) or len(argument.parameters) != 1:
        return None
    expression = _generated_phase_expression(argument)
    if expression is None:
        return None
    (parameter,) = argument.parameters
    multiplier = _generated_phase_multiplier(expression, parameter)
    if (
        multiplier is None
        or parameter in indices
        or _argument_parameters(operation) != {parameter}
    ):
        return None
    restored = _DeferredControlledPhaseGate(
        parameter, (1,), 2, state, multiplication=_DeferredPhaseProduct(multiplier)
    )
    restored.label = operation.label
    return restored


_VerifiedPhaseUpgrades: TypeAlias = dict[tuple[int, ...], Gate]


def _apply_verified_phase_upgrades(
    operation: Any, upgrades: _VerifiedPhaseUpgrades
) -> Any:
    """Replace only the verified instructions using their original block positions."""
    parents = {path[:depth] for path in upgrades for depth in range(0, len(path), 2)}

    def visit(operation: Any, path: tuple[int, ...]) -> Any:
        if (replacement := upgrades.get(path)) is not None:
            return replacement
        if path not in parents or not isinstance(operation, ControlFlowOp):
            return operation
        blocks = []
        for index, block in enumerate(operation.blocks):
            items = []
            changed = False
            for offset, item in enumerate(block.data):
                original = item.operation
                updated = visit(original, (*path, index, offset))
                changed |= updated is not original
                items.append(
                    item if updated is original else item.replace(operation=updated)
                )
            if changed:
                rebuilt = block.copy_empty_like()
                if rebuilt.global_phase != block.global_phase:
                    rebuilt.global_phase = 0
                    rebuilt.append(GlobalPhaseGate(block.global_phase), [])
                for item in items:
                    rebuilt.append(item, copy=False)
                blocks.append(rebuilt)
            else:
                blocks.append(block)
        updated = operation.replace_blocks(blocks)
        updated.label = operation.label
        if isinstance(operation, ForLoopOp):
            _carry_unused_uint_loop_declaration(operation, updated)
        return updated

    return visit(operation, ())


def _two_wire_phase_source_state(operation: Any) -> int | None:
    if (
        type(operation) is CPhaseGate
        and operation.ctrl_state == 0
        and operation.name == "cp_o0"
    ):
        return 2
    if (
        type(operation) is ControlledGate
        and operation.num_ctrl_qubits == 2
        and operation.base_gate is not None
        and not operation.base_gate.num_qubits
        and (state := _generated_two_wire_phase_state(operation.name)) is not None
        and state == operation.ctrl_state
    ):
        return state
    return None


def _remote_gate_definition_proof(
    instruction: CircuitInstruction,
    phase_names: Callable[[], Mapping[Parameter, str]],
) -> tuple[str | None, str | None, np.ndarray | None]:
    operation = instruction.operation
    if (state := _two_wire_phase_source_state(operation)) is not None:
        return _two_wire_phase_digest(operation, state, phase_names), None, None
    if (
        type(operation) is UnitaryGate
        and 2 <= operation.num_qubits <= _MAX_UNITARY_QUBITS
        and (matrix := _qasm_unitary_matrix(instruction, operation)) is not None
    ):
        if (body := _unitary_body_digest(instruction, matrix)) is not None:
            return _unitary_definition_digest(body, matrix), body, matrix
        return None, None, None
    return _portable_gate_definition_digest(operation), None, None


def _unitary_body_digest(
    instruction: CircuitInstruction,
    matrix: np.ndarray,
    *,
    declared_body: str | None = None,
) -> str | None:
    """Verify a native matrix or portable body's relation to that matrix."""
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info import Operator

    operation = instruction.operation
    width = operation.num_qubits
    tolerance = 1e-12
    if (
        not 0 < width <= _MAX_UNITARY_QUBITS
        or matrix.shape != (1 << width, 1 << width)
        or not np.isfinite(matrix).all()
        or np.any(np.abs(matrix.real) > 1 + tolerance)
        or np.any(np.abs(matrix.imag) > 1 + tolerance)
    ):
        return None
    try:
        native = UnitaryGate(matrix)
    except ValueError:
        return None
    if type(operation) is UnitaryGate:
        stored = _qasm_unitary_matrix(instruction, operation)
        if stored is None or not _arrays_equal(stored, matrix):
            return None
        # The source executes this matrix directly. A new record provides its
        # producer's body hash so validation need not synthesize it locally.
        if declared_body is not None:
            return declared_body
        # Use the same stock synthesis as the native matrix exporter.
        operation = _qasm_unitary_gate(native)
    elif type(operation) is not Gate or operation.params:
        return None
    portable = operation
    if operation.name != "unitary":
        # The imported gate can retain an authored name or gain an alias.
        # Its name does not select the proof format for a unitary matrix.
        portable = Gate("unitary", width, [])
        portable.definition = operation.definition
    body = _portable_gate_definition_digest(portable)
    if body is None or (declared_body is not None and body != declared_body):
        return None
    # A reloaded circuit can be checked directly against the matrix from the
    # manifest. Its originating SDK's synthesis need not be recreated.
    try:
        if not np.allclose(Operator(operation).data, matrix, rtol=0, atol=tolerance):
            return None
    except QiskitError:
        return None
    return body


def _contains_native_unitary(operation: Gate) -> bool:
    """Find packed native matrices inside a materialized closed wrapper."""
    pending: list[Instruction] = [operation]
    visited: dict[int, QuantumCircuit] = {}
    while pending:
        gate = pending.pop()
        if type(gate) is UnitaryGate:
            return True
        if type(gate) is Gate and (definition := gate._definition) is not None:
            scopes = (definition,)
        elif type(gate) is BoxOp:
            scopes = gate.blocks
        else:
            continue
        for scope in scopes:
            if id(scope) not in visited:
                visited[id(scope)] = scope
                pending.extend(item.operation for item in scope.data)
    return False


def _control_unitary_gate(
    instruction: CircuitInstruction,
    written: Mapping[str, Any] | None,
    *,
    parameterless: bool,
) -> dict[str, Any] | None:
    """Attest matrices at their ordered leaf positions in a closed gate."""
    claims: dict[tuple[int, ...], Mapping[str, Any]] = {}
    if written is not None:
        proofs = written.get("unitaries")
        if not isinstance(proofs, (tuple, list)) or not proofs:
            return None
        for proof in proofs:
            if (
                not isinstance(proof, Mapping)
                or proof.keys() != {"path", "matrix", "body_sha256"}
                or not isinstance(path := proof["path"], (tuple, list))
                or any(type(slot) is not int or slot < 0 for slot in path)
                or tuple(path) in claims
            ):
                return None
            claims[tuple(path)] = proof

    operation = instruction.operation
    unitary_paths = {
        path[:length] for path in claims for length in range(len(path) + 1)
    }

    def describe(*, normalize_diagonal_wrappers: bool) -> dict[str, Any] | None:
        expected = claims.copy()
        verified = []

        def component(
            leaf: CircuitInstruction, path: tuple[int, ...]
        ) -> dict[str, str] | None:
            child = leaf.operation
            proof = expected.get(path)
            declared_body = None
            if proof is None:
                if written is not None or type(child) is not UnitaryGate:
                    return None
                matrix = _qasm_unitary_matrix(leaf, child)
            else:
                declared_body = _manifest_definition_digest(proof["body_sha256"])
                if declared_body is None:
                    return None
                matrix = _manifest_unitary_matrix(
                    (proof["matrix"],), width=child.num_qubits
                )
            if (
                matrix is None
                or (
                    body := _unitary_body_digest(
                        leaf, matrix, declared_body=declared_body
                    )
                )
                is None
            ):
                return None
            expected.pop(path, None)
            verified.append(
                {"path": path, "matrix": matrix.tolist(), "body_sha256": body}
            )
            return {"definition_sha256": _unitary_definition_digest(body, matrix)}

        if type(operation) is UnitaryGate or () in expected:
            record = component(instruction, ())
        elif type(operation) is Gate:
            record = _control_custom_gate(
                operation,
                parameterless=parameterless,
                unitary=component,
                unitary_paths=unitary_paths,
                normalize_diagonal_wrappers=normalize_diagonal_wrappers,
            )
        else:
            return None
        if (
            record is None
            or expected
            or not verified
            or (
                written is not None
                and record["definition_sha256"] != written.get("definition_sha256")
            )
        ):
            return None
        return {**record, "unitaries": verified}

    proof = describe(normalize_diagonal_wrappers=True)
    if (
        proof is None
        and written is not None
        and type(operation) is Gate
        and () not in claims
    ):
        # Older producers used the diagonal phase representation for every
        # definition with that export name. Keep a matching legacy digest.
        return describe(normalize_diagonal_wrappers=False)
    return proof


def _unitary_definition_digest(body: str, matrix: np.ndarray) -> str:
    """Bind the portable body digest to the exact recorded matrix."""
    payload = ["unitary", body, _json_safe_value(matrix.tolist())]
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _deferred_phase_record(
    gate: _DeferredScalarPhaseGate | _DeferredControlledPhaseGate,
    phase_names: Callable[[], Mapping[Parameter, str]] | None,
    indices: tuple[Parameter | None, ...],
) -> dict[str, Any]:
    """Record the exact multiplier and the expression evaluated before scaling."""
    argument = gate.params[0]
    angle: float | ParameterExpression | None
    if isinstance(argument, ParameterExpression) and argument.parameters:
        angle = (
            None
            if phase_names is None
            else _scoped_qasm_expression(argument, phase_names, indices)
        )
    else:
        angle = _control_gate_angle(argument)
    if angle is None:
        raise ValueError("cannot record the inputs of a deferred phase")

    class NormalizeAngle(ast.NodeTransformer):
        def visit_BinOp(self, node: ast.BinOp) -> ast.BinOp:
            self.generic_visit(node)
            # Qiskit versions can swap commutative operands in their
            # printers. Preserve the evaluation grouping and all other order.
            if isinstance(node.op, ast.Add | ast.Mult) and (
                ast.unparse(node.right) < ast.unparse(node.left)
            ):
                node.right, node.left = node.left, node.right
            return node

    expression = ast.parse(
        _qasm_phase_with_arithmetic(
            _qasm_phase_text(angle, wire=True), gate.operations
        ),
        mode="eval",
    )
    record: dict[str, Any] = {
        "scale": hex(gate.scale),
        "angle": ast.unparse(NormalizeAngle().visit(expression)),
    }
    if gate.phase_binding == "deferred-quotient":
        record["evaluation"] = "binary64-division"
    elif gate.phase_binding == "deferred-product":
        record["evaluation"] = "binary64-multiplication"
    elif gate.phase_binding == "deferred-chain":
        record["evaluation"] = "binary64-chain"
        record["operation_count"] = len(gate.operations)
    return record


def _deferred_controlled_phase_record(
    gate: _DeferredControlledPhaseGate,
    phase_names: Callable[[], Mapping[Parameter, str]] | None = None,
    indices: tuple[Parameter | None, ...] = (),
) -> dict[str, Any]:
    return {
        "width": gate.num_qubits,
        "control_state": hex(gate.ctrl_state),
        **_deferred_phase_record(gate, phase_names, indices),
    }


def _control_compound_duration(duration: expr.Expr) -> dict[str, Any] | None:
    """Record both evaluations of a portable constant duration expression."""
    from quport.schedule import _constant_duration_value

    pending = [duration]
    while pending:
        operand = pending.pop()
        if isinstance(operand, expr.Binary):
            pending.extend((operand.left, operand.right))
        elif isinstance(operand, expr.Cast | expr.Unary):
            if (
                isinstance(operand, expr.Cast)
                and operand.implicit
                and not isinstance(operand.type, _QASM_TIMING_CAST_TYPES)
            ):
                return None
            pending.append(operand.operand)
    try:
        value = _constant_duration_value(duration)
        if value is None:
            return None
        exact, rounded, unit = value
        if unit not in {"dt", "s"} or exact < 0 or rounded is None:
            return None
        binary = Fraction(rounded)
    except (ArithmeticError, ValueError, RecursionError):
        return None
    return {
        "unit": unit,
        "exact": [hex(exact.numerator), hex(exact.denominator)],
        "rounded": [hex(binary.numerator), hex(binary.denominator)],
    }


def _control_duration(
    duration: Any, unit: str, *, written: object = None
) -> dict[str, Any] | None:
    """Record a portable literal or compound duration."""
    # Historical nonzero literals can match the earlier rounding rule. A
    # zero literal never proves the timing of a positive picosecond operand.
    legacy_picoseconds = (
        isinstance(written, Mapping)
        and written.get("unit") == "ns"
        and "value" in written
        and written["value"] != 0
    )
    duration, unit = _qasm_duration_parts(
        duration, unit, legacy_picoseconds=legacy_picoseconds
    )
    if duration is None:
        return None
    if isinstance(duration, expr.Expr):
        record = _control_compound_duration(duration) if duration.const else None
    else:
        # Qiskit versions and OpenQASM parsers can represent the same integral
        # duration as either an integer or a float.
        if isinstance(duration, (float, np.floating)) and duration.is_integer():
            duration = int(duration)
        record = {"value": duration, "unit": unit}
    if (
        record is not None
        and isinstance(written, Mapping)
        and isinstance(written_unit := written.get("unit"), str)
        and (wide := _wide_si_duration(written.get("value"), written_unit)) is not None
        and _control_duration(wide, "expr") == record
    ):
        # Older manifests recorded the integer directly. Match its exact
        # duration after the OpenQASM loader reconstructs it as an expression.
        return {"value": written["value"], "unit": written_unit}
    return record


def _control_record(
    operation: object,
    positions: Mapping[Clbit, int],
    indices: tuple[expr.Var, ...] = (),
    *,
    local_scopes: tuple[tuple[expr.Var, ...], ...] = (),
    include_structure: bool = True,
    wires: list[tuple[int, int]] | None = None,
    classical_args: list[int] | None = None,
    classical_slots: Mapping[int, int] | None = None,
    classical_accesses_only: bool = False,
    classical_effects_only: bool = False,
    phase_aware: bool = True,
    record_body_gates: bool = True,
    written_control: Mapping[str, Any] | None = None,
    trim_padding: bool = False,
    phase_names: Callable[[], Mapping[Parameter, str]] | None = None,
    phase_indices: tuple[Parameter | None, ...] = (),
    loop_index_bounds: Mapping[Parameter, int | None] | None = None,
    phase_upgrades: _VerifiedPhaseUpgrades | None = None,
    phase_path: tuple[int, ...] = (),
    live_stage_names: Mapping[Parameter, str] | None = None,
    live_unitaries: dict[tuple[int, ...], Mapping[str, Any]] | None = None,
    unitary_path: tuple[int, ...] = (),
) -> dict[str, Any] | None:
    """Describe control selectors without treating a body drawing as code."""
    from qiskit.qasm3.exceptions import QASM3ExporterError

    if isinstance(operation, BreakLoopOp | ContinueLoopOp):
        if not include_structure:
            return None
        exit_record: dict[str, Any] = {"operation": operation.name}
        if wires is not None:
            exit_record["qubits"] = sorted(wires)
        return exit_record
    if not isinstance(operation, ControlFlowOp):
        if isinstance(operation, Store):
            return {
                "operation": "store",
                "lvalue": _classical_expression_record(
                    operation.lvalue, positions, indices, local_scopes
                ),
                "rvalue": _classical_expression_record(
                    operation.rvalue, positions, indices, local_scopes
                ),
            }
        if classical_effects_only:
            return (
                {
                    "operation": (
                        "measure"
                        if isinstance(operation, Measure)
                        else getattr(operation, "name", type(operation).__name__)
                    ),
                    "clbits": classical_args,
                }
                if classical_args
                else None
            )
        leaf: dict[str, Any] = {}
        if wires:
            leaf["qubits"] = wires
        if classical_args:
            leaf["clbits"] = classical_args
        if (
            isinstance(operation, _DeferredControlledPhaseGate)
            and phase_names is not None
        ):
            leaf["deferred_controlled_phase"] = _deferred_controlled_phase_record(
                operation, phase_names, phase_indices
            )
        if (
            include_structure
            and wires
            and (written_control is None or "operation" in written_control)
        ):
            # OpenQASM uses the builtin statement even when the instruction
            # has a different display name in the source circuit.
            match operation:
                case Barrier():
                    leaf["operation"] = "barrier"
                case Measure():
                    leaf["operation"] = "measure"
                case Reset():
                    leaf["operation"] = "reset"
        if (
            isinstance(operation, Delay)
            and wires
            and (written_control is None or "delay_duration" in written_control)
            and (
                timing := _control_duration(
                    operation.duration,
                    operation.unit,
                    written=(
                        None
                        if written_control is None
                        else written_control["delay_duration"]
                    ),
                )
            )
            is not None
        ):
            leaf["delay_duration"] = timing
        return leaf or None
    control: dict[str, Any] = {"operation": operation.name} if include_structure else {}
    if wires is not None:
        # Each pair binds a source physical qubit to its operand slot in the
        # manifest. A scope only declares which wires it uses; the instructions
        # in its body supply the operand order that matters to execution.
        control["qubits"] = sorted(wires)
    if classical_accesses_only:
        if classical_slots:
            # Keep the original root binding independently of whether the
            # importer still includes an idle operand in its formal arguments.
            control["clbits"] = sorted(classical_slots.items())
    elif classical_args and not classical_effects_only:
        control["clbits"] = (
            sorted((bit, classical_slots[bit]) for bit in classical_args)
            if classical_slots is not None
            else sorted(classical_args)
        )
    loop_gate_index: Parameter | None = None
    if isinstance(operation, IfElseOp | WhileLoopOp):
        control["condition"] = _classical_condition_record(
            operation.condition, positions, indices, local_scopes
        )
    elif isinstance(operation, SwitchCaseOp):
        control["target"] = _classical_expression_record(
            expr.lift(operation.target), positions, indices, local_scopes
        )
        control["cases"] = [
            [None if value is CASE_DEFAULT else int(value) for value in labels]
            for labels, _ in operation.cases_specifier()
        ]
    elif (
        isinstance(operation, BoxOp)
        and include_structure
        and not classical_effects_only
        and (written_control is None or "box_duration" in written_control)
    ):
        timing = _control_duration(
            operation.duration,
            operation.unit,
            written=(
                None if written_control is None else written_control["box_duration"]
            ),
        )
        if operation.duration is None or timing is not None:
            control["box_duration"] = timing
    elif isinstance(operation, ForLoopOp):
        values, index, body = operation.params
        loop_gate_index = index if isinstance(index, Parameter) else None
        phase_indices = (*phase_indices, loop_gate_index)
        if (
            loop_gate_index is not None
            and phase_names is not None
            and record_body_gates
        ):
            loop_index_bounds = {
                **(loop_index_bounds or {}),
                loop_gate_index: _loop_index_bound(values),
            }
        if isinstance(index, expr.Var):
            control["loop_index"] = _loop_index_record(index)
            indices = (*indices, index)
        elif include_structure:
            control["loop_index"] = _legacy_loop_index_record(
                index,
                body,
                values=values,
                declared=(
                    written_control.get("loop_index")
                    if written_control is not None
                    else ...
                ),
            )
        if include_structure or isinstance(index, expr.Var):
            control["index_set"] = _loop_values(values)

    nested = []
    body_gates = []
    phase_segments: list[dict[str, Any]] = []
    deferred_phases: list[dict[str, Any]] = []
    blocks = operation.blocks
    reachable = None
    if classical_effects_only:
        if _is_inactive_control(operation):
            return None
        if type(operation) in (IfElseOp, SwitchCaseOp):
            reachable = {id(block) for block in _reachable_control_blocks(operation)}
    exact_phases = phase_aware and (
        written_control is None or written_control.get("phase_encoding") == 2
    )
    record_deferred = (
        phase_aware
        and phase_names is not None
        and (written_control is None or "deferred_phases" in written_control)
    )
    scalar_terms = _qasm_scalar_terms if record_deferred else _qasm_scalar_phase_terms
    padding = _qasm3_padding_offsets(blocks) if trim_padding else set()
    written_children: dict[tuple[int, int], Mapping[str, Any]] = {}
    written_gates: dict[tuple[int, int], Mapping[str, Any]] = {}
    if written_control is not None:
        entries = written_control.get("nested")
        if isinstance(entries, list | tuple):
            for entry in entries:
                if (
                    isinstance(entry, Mapping)
                    and type(entry.get("block")) is int
                    and type(entry.get("instruction")) is int
                    and isinstance(entry.get("control"), Mapping)
                ):
                    written_children[entry["block"], entry["instruction"]] = entry[
                        "control"
                    ]
        gates = written_control.get("body_gates")
        if isinstance(gates, list | tuple):
            for entry in gates:
                if (
                    isinstance(entry, Mapping)
                    and type(entry.get("block")) is int
                    and type(entry.get("instruction")) is int
                ):
                    written_gates[entry["block"], entry["instruction"]] = entry
    last_written_first = max(
        (offset for block, offset in written_children if block == 0), default=-1
    )
    for block_index, block in enumerate(blocks):
        if reachable is not None and id(block) not in reachable:
            continue
        block_vars = (
            tuple(block.iter_declared_vars()) if block.num_declared_vars else ()
        )
        block_scopes = (*local_scopes, block_vars) if local_scopes or block_vars else ()
        classical_positions = (
            range(block.num_clbits) if classical_args is None else classical_args
        )
        block_positions = dict(zip(block.clbits, classical_positions, strict=True))
        block_wires = (
            None if wires is None else dict(zip(block.qubits, wires, strict=True))
        )
        entry_phase: float | str = 0.0
        residuals: list[float] = []
        after_exits: list[list[float | str]] = []
        entry_terms: list[float | ParameterExpression] = []
        exit_terms: list[list[float | ParameterExpression]] = []
        phase_bindings: list[list[tuple[ParameterExpression, _PhaseBinding]]] = [[]]
        if phase_aware:
            entry_phase = _sum_control_phase(
                entry_phase, _control_phase_value(block.global_phase), residuals
            )
            if exact_phases:
                entry_terms.append(block.global_phase)
                if isinstance(block.global_phase, ParameterExpression) and isinstance(
                    _control_phase_value(block.global_phase), str
                ):
                    phase_bindings[0].append((block.global_phase, "header"))
        offset = 0
        items = _scope_until_loop_exit(block) if classical_effects_only else block.data
        for raw_offset, instruction in enumerate(items):
            if phase_aware and _is_qasm_scalar_gate(instruction.operation):
                try:
                    addends = tuple(scalar_terms(instruction.operation))
                except QASM3ExporterError:
                    # Splitting also accepts live gates that cannot be saved.
                    pass
                else:
                    # Loading can fold these statements into the scope phase.
                    # Keep subsequent statement offsets independent of that.
                    for addend in addends:
                        if isinstance(addend, _DeferredScalarPhaseGate):
                            assert phase_names is not None
                            deferred_phases.append(
                                {
                                    "block": block_index,
                                    "interval": len(after_exits),
                                    **_deferred_phase_record(
                                        addend, phase_names, phase_indices
                                    ),
                                }
                            )
                            continue
                        term, binding = addend
                        angle = _control_phase_value(term)
                        if exact_phases and isinstance(angle, str):
                            assert isinstance(term, ParameterExpression)
                            phase_bindings[-1].append((term, binding))
                        if after_exits:
                            # Ordered phases still have separate instructions
                            # after loading. Preserve their signed magnitudes.
                            if angle != 0.0:
                                after_exits[-1].append(angle)
                                if exact_phases:
                                    exit_terms[-1].append(term)
                        else:
                            if exact_phases:
                                entry_terms.append(term)
                            entry_phase = _sum_control_phase(
                                entry_phase,
                                angle,
                                residuals,
                            )
                    continue
            written_child = written_children.get((block_index, offset))
            if (
                block_index == 0
                and offset > last_written_first
                and raw_offset in padding
            ):
                offset += 1
                continue
            instruction_qubits: Sequence[Qubit] = instruction.qubits
            if (
                not instruction_qubits
                and isinstance(instruction.operation, Barrier)
                and (not trim_padding or written_child is not None)
            ):
                # OpenQASM spells a bare barrier with every wire in its
                # scope. Older manifests only omitted the original bare form.
                instruction_qubits = block.qubits
            child_path = (
                (*phase_path, block_index, raw_offset)
                if phase_upgrades is not None
                else ()
            )
            unitary_child = (
                (*unitary_path, block_index, offset)
                if live_unitaries is not None
                else ()
            )
            child = _control_record(
                instruction.operation,
                block_positions,
                indices,
                local_scopes=block_scopes,
                include_structure=include_structure,
                written_control=written_child,
                trim_padding=trim_padding,
                classical_accesses_only=classical_accesses_only,
                classical_effects_only=classical_effects_only,
                phase_aware=phase_aware,
                record_body_gates=record_body_gates,
                phase_names=phase_names,
                phase_indices=phase_indices,
                loop_index_bounds=loop_index_bounds,
                phase_upgrades=phase_upgrades,
                phase_path=child_path,
                live_stage_names=live_stage_names,
                live_unitaries=live_unitaries,
                unitary_path=unitary_child,
                classical_args=(
                    None
                    if classical_args is None
                    else [block_positions[bit] for bit in instruction.clbits]
                ),
                wires=(
                    None
                    if block_wires is None
                    else [block_wires[qubit] for qubit in instruction_qubits]
                ),
            )
            if child is not None:
                nested.append(
                    {"block": block_index, "instruction": offset, "control": child}
                )
            elif classical_effects_only:
                continue
            if record_body_gates:
                written_gate = (
                    None
                    if written_control is None
                    else written_gates.get((block_index, offset), {})
                )
                gate = (
                    _live_staged_control_gate(instruction.operation, live_stage_names)
                    if live_stage_names
                    else None
                )
                if gate is None:
                    unitary_claim = (
                        live_unitaries.get(unitary_child)
                        if live_unitaries is not None
                        else None
                    )
                    gate = _control_body_gate(
                        instruction.operation,
                        phase_names,
                        phase_indices,
                        unitary_claim if unitary_claim is not None else written_gate,
                        instruction=instruction,
                        loop_index=loop_gate_index,
                        loop_index_bounds=loop_index_bounds,
                    )
                    if unitary_claim is not None and gate is not None:
                        assert live_unitaries is not None
                        del live_unitaries[unitary_child]
                if gate is not None:
                    record = {"block": block_index, "instruction": offset, **gate}
                    body_gates.append(record)
                    if (
                        phase_upgrades is not None
                        and record == written_gate
                        and "definition_sha256" in gate
                        and isinstance(name := gate.get("gate"), str)
                        and (state := _two_wire_phase_state(name)) is not None
                        and (
                            upgrade := _restore_two_wire_phase_precision(
                                instruction.operation, state, phase_indices
                            )
                        )
                        is not None
                    ):
                        phase_upgrades[child_path] = upgrade
            if phase_aware and _may_exit_control_scope(instruction.operation):
                after_exits.append([])
                if exact_phases:
                    exit_terms.append([])
                    phase_bindings.append([])
            offset += 1
        if phase_aware:
            declared = _written_phase_segment(written_control, block_index)
            raw_entry = None
            record_raw_entry_absence = False
            if exact_phases:
                numeric = [
                    value
                    for term in entry_terms
                    if isinstance(value := _control_phase_value(term), float)
                ]
                if all(map(math.isfinite, numeric)):
                    total = sum(map(Fraction, numeric), Fraction())
                    principal, corrections = split_numeric_phase(total)
                    if not isinstance(entry_phase, str):
                        entry_phase = principal
                        residuals = list(corrections)
                    needs_raw = (
                        abs(total) >= math.tau
                        or any(abs(term) >= math.tau for term in numeric)
                        or (
                            total < 0
                            and Fraction(principal) + sum(map(Fraction, corrections))
                            != total
                        )
                    )
                    if declared is not None:
                        if "raw_entry" not in declared:
                            needs_raw = False
                        elif declared["raw_entry"] is not None:
                            needs_raw = True
                    record_raw_entry_absence = (
                        declared is None or "raw_entry" in declared
                    )
                    if needs_raw:
                        raw_entry = [total.numerator, total.denominator]
            if declared is not None:
                # Symbolic entries without coefficient records also predate
                # the numeric corrections emitted by the newer QASM importer.
                symbolic_fallback = (
                    entry_phase == "symbolic"
                    and declared.get("entry") == "symbolic"
                    and not any(
                        isinstance(expressions := declared.get(field), Mapping)
                        and "0" in expressions
                        for field in _PHASE_EXPRESSION_FIELDS
                    )
                )
                if not exact_phases or symbolic_fallback:
                    rounded = _rounded_qasm_phase_entry(block, declared)
                    if rounded is not None:
                        entry_phase = rounded.entry
                        residuals = list(rounded.residuals)
                    elif not exact_phases:
                        residuals = _legacy_phase_residuals(
                            entry_phase, residuals, declared
                        )
            segment: dict[str, Any] = {
                "entry": entry_phase,
                "entry_residuals": residuals,
                "after_exits": after_exits,
            }
            if raw_entry is not None or record_raw_entry_absence:
                segment["raw_entry"] = raw_entry
            if exact_phases and phase_names is not None:
                _record_phase_expressions(
                    segment,
                    (entry_terms, *exit_terms),
                    phase_names,
                    phase_indices,
                    declared,
                    block,
                )
                _record_phase_bindings(
                    segment,
                    phase_bindings,
                    (entry_terms, *exit_terms),
                    phase_names,
                    phase_indices,
                    declared,
                    block,
                )
            phase_segments.append(segment)
    if (
        classical_effects_only
        and not nested
        and isinstance(operation, (BoxOp, ForLoopOp))
    ):
        return None
    if nested:
        control["nested"] = nested
    if record_body_gates:
        control["body_gates"] = body_gates
    if phase_aware:
        control["phase_segments"] = phase_segments
        if exact_phases:
            control["phase_encoding"] = 2
    if record_deferred:
        control["deferred_phases"] = sorted(
            deferred_phases, key=_phase_binding_term_key
        )
    return control or None


def _control_phase_value(angle: float | ParameterExpression) -> float | str:
    """Identify constant phases, including symbolic dummy references to zero."""
    try:
        return float(angle)
    except TypeError:
        return "symbolic"


def _written_phase_segment(
    control: Mapping[str, Any] | None, block: int
) -> Mapping[str, Any] | None:
    if control is None:
        return None
    segments = control.get("phase_segments")
    if isinstance(segments, (list, tuple)) and block < len(segments):
        segment = segments[block]
        if isinstance(segment, Mapping):
            return segment
    return None


def _legacy_phase_residuals(
    phase: float | str, residuals: list[float], written: Mapping[str, Any]
) -> list[float]:
    """Recognize corrections hidden in an older manifest's rounded entry phase."""
    recorded = written.get("entry_residuals")
    if (
        not isinstance(phase, float)
        or not math.isfinite(phase)
        or phase == 0.0
        or phase != written.get("entry")
        or not isinstance(recorded, (list, tuple))
        or not all(isinstance(term, float) for term in recorded)
        or len(recorded) >= len(residuals)
    ):
        return residuals
    position = 0
    extra = Fraction()
    for term in residuals:
        if position < len(recorded) and term == recorded[position]:
            position += 1
        else:
            extra += Fraction(term)
    if position == len(recorded) and float(Fraction(phase) + extra) == phase:
        return list(recorded)
    return residuals


_PhaseEntryTerm: TypeAlias = float | tuple[str, tuple[tuple[str, str], ...]]


@dataclass(frozen=True)
class _RoundedQasmPhaseEntry:
    terms: tuple[_PhaseEntryTerm, ...]
    entry: float | str
    residuals: tuple[float, ...]


@dataclass(frozen=True)
class _QasmPhaseDivisorSource:
    coefficients: _PhasePolynomial | None
    parameters: Mapping[str, Parameter]
    binding: _PhaseBinding | None = None

    @property
    def divisors(self) -> frozenset[_PhaseDenominator] | None:
        # A zero coefficient can still carry a constraint from the source.
        if self.coefficients is None:
            return None
        return frozenset(
            factors.denominator for factors in self.coefficients if factors.denominator
        )


@dataclass(frozen=True)
class _QasmPhaseDivisorInterval:
    terms: tuple[_PhaseEntryTerm, ...]
    sources: tuple[_QasmPhaseDivisorSource, ...]


def _phase_term_fingerprint(
    terms: Iterable[float | ParameterExpression],
) -> tuple[_PhaseEntryTerm, ...] | None:
    fingerprint: list[_PhaseEntryTerm] = []
    for term in terms:
        value = _control_phase_value(term)
        if isinstance(value, float) and math.isfinite(value):
            fingerprint.append(value)
        elif isinstance(term, ParameterExpression):
            parameters = tuple(
                sorted(
                    (parameter.name, parameter.uuid.hex)
                    for parameter in term.parameters
                )
            )
            fingerprint.append((_qasm_phase_text(term), parameters))
        else:
            return None
    return tuple(fingerprint)


def _qasm_phase_divisor_source(
    expression: ast.expr | None,
    parameters: Mapping[str, Parameter],
    binding: _PhaseBinding | None = None,
) -> _QasmPhaseDivisorSource:
    """Capture denominator constraints from before Qiskit simplifies phases."""
    try:
        coefficients = (
            None
            if expression is None
            else _qasm_phase_coefficients(expression, allow_reciprocals=True)
        )
    except (ArithmeticError, RecursionError, TypeError, ValueError):
        coefficients = None
    return _QasmPhaseDivisorSource(coefficients, parameters, binding)


def _remember_qasm_phase_divisor_sources(
    circuit: QuantumCircuit, markers: Mapping[str, tuple[_QasmPhaseDivisorSource, ...]]
) -> bool:
    """Attach each marked source to its imported scalar phase interval."""
    from qiskit.qasm3.exceptions import QASM3ExporterError

    intervals: list[list[float | ParameterExpression]] = [[circuit.global_phase]]
    sources: list[list[_QasmPhaseDivisorSource]] = [[]]
    offsets = []
    replacements = []
    for offset, item in enumerate(circuit.data):
        operation = item.operation
        if (
            type(operation) is GlobalPhaseGate
            and operation.label is not None
            and operation.label in markers
        ):
            sources[-1].extend(markers[operation.label])
            offsets.append(offset)
            continue
        if _is_qasm_scalar_gate(operation):
            try:
                terms = tuple(_qasm_scalar_phases(operation))
            except QASM3ExporterError:
                pass
            else:
                intervals[-1].extend(
                    term
                    for term in terms
                    if len(intervals) == 1 or _control_phase_value(term) != 0.0
                )
                continue
        if isinstance(operation, ControlFlowOp):
            blocks = operation.blocks
            changed = [
                _remember_qasm_phase_divisor_sources(block, markers) for block in blocks
            ]
            if any(changed):
                # Reinsert the control operation so Qiskit's native circuit
                # data also reflects the removal from its child blocks.
                updated = operation.replace_blocks(blocks)
                updated.label = operation.label
                replacements.append((offset, item.replace(operation=updated)))
        if _may_exit_control_scope(operation):
            intervals.append([])
            sources.append([])
    for offset, instruction in replacements:
        circuit.data[offset] = instruction
    for offset in reversed(offsets):
        del circuit.data[offset]
    if offsets:
        circuit._quport_qasm_divisor_sources = {
            index: _QasmPhaseDivisorInterval(fingerprint, tuple(evidence))
            for index, (terms, evidence) in enumerate(
                zip(intervals, sources, strict=True)
            )
            if evidence and (fingerprint := _phase_term_fingerprint(terms)) is not None
        }
    return bool(offsets or replacements)


def _qasm_phase_divisors_match(
    evidence: _QasmPhaseDivisorInterval,
    coefficients: _PhasePolynomial,
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
) -> bool:
    actual = {factors.denominator for factors in coefficients if factors.denominator}
    for source in evidence.sources:
        divisors = source.divisors
        if divisors is None:
            return False
        for denominator in divisors:
            normalized = _scoped_phase_divisor(
                denominator, source.parameters, phase_names, indices
            )
            if normalized is None or not _phase_divisor_covered(normalized[0], actual):
                return False
    return True


def _scoped_phase_monomial(
    names: _PhaseMonomial,
    parameters: Mapping[str, Parameter],
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
) -> _PhaseMonomial | None:
    labels = []
    for name in names:
        label = _phase_parameter_label(parameters[name], phase_names, indices)
        if label is None:
            return None
        labels.append(label)
    return tuple(sorted(labels))


def _scoped_phase_divisor(
    denominator: _PhaseDenominator,
    parameters: Mapping[str, Parameter],
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
) -> tuple[_PhaseDenominator, Fraction] | None:
    if not denominator:
        return (), Fraction(1)
    divisor = {}
    for names, numerator, scale in denominator:
        symbols = _scoped_phase_monomial(names, parameters, phase_names, indices)
        if symbols is None:
            return None
        divisor[_PhaseFactors(symbols)] = Fraction(numerator, scale)
    # Scoped labels can change which coefficient normalizes a divisor.
    return _normalize_phase_divisor(divisor)


def _phase_divisor_polynomial(denominator: _PhaseDenominator) -> _PhasePolynomial:
    return (
        {
            _PhaseFactors(names): Fraction(numerator, scale)
            for names, numerator, scale in denominator
        }
        if denominator
        else {_CONSTANT_PHASE_FACTORS: Fraction(1)}
    )


def _phase_polynomial_divides(
    divisor: _PhasePolynomial, dividend: _PhasePolynomial
) -> bool:
    """Prove exact polynomial division using a bounded graded monomial order."""

    def leading_term(polynomial: _PhasePolynomial) -> _PhaseFactors:
        return max(
            polynomial, key=lambda factors: (len(factors.symbols), factors.symbols)
        )

    leading = leading_term(divisor)
    divisor_powers = Counter(leading.symbols)
    remaining = {factors: value for factors, value in dividend.items() if value}
    for _ in range(_MAX_PHASE_POLYNOMIAL_TERMS):
        if not remaining:
            return True
        term = leading_term(remaining)
        powers = Counter(term.symbols)
        if not divisor_powers <= powers:
            return False
        quotient = tuple((powers - divisor_powers).elements())
        coefficient = remaining[term] / divisor[leading]
        for factors, value in divisor.items():
            shifted = _PhaseFactors(tuple(sorted(factors.symbols + quotient)))
            updated = remaining.get(shifted, Fraction()) - coefficient * value
            if updated:
                remaining[shifted] = updated
            else:
                remaining.pop(shifted, None)
        if len(remaining) > _MAX_PHASE_POLYNOMIAL_TERMS:
            return False
    return not remaining


def _phase_divisor_covered(
    denominator: _PhaseDenominator, actual: set[_PhaseDenominator]
) -> bool:
    """Prove that a source divisor can only vanish at an existing pole."""
    if denominator in actual:
        return True
    source = _phase_divisor_polynomial(denominator)
    names = {symbol for term, _, _ in denominator for symbol in term}
    product = {_CONSTANT_PHASE_FACTORS: Fraction(1)}
    for support in sorted(actual):
        if not any(symbol in names for term, _, _ in support for symbol in term):
            continue
        factor = _phase_divisor_polynomial(support)
        if _phase_polynomial_divides(source, factor):
            return True
        combined = _multiply_phase_coefficients(product, factor)
        if combined is not None:
            product = combined
    # Divisibility into a power proves zero-set inclusion while allowing
    # the same pole to occur with different multiplicities.
    candidate = product
    for _ in range(max(len(term) for term, _, _ in denominator)):
        if _phase_polynomial_divides(source, candidate):
            return True
        expanded = _multiply_phase_coefficients(candidate, product)
        if expanded is None or expanded == candidate:
            break
        candidate = expanded
    return False


def _qasm_source_phase_coefficients(
    evidence: _QasmPhaseDivisorInterval,
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
    *,
    wrap_constant: bool = True,
) -> _PhasePolynomial | None:
    coefficients: _PhasePolynomial = {}
    for source in evidence.sources:
        if source.coefficients is None:
            return None
        for factors, value in source.coefficients.items():
            symbols = _scoped_phase_monomial(
                factors.symbols, source.parameters, phase_names, indices
            )
            divisor = _scoped_phase_divisor(
                factors.denominator, source.parameters, phase_names, indices
            )
            if symbols is None or divisor is None:
                return None
            denominator, scale = divisor
            scoped = _PhaseFactors(symbols, denominator)
            coefficients[scoped] = coefficients.get(scoped, Fraction()) + value / scale
        if len(coefficients) > _MAX_PHASE_POLYNOMIAL_TERMS:
            return None
    if wrap_constant and _CONSTANT_PHASE_FACTORS in coefficients:
        coefficients[_CONSTANT_PHASE_FACTORS] %= Fraction(math.tau)
    return {factors: value for factors, value in coefficients.items() if value}


def _qasm_rational_equivalent(
    source: _PhasePolynomial, loaded: _PhasePolynomial
) -> bool:
    """Compare rational values by clearing denominators without removing poles."""
    source_divisors = {factors.denominator for factors in source if factors.denominator}
    loaded_divisors = {factors.denominator for factors in loaded if factors.denominator}
    if not (
        all(
            _phase_divisor_covered(divisor, source_divisors)
            for divisor in loaded_divisors
        )
        and all(
            _phase_divisor_covered(divisor, loaded_divisors)
            for divisor in source_divisors
        )
    ):
        return False
    all_divisors = {
        divisor: _phase_divisor_polynomial(divisor)
        for divisor in sorted(source_divisors | loaded_divisors)
    }
    difference: _PhasePolynomial = {}
    for factors in sorted(source.keys() | loaded.keys()):
        coefficient = source.get(factors, Fraction()) - loaded.get(factors, Fraction())
        if not coefficient:
            continue
        numerator = {_PhaseFactors(factors.symbols): coefficient}
        for divisor, polynomial in all_divisors.items():
            if divisor != factors.denominator:
                product = _multiply_phase_coefficients(numerator, polynomial)
                if product is None:
                    return False
                numerator = product
        for term, value in numerator.items():
            difference[term] = difference.get(term, Fraction()) + value
        if len(difference) > _MAX_PHASE_POLYNOMIAL_TERMS:
            return False
    return not any(difference.values())


def _qasm_rational_record(
    coefficients: _PhasePolynomial,
) -> _PhaseCoefficientRecord:
    return [
        (factors.symbols, factors.denominator, value.numerator, value.denominator)
        for factors, value in sorted(coefficients.items())
    ]


def _matching_qasm_source_rational_record(
    evidence: _QasmPhaseDivisorInterval,
    coefficients: _PhasePolynomial,
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
    declared: object,
    *,
    wrap_constant: bool = True,
) -> list[tuple[_PhaseMonomial, _PhaseDenominator, int, int]] | None:
    source = _qasm_source_phase_coefficients(
        evidence, phase_names, indices, wrap_constant=wrap_constant
    )
    if source is None:
        return None
    # The source evidence can omit separate numeric or polynomial statements.
    # Try their loaded coefficients along with the original quotient terms.
    mixed = {factors: value for factors, value in source.items() if factors.denominator}
    mixed.update(
        (factors, value)
        for factors, value in coefficients.items()
        if not factors.denominator
    )
    written = _json_safe_value(declared)
    for candidate in (source, mixed):
        record = _qasm_rational_record(candidate)
        if _json_safe_value(record) == written and _qasm_rational_equivalent(
            candidate, coefficients
        ):
            return record
    return None


def _qasm_phase_entry(circuit: QuantumCircuit) -> _RoundedQasmPhaseEntry | None:
    """Read the phase entry and fingerprint its current terms for replay."""
    from qiskit.qasm3.exceptions import QASM3ExporterError

    terms = [circuit.global_phase]
    for item in circuit.data:
        operation = item.operation
        if _may_exit_control_scope(operation):
            break
        if _is_qasm_scalar_gate(operation):
            try:
                terms.extend(_qasm_scalar_phases(operation))
            except QASM3ExporterError:
                return None
    fingerprint = _phase_term_fingerprint(terms)
    if fingerprint is None:
        return None
    entry: float | str = 0.0
    residuals: list[float] = []
    for term in terms:
        entry = _sum_control_phase(entry, _control_phase_value(term), residuals)
    return _RoundedQasmPhaseEntry(fingerprint, entry, tuple(residuals))


def _remember_rounded_qasm_phases(
    circuit: QuantumCircuit, rounded: QuantumCircuit
) -> None:
    """Attach old phase entries from the same OpenQASM statements to each block."""
    branches = [
        item.operation
        for item in circuit.data
        if isinstance(item.operation, ControlFlowOp)
    ]
    old_branches = [
        item.operation
        for item in rounded.data
        if isinstance(item.operation, ControlFlowOp)
    ]
    if [(op.name, len(op.blocks)) for op in branches] != [
        (op.name, len(op.blocks)) for op in old_branches
    ]:
        return
    for operation, old_operation in zip(branches, old_branches):
        for body, old_body in zip(operation.blocks, old_operation.blocks):
            current = _qasm_phase_entry(body)
            previous = _qasm_phase_entry(old_body)
            if (
                current is not None
                and previous is not None
                and (current.entry, current.residuals)
                != (previous.entry, previous.residuals)
            ):
                # Keep this on the in-memory block. It is not circuit metadata
                # supplied by a manifest or persisted alongside the QASM.
                body._quport_rounded_qasm_phase = _RoundedQasmPhaseEntry(
                    current.terms, previous.entry, previous.residuals
                )
            _remember_rounded_qasm_phases(body, old_body)


def _rounded_qasm_phase_entry(
    body: QuantumCircuit, declared: Mapping[str, Any]
) -> _RoundedQasmPhaseEntry | None:
    phase = getattr(body, "_quport_rounded_qasm_phase", None)
    recorded = declared.get("entry_residuals")
    if (
        isinstance(phase, _RoundedQasmPhaseEntry)
        and phase.entry == declared.get("entry")
        and isinstance(recorded, (list, tuple))
        and phase.residuals == tuple(recorded)
    ):
        current = _qasm_phase_entry(body)
        if current is not None and phase.terms == current.terms:
            return phase
    return None


def _record_phase_expressions(
    segment: dict[str, Any],
    intervals: Sequence[Sequence[float | ParameterExpression]],
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
    declared: Mapping[str, Any] | None,
    block: QuantumCircuit,
) -> None:
    expressions: dict[str, list[list[str | int]]] = {}
    polynomials: dict[str, list[tuple[_PhaseMonomial, int, int]]] = {}
    rationals: dict[str, list[tuple[_PhaseMonomial, _PhaseDenominator, int, int]]] = {}
    wanted: set[str] = set()
    written_rationals: Mapping[str, Any] = {}
    divisor_sources: Mapping[int, _QasmPhaseDivisorInterval] = getattr(
        block, "_quport_qasm_divisor_sources", {}
    )
    if declared is not None:
        for field in _PHASE_EXPRESSION_FIELDS:
            items = declared.get(field)
            if isinstance(items, Mapping):
                wanted.update(items)
                if field == _RATIONAL_PHASE_FIELD:
                    written_rationals = items
    for interval, terms in enumerate(intervals):
        key = str(interval)
        if declared is not None and key not in wanted:
            continue
        coefficients = _symbolic_phase_coefficients(
            terms,
            phase_names,
            indices,
            portable=declared is None,
            allow_reciprocals=declared is None or key in written_rationals,
        )
        if coefficients is None:
            continue
        evidence = divisor_sources.get(interval) if declared is not None else None
        if evidence is not None and evidence.terms != _phase_term_fingerprint(terms):
            evidence = None
        if evidence is not None and not _qasm_phase_divisors_match(
            evidence, coefficients, phase_names, indices
        ):
            continue
        if any(factors.denominator for factors in coefficients):
            record = _qasm_rational_record(coefficients)
            if (
                evidence is not None
                and key in written_rationals
                and _json_safe_value(record) != _json_safe_value(written_rationals[key])
            ):
                # Importers can cancel repeated factors without changing a
                # phase's values or the parameter bindings where it is defined.
                source_record = _matching_qasm_source_rational_record(
                    evidence, coefficients, phase_names, indices, written_rationals[key]
                )
                if source_record is not None:
                    record = source_record
            rationals[key] = record
        elif any(factors.degree > 1 for factors in coefficients):
            polynomials[key] = [
                (factors.symbols, value.numerator, value.denominator)
                for factors, value in sorted(coefficients.items())
            ]
        else:
            # Retain the affine manifest representation for readable older bundles.
            expressions[key] = [
                [
                    factors.symbols[0] if factors.symbols else "",
                    value.numerator,
                    value.denominator,
                ]
                for factors, value in sorted(coefficients.items())
            ]
    if expressions:
        segment[_AFFINE_PHASE_FIELD] = expressions
    if polynomials:
        segment[_POLYNOMIAL_PHASE_FIELD] = polynomials
    if rationals:
        segment[_RATIONAL_PHASE_FIELD] = rationals


def _record_phase_bindings(
    segment: dict[str, Any],
    intervals: Sequence[Sequence[tuple[ParameterExpression, _PhaseBinding]]],
    phase_terms: Sequence[Sequence[float | ParameterExpression]],
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
    declared: Mapping[str, Any] | None,
    block: QuantumCircuit,
) -> None:
    written = None if declared is None else declared.get("symbolic_bindings")
    if declared is not None and not isinstance(written, Mapping):
        return
    sources: Mapping[int, _QasmPhaseDivisorInterval] = getattr(
        block, "_quport_qasm_divisor_sources", {}
    )
    records = {}
    for index, bindings in enumerate(intervals):
        key = str(index)
        roles: dict[_PhaseBinding, list[ParameterExpression]] = {}
        for term, binding in bindings:
            roles.setdefault(binding, []).append(term)
        if not roles:
            continue
        recorded = {} if written is None else written.get(key, {})
        evidence = sources.get(index)
        if evidence is not None and evidence.terms != _phase_term_fingerprint(
            phase_terms[index]
        ):
            evidence = None
        bound: dict[_PhaseBinding, list[object]] = {}
        for binding, terms in roles.items():
            original = recorded.get(binding) if isinstance(recorded, Mapping) else None
            original_parts = original if isinstance(original, (list, tuple)) else ()
            original_terms = (
                original_parts[1] if len(original_parts) in (2, 3) else None
            )
            scoped_evidence = None
            if evidence is not None:
                scoped_evidence = replace(
                    evidence,
                    sources=tuple(
                        source
                        for source in evidence.sources
                        if source.binding == binding
                    ),
                )
            if original is None or original_terms is not None:
                coefficients = _symbolic_phase_coefficients(
                    terms,
                    phase_names,
                    indices,
                    portable=declared is None,
                    allow_reciprocals=True,
                    wrap_constant=False,
                )
            else:
                coefficients = None
            record = (
                None if coefficients is None else _qasm_rational_record(coefficients)
            )
            if (
                scoped_evidence is not None
                and coefficients is not None
                and original_terms is not None
                and _json_safe_value(record) != _json_safe_value(original_terms)
            ):
                compatible = _matching_qasm_source_rational_record(
                    scoped_evidence,
                    coefficients,
                    phase_names,
                    indices,
                    original_terms,
                    wrap_constant=False,
                )
                if compatible is not None:
                    record = compatible
            bound[binding] = [len(terms), record]
            if (declared is None and len(terms) > 1) or len(original_parts) == 3:
                bound[binding].append(
                    _phase_binding_term_records(
                        terms,
                        phase_names,
                        indices,
                        portable=declared is None,
                        written=original_parts[2] if len(original_parts) == 3 else None,
                        evidence=scoped_evidence,
                    )
                )
        records[key] = bound
    segment["symbolic_bindings"] = records


def _phase_binding_term_key(record: object) -> str:
    return json.dumps(_json_safe_value(record), sort_keys=True, allow_nan=False)


def _phase_binding_term_records(
    terms: Sequence[ParameterExpression],
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
    *,
    portable: bool,
    written: object,
    evidence: _QasmPhaseDivisorInterval | None,
) -> Sequence[object] | None:
    """Describe separate binds without constraining the order of scalar factors."""
    coefficients = [
        _symbolic_phase_coefficients(
            (term,),
            phase_names,
            indices,
            portable=portable,
            allow_reciprocals=True,
            wrap_constant=False,
        )
        for term in terms
    ]
    records = [
        None if term is None else _qasm_rational_record(term) for term in coefficients
    ]
    if not isinstance(written, (list, tuple)) or len(written) != len(terms):
        return sorted(records, key=_phase_binding_term_key)

    if evidence is not None and all(term is not None for term in written):
        # Individual proofs can retain poles that would disappear from the
        # interval's sum when opposite terms cancel.
        divisors: _PhasePolynomial = {}
        for term in coefficients:
            if term is None:
                break
            divisors.update(term)
        else:
            if not _qasm_phase_divisors_match(evidence, divisors, phase_names, indices):
                return None

    wanted = Counter(
        _phase_binding_term_key(term) for term in written if term is not None
    )
    unmatched = []
    for record, term in zip(records, coefficients, strict=True):
        key = _phase_binding_term_key(record)
        if wanted[key]:
            wanted[key] -= 1
        elif term is not None:
            unmatched.append(term)
    missing = list(wanted.elements())
    if not missing:
        return written
    if evidence is None or len(unmatched) > _MAX_PHASE_POLYNOMIAL_TERMS:
        return None

    # Qiskit can cancel a repeated factor when parsing a term. Compare its
    # original QASM expression to that term only, with the same poles.
    original: dict[str, _PhasePolynomial] = {}
    required = set(missing)
    for source in evidence.sources:
        coefficients_from_qasm = _qasm_source_phase_coefficients(
            replace(evidence, sources=(source,)),
            phase_names,
            indices,
            wrap_constant=False,
        )
        if coefficients_from_qasm is not None:
            key = _phase_binding_term_key(_qasm_rational_record(coefficients_from_qasm))
            if key in required:
                original[key] = coefficients_from_qasm
    for key in missing:
        if key not in original:
            return None
        for index, term in enumerate(unmatched):
            if _qasm_rational_equivalent(original[key], term):
                unmatched.pop(index)
                break
        else:
            return None
    return written


def _qasm_phase_coefficients(
    node: ast.expr, *, allow_reciprocals: bool
) -> _PhasePolynomial | None:
    if isinstance(node, ast.Name):
        return {_PhaseFactors((node.id,)): Fraction(1)}
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return {_CONSTANT_PHASE_FACTORS: Fraction(node.value)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _qasm_phase_coefficients(
            node.operand, allow_reciprocals=allow_reciprocals
        )
        if operand is None or isinstance(node.op, ast.UAdd):
            return operand
        return {name: -value for name, value in operand.items()}
    if not isinstance(node, ast.BinOp):
        return None
    left = _qasm_phase_coefficients(node.left, allow_reciprocals=allow_reciprocals)
    if left is None:
        return None
    if isinstance(node.op, ast.Pow):
        return _power_phase_coefficients(left, node.right, allow_reciprocals)
    right = _qasm_phase_coefficients(node.right, allow_reciprocals=allow_reciprocals)
    if right is None:
        return None
    if isinstance(node.op, (ast.Add, ast.Sub)):
        sign = -1 if isinstance(node.op, ast.Sub) else 1
        result = {
            name: left.get(name, Fraction()) + sign * right.get(name, Fraction())
            for name in left.keys() | right.keys()
        }
        if len(result) <= _MAX_PHASE_POLYNOMIAL_TERMS or all(
            factors.degree <= 1 and not factors.denominator for factors in result
        ):
            return result
    if isinstance(node.op, ast.Mult):
        return _multiply_phase_coefficients(left, right)
    if isinstance(node.op, ast.Div):
        scalar = right.get(_CONSTANT_PHASE_FACTORS)
        if right.keys() <= {_CONSTANT_PHASE_FACTORS} and scalar:
            return {factors: value / scalar for factors, value in left.items()}
        if allow_reciprocals:
            reciprocal = _reciprocal_phase_coefficients(right)
            if reciprocal is not None:
                return _multiply_phase_coefficients(left, reciprocal)
    return None


def _multiply_phase_coefficients(
    left: _PhasePolynomial, right: _PhasePolynomial
) -> _PhasePolynomial | None:
    if left.keys() <= {_CONSTANT_PHASE_FACTORS}:
        left, right = right, left
    if right.keys() <= {_CONSTANT_PHASE_FACTORS}:
        scalar = right.get(_CONSTANT_PHASE_FACTORS, Fraction())
        return {factors: scalar * value for factors, value in left.items()}
    if (
        len(left) * len(right) > _MAX_PHASE_POLYNOMIAL_TERMS
        or max(factors.degree for factors in left)
        + max(factors.degree for factors in right)
        > _MAX_PHASE_POLYNOMIAL_DEGREE
    ):
        return None
    products: _PhasePolynomial = {}
    for first, left_value in left.items():
        for second, right_value in right.items():
            denominator = first.denominator or second.denominator
            coefficient = left_value * right_value
            if first.denominator and second.denominator:
                # The importer may rewrite consecutive divisions into one.
                # Expand the product while keeping it apart from the numerator.
                divisor = _multiply_phase_coefficients(
                    {
                        _PhaseFactors(names): Fraction(numerator, divisor_denominator)
                        for names, numerator, divisor_denominator in first.denominator
                    },
                    {
                        _PhaseFactors(names): Fraction(numerator, divisor_denominator)
                        for names, numerator, divisor_denominator in second.denominator
                    },
                )
                if divisor is None:
                    return None
                normalized = _normalize_phase_divisor(divisor)
                if normalized is None:
                    return None
                denominator, scale = normalized
                coefficient /= scale
            factors = _PhaseFactors(
                tuple(sorted(first.symbols + second.symbols)), denominator
            )
            products[factors] = products.get(factors, Fraction()) + coefficient
    return products


def _normalize_phase_divisor(
    divisor: _PhasePolynomial,
) -> tuple[_PhaseDenominator, Fraction] | None:
    # A divisor containing another quotient needs its own domain analysis.
    if any(factors.denominator for factors in divisor):
        return None
    terms = sorted(
        (factors.symbols, value) for factors, value in divisor.items() if value
    )
    if not terms or len(terms) > _MAX_PHASE_POLYNOMIAL_TERMS:
        return None
    first, scalar = terms[0]
    if len(terms) == 1 and not first:
        return (), scalar
    scaled_terms = [(names, value / scalar) for names, value in terms]
    normalized = tuple(
        (names, value.numerator, value.denominator) for names, value in scaled_terms
    )
    return normalized, scalar


def _reciprocal_phase_coefficients(
    divisor: _PhasePolynomial,
) -> _PhasePolynomial | None:
    normalized = _normalize_phase_divisor(divisor)
    if normalized is None:
        return None
    denominator, scalar = normalized
    return {_PhaseFactors(denominator=denominator): 1 / scalar}


def _power_phase_coefficients(
    base: _PhasePolynomial, exponent: ast.expr, allow_reciprocals: bool
) -> _PhasePolynomial | None:
    negative = isinstance(exponent, ast.UnaryOp) and isinstance(exponent.op, ast.USub)
    if isinstance(exponent, ast.UnaryOp) and isinstance(
        exponent.op, (ast.UAdd, ast.USub)
    ):
        exponent = exponent.operand
    if (
        not isinstance(exponent, ast.Constant)
        or type(exponent.value) is not int
        or not 1 <= exponent.value <= _MAX_PHASE_POLYNOMIAL_DEGREE
        or (negative and not allow_reciprocals)
    ):
        return None
    result = base
    for _ in range(exponent.value - 1):
        product = _multiply_phase_coefficients(result, base)
        if product is None:
            return None
        result = product
    return _reciprocal_phase_coefficients(result) if negative else result


def _phase_parameter_label(
    parameter: Parameter,
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
) -> str | None:
    for depth, index in enumerate(reversed(indices)):
        if index == parameter:
            return f"loop_{depth}"
    name = phase_names().get(parameter)
    if name is None or not name.isascii():
        # Legacy exporters can keep a name another Qiskit version will escape.
        return None
    return "input_" + name.encode("utf-8", errors="surrogatepass").hex()


def _scoped_qasm_expression(
    expression: ParameterExpression,
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
) -> ParameterExpression | None:
    bindings: dict[Parameter, Parameter] = {}
    for parameter in expression.parameters:
        label = _phase_parameter_label(parameter, phase_names, indices)
        if label is None:
            return None
        bindings[parameter] = Parameter(label, uuid=parameter.uuid)
    return expression.subs(bindings)


def _control_affine_angle(
    angle: ParameterExpression,
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
    *,
    portable: bool,
    loop_scale: float | None = None,
) -> dict[str, Any] | None:
    """Record affine angles whose coefficients survive gate export exactly."""
    try:
        scoped = _scoped_qasm_expression(angle, phase_names, indices)
        if scoped is None:
            return None
        if loop_scale is not None and loop_scale.is_integer() and indices:
            (parameter,) = angle.parameters
            if parameter in indices:
                label = _phase_parameter_label(parameter, phase_names, indices)
                assert label is not None
                # A shortened decimal can be displayed as an inexact integer.
                # Verify the real literal used by the lexical gate writer.
                source = _qasm_gate_argument_text(
                    scoped, wire=True, loop_indices=(parameter,)
                )
                emitted_scale = _literal_parameter_scale(
                    ast.parse(source, mode="eval").body, label
                )
                if isinstance(emitted_scale, float) and emitted_scale == loop_scale:
                    return {"affine": [(label, int(loop_scale), 1)]}
        exact = ast.parse(_qasm_phase_text(scoped), mode="eval").body
        coefficients = _qasm_phase_coefficients(exact, allow_reciprocals=False)
        if coefficients is None or any(
            factors.degree > 1 or Fraction(float(value)) != value
            for factors, value in coefficients.items()
        ):
            return None
        terms = {factors: value for factors, value in coefficients.items() if value}
        if portable:
            # Standard gate calls use Qiskit's ordinary expression printer.
            # Its division and power syntax can have different import rules.
            emitted = ast.parse(_qasm_gate_argument_text(scoped), mode="eval").body
            if any(isinstance(node, ast.Div | ast.Pow) for node in ast.walk(emitted)):
                return None
            written = _qasm_phase_coefficients(emitted, allow_reciprocals=False)
            if written is None or terms != {
                factors: value for factors, value in written.items() if value
            }:
                return None
    except (
        ArithmeticError,
        KeyError,
        RecursionError,
        SyntaxError,
        TypeError,
        ValueError,
    ):
        return None
    return {
        "affine": [
            (
                factors.symbols[0] if factors.symbols else "",
                value.numerator,
                value.denominator,
            )
            for factors, value in sorted(terms.items())
        ]
    }


def _symbolic_phase_coefficients(
    terms: Sequence[float | ParameterExpression],
    phase_names: Callable[[], Mapping[Parameter, str]],
    indices: tuple[Parameter | None, ...],
    *,
    portable: bool,
    allow_reciprocals: bool,
    wrap_constant: bool = True,
) -> _PhasePolynomial | None:
    """Record portable phase coefficients over scoped QASM parameters."""
    if not any(isinstance(_control_phase_value(term), str) for term in terms):
        return None
    tau_exact = Fraction(math.tau)
    coefficients: _PhasePolynomial = {}
    try:
        for term in terms:
            parts: _PhasePolynomial
            numeric = _control_phase_value(term)
            if isinstance(numeric, float):
                value = Fraction(numeric)
                wrapped = value % tau_exact
                if (
                    portable
                    and Fraction(float(wrapped)) != wrapped
                    and numeric % math.tau != math.tau
                ):
                    # Folding a separate numeric term into a symbolic phase can
                    # round during Qiskit's unsigned normalization.
                    return None
                parts = {_CONSTANT_PHASE_FACTORS: value}
            else:
                assert isinstance(term, ParameterExpression)
                rebound = _scoped_qasm_expression(term, phase_names, indices)
                if rebound is None:
                    return None
                exact = _qasm_phase_text(rebound)
                expression = ast.parse(exact, mode="eval")
                parsed = _qasm_phase_coefficients(
                    expression.body, allow_reciprocals=allow_reciprocals
                )
                if parsed is None:
                    return None
                if (
                    portable
                    and (emitted := _qasm_phase_text(rebound, wire=True)) != exact
                ):
                    expression = ast.parse(emitted, mode="eval")
                    emitted_parts = _qasm_phase_coefficients(
                        expression.body, allow_reciprocals=allow_reciprocals
                    )
                    if emitted_parts is None:
                        return None
                    # The exporter can leave zero terms for parameters that
                    # canceled. They do not constrain the domain unless they
                    # carry a denominator.
                    for record in (parsed, emitted_parts):
                        for factors, value in tuple(record.items()):
                            if not value and not factors.denominator:
                                del record[factors]
                    if emitted_parts != parsed:
                        # Without a symbolic quotient an inexact rational
                        # must be rounded to a real literal in the file.
                        return None
                if (
                    portable
                    and any(
                        isinstance(node, ast.Constant) and isinstance(node.value, float)
                        for node in ast.walk(expression)
                    )
                    and (
                        any(factors.denominator for factors in parsed)
                        or any(
                            Fraction(float(value)) != value for value in parsed.values()
                        )
                    )
                ):
                    # Qiskit releases can differ on when they distribute a
                    # floating coefficient through a symbolic quotient.
                    return None
                parts = parsed
            for factors, value in parts.items():
                before = coefficients.get(factors, Fraction())
                combined = before + value
                if (
                    portable
                    and before
                    and value
                    and Fraction(float(combined)) != combined
                ):
                    # The importer may group these terms into a rounded coefficient.
                    return None
                coefficients[factors] = combined
            if len(coefficients) > _MAX_PHASE_POLYNOMIAL_TERMS and any(
                factors.degree > 1 or factors.denominator for factors in coefficients
            ):
                return None
    except (
        ArithmeticError,
        KeyError,
        RecursionError,
        SyntaxError,
        TypeError,
        ValueError,
    ):
        return None
    if wrap_constant and _CONSTANT_PHASE_FACTORS in coefficients:
        coefficients[_CONSTANT_PHASE_FACTORS] %= tau_exact
    nonzero = {factors: value for factors, value in coefficients.items() if value}
    # Qiskit may erase canceled symbolic terms while summing an entry phase.
    # Use placement-only metadata when a divisor would disappear with them.
    divisors = {factors.denominator for factors in coefficients if factors.denominator}
    if divisors != {factors.denominator for factors in nonzero if factors.denominator}:
        return None
    return nonzero


def _sum_control_phase(
    phase: float | str, addend: float | str, residuals: list[float]
) -> float | str:
    """Match OpenQASM's numeric phase accumulation, with symbolic presence."""
    if isinstance(addend, str):
        return "symbolic"
    wrapped = addend % math.tau
    if wrapped == math.tau:
        # The importer retains this term because unsigned wrapping loses it.
        residuals.append(addend)
        return phase
    return phase if isinstance(phase, str) else (phase + wrapped) % math.tau


def _reject_unscoped_loop_exits(circuit: QuantumCircuit) -> None:
    """Require a loop around every break or continue in an executable circuit."""
    pending = [circuit]
    while pending:
        for instruction in pending.pop().data:
            operation = instruction.operation
            if isinstance(operation, BreakLoopOp | ContinueLoopOp):
                raise ValueError(f"{operation.name} must appear inside a loop")
            if isinstance(operation, ControlFlowOp) and not isinstance(
                operation, ForLoopOp | WhileLoopOp
            ):
                pending.extend(operation.blocks)


def _has_typed_loop(operation: object) -> bool:
    return _typed_loop_index(operation) is not None or (
        isinstance(operation, ControlFlowOp)
        and any(
            _has_typed_loop(instruction.operation)
            for block in operation.blocks
            for instruction in block.data
        )
    )


def _has_store(
    operation: object, *, executed_only: bool = False, reachable_only: bool = False
) -> bool:
    """Find authored stores or the stores that can participate in replay queues.

    The authored validation mode omits empty for loops and ordinary terminal
    leaves. The replay mode follows provable branch selection and exits.
    """
    if isinstance(operation, Store):
        return True
    if not isinstance(operation, ControlFlowOp):
        return False
    if reachable_only and _is_inactive_control(operation):
        return False
    if isinstance(operation, ForLoopOp) and executed_only and not operation.params[0]:
        return False
    blocks = (
        _reachable_control_blocks(operation) if reachable_only else operation.blocks
    )
    for block in blocks:
        if reachable_only:
            items: Iterable[CircuitInstruction] = _scope_until_loop_exit(block)
        elif executed_only and isinstance(operation, ForLoopOp | WhileLoopOp):
            items = _without_dead_loop_leaves(block)
        else:
            items = block.data
        if any(
            _has_store(
                instruction.operation,
                executed_only=executed_only,
                reachable_only=reachable_only,
            )
            for instruction in items
        ):
            return True
    return False


def _qasm_clbit_declarations(circuit: QuantumCircuit) -> dict[Clbit, int]:
    """Number classical bits in the manifest's canonical declaration order."""
    registered = [bit for register in circuit.cregs for bit in register]
    registered_set = set(registered)
    if len(registered) != len(registered_set):
        # The backing declaration numbers every wire before defining aliases.
        return {bit: position for position, bit in enumerate(circuit.clbits)}
    loose = [bit for bit in circuit.clbits if bit not in registered_set]
    return {bit: position for position, bit in enumerate(loose + registered)}


def _declared_classical_accesses(
    instruction: CircuitInstruction, declarations: Mapping[Clbit, int]
) -> list[int]:
    try:
        return sorted(
            declarations[bit]
            for bit in _classical_accesses(instruction, include_idle=False)
        )
    except KeyError as exc:
        raise ValueError("remote control accesses an undeclared classical bit") from exc


def _rebind_qasm_clbits(
    circuit: QuantumCircuit, mapped: QuantumCircuit
) -> QuantumCircuit:
    """Recover classical bit identities from the writer's declaration order."""
    if _has_overlapping_cregs(circuit) or _has_overlapping_cregs(mapped):

        def layout(program: QuantumCircuit) -> tuple[tuple[int, ...], ...]:
            return tuple(
                tuple(program.find_bit(bit).index for bit in register)
                for register in program.cregs
            )

        if circuit.num_clbits != mapped.num_clbits or layout(circuit) != layout(mapped):
            raise ValueError("a per-QPU program has different classical alias wires")
        rebound = _new_local_circuit(mapped, circuit.num_qubits)
        _inline_scope(
            rebound,
            circuit,
            rebound.qubits,
            rebound.clbits,
            registers=dict(zip(circuit.cregs, mapped.cregs, strict=True)),
            rebind_classical_blocks=True,
        )
        return rebound

    local_loose = [bit for bit in circuit.clbits if not circuit.find_bit(bit).registers]
    mapped_loose = [bit for bit in mapped.clbits if not mapped.find_bit(bit).registers]
    local_registered = set(circuit.clbits) - set(local_loose)
    mapped_registered = set(mapped.clbits) - set(mapped_loose)
    if len(local_loose) != len(mapped_loose):
        raise ValueError(
            "a per-QPU program uses classical bits the mapped circuit does not have"
        )

    # Loose bits keep their relative order. Registers keep their own order
    # even if an OpenQASM keyword or standard gate forces them to be renamed.
    targets = dict(zip(local_loose, mapped_loose))
    if local_registered != mapped_registered:
        local_sizes = tuple(map(len, circuit.cregs))
        mapped_sizes = tuple(map(len, mapped.cregs))
        if local_sizes != mapped_sizes:
            raise ValueError(
                "a per-QPU program uses classical bits the mapped circuit does not have"
            )
        for local_register, mapped_register in zip(circuit.cregs, mapped.cregs):
            targets.update(zip(local_register, mapped_register))

    rebound = _new_local_circuit(mapped, circuit.num_qubits)
    _inline_definition(
        rebound,
        circuit,
        rebound.qubits,
        [targets.get(bit, bit) for bit in circuit.clbits],
    )
    return rebound


class _InlineVariableMapper(VariableMapper):
    """Allocate caller-safe names for aliases made during inlining."""

    def __init__(self, circuit: QuantumCircuit, bit_map: Mapping[Clbit, Clbit]) -> None:
        super().__init__(circuit.cregs, bit_map)
        self.circuit = circuit

    def _map_register(self, theirs: ClassicalRegister) -> ClassicalRegister:
        mapped: ClassicalRegister | None = self.register_map.get(theirs.name)
        if mapped is not None:
            return mapped
        mapped_bits = [self.bit_map[bit] for bit in theirs]
        for existing in self.target_cregs:
            if list(existing) == mapped_bits:
                mapped = existing
                break
        else:
            mapped = ClassicalRegister(bits=mapped_bits)
            claimed = {
                register.name for register in (*self.circuit.qregs, *self.circuit.cregs)
            }
            if mapped.name in claimed:
                name = _fresh_register_name(mapped.name, claimed)
                mapped = ClassicalRegister(bits=mapped_bits, name=name)
            self.circuit.add_register(mapped)
        self.register_map[theirs.name] = mapped
        return mapped


def _inline_definition(
    out: QuantumCircuit,
    definition: QuantumCircuit,
    qubits: list[Any],
    clbits: list[Any],
) -> None:
    """Append a circuit, remapping resources only in its outer scope."""
    # The caller-aware alias allocator handles both conditions and Stores.
    # Native compose also drops labels from Delay operations.
    if not any(
        isinstance(item.operation, (ControlFlowOp, Store))
        or (isinstance(item.operation, Delay) and item.operation.label is not None)
        for item in definition.data
    ) and not any(out.has_identifier(item) for item in definition.iter_captures()):
        out.compose(definition, qubits=qubits, clbits=clbits, inplace=True)
        return
    _inline_scope(out, definition, qubits, clbits)


def _inline_scope(
    out: QuantumCircuit,
    definition: QuantumCircuit,
    qubits: list[Any],
    clbits: list[Any],
    *,
    registers: Mapping[ClassicalRegister, ClassicalRegister] | None = None,
    rebind_classical_blocks: bool = False,
) -> None:
    # Qiskit's compose maps classical conditions recursively but leaves the
    # nested circuits' own bit lists intact. Usually each child circuit keeps
    # its scope. Saved aliases must also rebind those child bit lists so
    # register-valued operands retain the resources of the merged program.
    qargs = dict(zip(definition.qubits, qubits, strict=True))
    cargs = dict(zip(definition.clbits, clbits, strict=True))
    mapper = _InlineVariableMapper(out, cargs)
    if registers is not None:
        mapper.register_map.update(
            {original.name: alias for original, alias in registers.items()}
        )
    for var in definition.iter_input_vars():
        out.add_input(var)
    for identifier in definition.iter_captures():
        # A custom instruction can close over an existing caller identifier.
        # Reuse the same object and let Qiskit reject conflicting identities.
        if not out.has_identifier(identifier):
            out.add_capture(identifier)
    for var in definition.iter_declared_vars():
        out.add_uninitialized_var(var)
    for stretch in definition.iter_declared_stretches():
        out.add_stretch(stretch)
    if rebind_classical_blocks:
        phase = definition.global_phase
        out.global_phase = phase
        if out.global_phase != phase:
            out.global_phase = 0
            out.append(GlobalPhaseGate(phase), [])
    else:
        out.global_phase += definition.global_phase

    for item in definition.data:
        operation = item.operation
        if rebind_classical_blocks and isinstance(operation, ControlFlowOp):
            assert registers is not None
            blocks = [
                _rebind_classical_alias_block(
                    block, [cargs[bit] for bit in item.clbits], registers
                )
                for block in operation.blocks
            ]
            updated = operation.replace_blocks(blocks)
            updated.label = operation.label
            if isinstance(operation, ForLoopOp):
                _carry_unused_uint_loop_declaration(operation, updated)
            operation = updated
        if isinstance(operation, (IfElseOp, WhileLoopOp)):
            operation = operation.copy()
            operation.condition = mapper.map_condition(operation.condition)
        elif isinstance(operation, SwitchCaseOp):
            operation = operation.copy()
            operation.target = mapper.map_target(operation.target)
        elif isinstance(operation, Store):
            operation = Store(
                mapper.map_expr(operation.lvalue), mapper.map_expr(operation.rvalue)
            )
        elif isinstance(operation, Delay) and operation.unit == "expr":
            operation = operation.copy()
            operation.duration = mapper.map_expr(operation.duration)
        out.append(
            operation, [qargs[q] for q in item.qubits], [cargs[c] for c in item.clbits]
        )


def _rebind_classical_alias_block(
    block: QuantumCircuit,
    clbits: list[Clbit],
    registers: Mapping[ClassicalRegister, ClassicalRegister],
) -> QuantumCircuit:
    rebound = QuantumCircuit(name=block.name, metadata=block.metadata)
    rebound.add_bits([*block.qubits, *clbits])
    rebound.add_register(*block.qregs)
    bit_map = dict(zip(block.clbits, clbits, strict=True))
    scoped_registers = dict(registers)
    for register in block.cregs:
        wires = tuple(bit_map[bit] for bit in register)
        mapped = registers.get(register)
        if mapped is None:
            mapped = ClassicalRegister(bits=list(wires), name=register.name)
        elif tuple(mapped) != wires:
            raise ValueError("a per-QPU block has different classical alias wires")
        rebound.add_register(mapped)
        scoped_registers[register] = mapped
    _inline_scope(
        rebound,
        block,
        rebound.qubits,
        clbits,
        registers=scoped_registers,
        rebind_classical_blocks=True,
    )
    return rebound


_QASM_PARAMETER_DECLARATION = re.compile(r"^input float(?:\[\d+\])? ([^;\s]+);$", re.M)
_QASM_GATE_NUMBER = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)


def _qasm_parameter_names(
    parameters: Sequence[Parameter], *, repair_inputs: bool = True
) -> dict[str, Parameter]:
    """Ask the OpenQASM exporter how it declares these parameters together."""
    from qiskit import qasm3

    template = QuantumCircuit(1)
    for parameter in parameters:
        template.rx(parameter, 0)
    template, originals = (
        _qasm_safe_inputs(template) if repair_inputs else (template, {})
    )
    names = _QASM_PARAMETER_DECLARATION.findall(qasm3.dumps(template))
    return {
        name: originals.get(parameter, parameter)
        for name, parameter in zip(names, template.parameters, strict=True)
    }


def _qasm_parameter_scopes(
    circuit: QuantumCircuit,
) -> tuple[list[Parameter], set[Parameter]]:
    """Find free inputs and lexical indices, including indices hidden by Qiskit."""
    used_as_inputs: set[Parameter] = set()
    loop_indices: set[Parameter] = set()
    pending: list[tuple[QuantumCircuit, frozenset[Parameter]]] = [
        (circuit, frozenset())
    ]
    while pending:
        body, scope = pending.pop()
        phase = body.global_phase
        if isinstance(phase, ParameterExpression):
            used_as_inputs.update(phase.parameters - scope)
        for instruction in body.data:
            operation = instruction.operation
            if isinstance(operation, ForLoopOp):
                index = operation.params[1]
                if isinstance(index, Parameter):
                    loop_indices.add(index)
                    pending.append((operation.blocks[0], scope | {index}))
                    continue
            if isinstance(operation, ControlFlowOp):
                pending.extend((block, scope) for block in operation.blocks)
            for value in operation.params:
                if isinstance(value, ParameterExpression):
                    used_as_inputs.update(value.parameters - scope)
    local_only = loop_indices - used_as_inputs
    free = [
        parameter for parameter in circuit.parameters if parameter not in local_only
    ]
    return free, loop_indices


def _qasm_free_parameters(circuit: QuantumCircuit) -> list[Parameter]:
    """Exclude loop-local indices that older Qiskit includes in parameters."""
    return _qasm_parameter_scopes(circuit)[0] if circuit.parameters else []


def _coordinated_qasm_input_claim(
    value: object, parameters: Sequence[Parameter] | None, *, allow_bound: bool = False
) -> dict[str, str]:
    if not isinstance(value, list) or not value:
        raise ValueError("invalid coordinated OpenQASM input provenance")
    claims: dict[str, str] = {}
    originals: set[str] = set()
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid coordinated OpenQASM input provenance")
        original, exported = pair
        if (
            not isinstance(original, str)
            or not isinstance(exported, str)
            or original in originals
            or exported in claims
            or not _qasm3_export_spelling(exported, _qasm3_input_stems(original))
        ):
            raise ValueError("invalid coordinated OpenQASM input provenance")
        originals.add(original)
        claims[exported] = original
    if parameters is None:
        return claims
    names = {parameter.name for parameter in parameters}
    if not names <= claims.keys() or (not allow_bound and names != claims.keys()):
        raise ValueError(
            "coordinated OpenQASM input provenance does not match the program inputs"
        )
    return {name: claims[name] for name in names}


def _attach_coordinated_qasm_inputs(
    circuit: QuantumCircuit, source: str
) -> QuantumCircuit:
    """Read QuPort's coordinated-input comment at the top of a QPU program."""
    header, _, rest = source.partition("\n")
    comment, _, rest = rest.partition("\n")
    if header.rstrip("\r") != "OPENQASM 3.0;" or not comment.startswith(
        _QASM_COORDINATED_INPUTS
    ):
        return circuit
    payload = comment.removeprefix(_QASM_COORDINATED_INPUTS)
    if not payload.startswith(" ") or rest.startswith(_QASM_COORDINATED_INPUTS):
        raise ValueError("invalid coordinated OpenQASM input provenance")
    try:
        value = json.loads(bytes.fromhex(payload).decode("ascii"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid coordinated OpenQASM input provenance") from exc
    _coordinated_qasm_input_claim(value, _qasm_free_parameters(circuit))
    circuit.metadata[_QASM_COORDINATED_INPUTS_KEY] = value
    return circuit


def _qasm_phase_input_names(circuit: QuantumCircuit) -> dict[Parameter, str]:
    safe, originals = _qasm_safe_inputs(circuit)
    exported = _qasm_export_view(safe)
    return {
        originals.get(parameter, parameter): name
        for name, parameter in _qasm_parameter_names(
            list(exported.parameters), repair_inputs=False
        ).items()
    }


def _gate_input_parameters(operation: object) -> set[Parameter]:
    if not isinstance(operation, Gate):
        return set()
    return {
        parameter
        for value in _remote_parameters(operation)
        if isinstance(value, ParameterExpression)
        for parameter in _rendered_gate_inputs(value)
    }


def _rendered_gate_inputs(value: ParameterExpression) -> set[Parameter]:
    if (
        len(value.parameters) > 1
        and (scoped := _scoped_gate_argument(value)) is not None
    ):
        spelling, inputs = scoped
        try:
            tree = ast.parse(spelling, mode="eval")
        except (SyntaxError, ValueError, RecursionError):
            pass
        else:
            used = {
                inputs[node.id]
                for node in ast.walk(tree)
                if isinstance(node, ast.Name) and node.id in inputs
            }
            if used:
                return used
    return set(value.parameters)


def _remote_qasm_input_aliases(
    operation: object, names: Callable[[], Mapping[Parameter, str]]
) -> dict[str, str] | None:
    parameters = _gate_input_parameters(operation)
    if not parameters:
        return None
    exported = names()
    if not parameters <= exported.keys():
        return None
    aliases = {parameter.name: exported[parameter] for parameter in parameters}
    return (
        aliases
        if any(source != emitted for source, emitted in aliases.items())
        else None
    )


def _manifest_qasm_input_aliases(value: object) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping) or not value:
        raise ValueError("remote operation input aliases must be a nonempty mapping")
    aliases: dict[str, str] = {}
    for source, exported in value.items():
        if not isinstance(source, str) or not isinstance(exported, str):
            raise ValueError("remote operation input aliases must name OpenQASM inputs")
        if not _qasm3_export_spelling(exported, _qasm3_input_stems(source)):
            raise ValueError(
                f"invalid OpenQASM input alias {exported!r} for {source!r}"
            )
        aliases[source] = exported
    if len(set(aliases.values())) != len(aliases):
        raise ValueError(
            "multiple remote operation inputs use the same OpenQASM input alias"
        )
    if all(source == exported for source, exported in aliases.items()):
        raise ValueError("remote operation input aliases record no renamed input")
    return dict(sorted(aliases.items()))


def _source_gate_arguments(
    operation: object,
    arguments: tuple[Any, ...],
    aliases: Mapping[str, str],
    phase_names: Callable[[], Mapping[Parameter, str]],
    *,
    allow_declared_unused: bool = False,
) -> tuple[tuple[Any, ...], dict[Parameter, str]]:
    used = {
        parameter.name: parameter for parameter in _gate_input_parameters(operation)
    }
    if allow_declared_unused and len(used) < len(aliases):
        # Older expressions could retain an alias for a canceled symbol. It
        # must still identify a declared input, and only active names bind.
        declared = {parameter.name: name for parameter, name in phase_names().items()}
        if used.keys() <= aliases.keys() and aliases.items() <= declared.items():
            aliases = {name: aliases[name] for name in used}
        elif used.keys() <= set(aliases.values()) <= declared.keys():
            aliases = {source: name for source, name in aliases.items() if name in used}
    if used.keys() == aliases.keys():
        exported = phase_names()
        if all(
            exported.get(parameter) == aliases[name] for name, parameter in used.items()
        ):
            return arguments, {parameter: name for name, parameter in used.items()}
    if used.keys() != set(aliases.values()):
        raise ValueError(
            "remote operation input aliases do not match the instruction's inputs"
        )

    names = {used[exported]: source for source, exported in aliases.items()}
    bindings = {
        parameter: Parameter(name)
        for parameter, name in names.items()
        if name != parameter.name
    }
    restored = []
    for value in arguments:
        if isinstance(value, Parameter):
            value = bindings.get(value, value)
        elif isinstance(value, ParameterExpression):
            value = value.subs(
                {p: bindings[p] for p in value.parameters & bindings.keys()}
            )
        restored.append(value)
    return tuple(restored), names


def _aliased_gate_parameter(value: object) -> object:
    """Compare a vector element by the input name OpenQASM preserves."""
    if isinstance(value, ParameterVectorElement):
        return {"type": "Parameter", "repr": value.name}
    if (
        isinstance(value, Mapping)
        and value.keys() == {"type", "repr"}
        and value["type"] == "ParameterVectorElement"
        and isinstance(value["repr"], str)
    ):
        return {"type": "Parameter", "repr": value["repr"]}
    return value


def _verified_qasm_input_bindings(
    imported: Sequence[Parameter],
    source_parameters: set[Parameter],
    source_names: Mapping[Parameter, str],
    coordinated_names: Mapping[Parameter, str],
    claim: Mapping[str, str],
) -> dict[Parameter, Parameter] | None:
    mismatch = "coordinated OpenQASM input provenance does not match the mapped source"
    if not source_parameters <= coordinated_names.keys():
        raise ValueError(mismatch)
    coordinated = {name: parameter for parameter, name in coordinated_names.items()}
    alternate = claim.keys() - coordinated.keys()
    if alternate:
        # Older Qiskit emitters keep Unicode letters which newer ones escape.
        # An exact alternative stem can prove the original input only when it
        # has one spelling owner across the whole mapped program.
        possible: dict[str, set[Parameter]] = {}
        differing_stems: set[str] = set()
        for parameter in coordinated_names:
            stems = _qasm3_input_stems(source_names.get(parameter, parameter.name))
            live_stems = _qasm3_input_stems(parameter.name)
            if len(stems) > 1 or len(live_stems) > 1:
                differing_stems.update((stems | live_stems) & alternate)
            for name in (stems | live_stems) & alternate:
                possible.setdefault(name, set()).add(parameter)
        for name in alternate:
            matches = possible.get(name, set())
            if name not in differing_stems or len(matches) != 1:
                raise ValueError(mismatch)
            coordinated[name] = next(iter(matches))
    bindings: dict[Parameter, Parameter] = {}
    targets: set[Parameter] = set()
    normalized = False
    for parameter in imported:
        target = coordinated[parameter.name]
        if (
            target in targets
            or target not in source_parameters
            or (parameter in source_parameters and parameter != target)
        ):
            raise ValueError(mismatch)
        targets.add(target)
        original = claim[parameter.name]
        if original not in (source_names.get(target, target.name), target.name):
            if target in source_names or target.name != parameter.name:
                raise ValueError(mismatch)
            # The mapped file already uses its exported names, and no remote
            # record recovers this original name. An alternative exact name
            # already agrees with that file; otherwise keep the legacy check.
            normalized |= parameter.name not in alternate
        if parameter != target:
            bindings[parameter] = target
    return None if normalized else bindings


def _assign_qasm_input_identities(
    circuit: QuantumCircuit, bindings: Mapping[Parameter, Parameter]
) -> QuantumCircuit:
    """Replace imported identities even when a phase uses same-named inputs."""
    if not bindings:
        return circuit
    names = {parameter.name for parameter in circuit.parameters}
    target_names = {parameter.name for parameter in bindings.values()}
    if names.isdisjoint(target_names):
        return _assign_parameters_copy(circuit, bindings)

    # Qiskit updates its parameter table as it substitutes each input in a
    # symbolic global phase. A later substitution can find the old identity
    # still registered under a source name. Rename to an unused namespace first.
    _, indices = _qasm_parameter_scopes(circuit)
    names.update(target_names)
    names.update(parameter.name for parameter in indices)
    prefix = "quport_rebind_"
    while any(name.startswith(prefix) for name in names):
        prefix = "_" + prefix
    temporary = {
        original: Parameter(f"{prefix}{index}")
        for index, original in enumerate(bindings)
    }
    updated = _assign_parameters_copy(circuit, temporary)
    updated.assign_parameters(
        {temporary[original]: target for original, target in bindings.items()},
        inplace=True,
    )
    return updated


def _rebind_local_qasm_inputs(
    circuit: QuantumCircuit, bindings: Mapping[Parameter, Parameter]
) -> QuantumCircuit:
    if not bindings:
        return circuit
    updated = _assign_qasm_input_identities(circuit, bindings)

    def preserve(before: QuantumCircuit, after: QuantumCircuit) -> QuantumCircuit:
        if len(before.data) != len(after.data):
            return after
        replacements: dict[int, CircuitInstruction] = {}
        for index, (old, new) in enumerate(zip(before.data, after.data, strict=True)):
            previous, current = old.operation, new.operation
            if isinstance(previous, ControlFlowOp) and type(current) is type(previous):
                blocks = current.blocks
                children = tuple(
                    preserve(old_block, new_block)
                    for old_block, new_block in zip(
                        previous.blocks, blocks, strict=True
                    )
                )
                if any(
                    old_block is not new_block
                    for old_block, new_block in zip(blocks, children, strict=True)
                ):
                    refreshed = current.replace_blocks(children)
                    refreshed.label = current.label
                    if isinstance(current, ForLoopOp) and isinstance(
                        refreshed, ForLoopOp
                    ):
                        _carry_unused_uint_loop_declaration(current, refreshed)
                    replacements[index] = new.replace(operation=refreshed)
                continue
            if (
                type(previous) is not Gate
                or type(current) is not Gate
                or not (inputs := _argument_parameters(previous)) & bindings.keys()
                or (staged := _verified_qasm_staged_gate(previous)) is None
                or getattr(current, "_quport_qasm_gate_template", None)
                is not staged.template
            ):
                continue
            active = {
                parameter: target
                for parameter, target in bindings.items()
                if parameter in inputs
            }
            if all(
                parameter.name == target.name for parameter, target in active.items()
            ):
                # A single UUID replacement on this verified gate avoids the
                # intermediate symbols needed for general circuit rebinding.
                # Legacy SDKs can change the rounded evaluation order when
                # those symbols are introduced inside the bound body.
                fragment = QuantumCircuit(previous.num_qubits)
                fragment.append(previous, fragment.qubits)
                try:
                    rebound = fragment.assign_parameters(active)
                except (ArithmeticError, CircuitError):
                    pass
                else:
                    candidate = rebound.data[0].operation
                    if type(candidate) is Gate and _argument_parameters(candidate) == {
                        active.get(parameter, parameter) for parameter in inputs
                    }:
                        current = candidate
            if _argument_parameters(current) != {
                active.get(parameter, parameter) for parameter in inputs
            }:
                continue
            signature = _rebound_qasm_gate_signature(current)
            if signature is None:
                continue
            template = staged.template
            previous_inputs = (
                template.rebound.inputs
                if template.rebound is not None
                else tuple((parameter, parameter) for parameter in inputs)
            )
            aliases = tuple(
                (original, bindings.get(parameter, parameter))
                for original, parameter in previous_inputs
            )
            # Preserve the verified export origin without replaying the
            # numeric stage on an alpha-renamed expression.
            current = current.copy()
            setattr(
                current,
                "_quport_qasm_gate_template",
                replace(
                    template,
                    bindings=staged.bindings,
                    rebound=_ReboundQasmGateStage(aliases, signature),
                ),
            )
            replacements[index] = new.replace(operation=current)
        if not replacements:
            return after
        rebuilt = after.copy_empty_like()
        if rebuilt.global_phase != after.global_phase:
            rebuilt.global_phase = 0
            rebuilt.append(GlobalPhaseGate(after.global_phase), [])
        for index, item in enumerate(after.data):
            rebuilt.append(replacements.get(index, item), copy=False)
        return rebuilt

    return preserve(circuit, updated)


def _rebind_qasm_parameters(
    circuit: QuantumCircuit,
    source: QuantumCircuit,
    source_names: Mapping[Parameter, str],
    coordinated_names: Mapping[Parameter, str],
    input_claim: Mapping[str, str] | None,
) -> QuantumCircuit:
    """Reconnect imported symbolic inputs to the corresponding source objects."""
    imported_parameters = _qasm_free_parameters(circuit)
    if not imported_parameters:
        return circuit
    free, source_indices = _qasm_parameter_scopes(source)
    source_parameters = set(free)
    if input_claim is not None:
        verified = _verified_qasm_input_bindings(
            imported_parameters,
            source_parameters,
            source_names,
            coordinated_names,
            input_claim,
        )
        if verified is not None:
            return _rebind_local_qasm_inputs(circuit, verified)
    candidates: list[dict[Parameter, Parameter]] = []
    partial: dict[Parameter, Parameter] | None = None
    if source_parameters <= coordinated_names.keys():
        coordinated = {
            coordinated_names[parameter]: parameter for parameter in source_parameters
        }
        imported_names = {parameter.name for parameter in imported_parameters}
        if imported_names <= coordinated.keys():
            bindings = {
                parameter: coordinated[parameter.name]
                for parameter in imported_parameters
                if parameter not in source_parameters
            }
            bound = {
                bindings.get(parameter, parameter) for parameter in imported_parameters
            }
            if len(bound) == len(imported_parameters):
                if imported_names == coordinated.keys():
                    candidates.append(bindings)
                else:
                    # Routing can remove names before either style of export.
                    # A subset can disprove a unique choice, but cannot prove one.
                    partial = bindings
    # Local programs were exported from the original names in their own
    # namespaces. A separately exported mapped file can have different suffixes.
    renamed = {
        parameter: Parameter(name)
        for parameter, name in source_names.items()
        if parameter in source_parameters and name != parameter.name
    }
    failure: ValueError | None = None
    for model in (renamed, {}) if renamed else ({},):
        try:
            candidates.append(
                _qasm_parameter_bindings(
                    imported_parameters,
                    source,
                    source_parameters,
                    source_indices,
                    model,
                )
            )
        except ValueError as exc:
            failure = failure or exc
    if not candidates:
        assert failure is not None
        raise failure
    bindings = candidates[0]
    if (partial is not None and partial != bindings) or any(
        candidate != bindings for candidate in candidates[1:]
    ):
        raise ValueError(
            "cannot uniquely identify local OpenQASM inputs across export scopes"
        )
    return _rebind_local_qasm_inputs(circuit, bindings)


def _qasm_parameter_bindings(
    imported_parameters: list[Parameter],
    source: QuantumCircuit,
    source_parameters: set[Parameter],
    source_indices: set[Parameter],
    renamed: Mapping[Parameter, Parameter],
) -> dict[Parameter, Parameter]:
    """Resolve one source naming model without changing the imported circuit."""
    identities = {original: mapped for mapped, original in renamed.items()}
    export_parameters = {
        renamed.get(parameter, parameter) for parameter in source_parameters
    }
    if renamed:
        projected_names = {
            renamed.get(parameter, parameter).name for parameter in source.parameters
        }
        if len(projected_names) != len(source.parameters):
            raise ValueError(
                "cannot uniquely identify local OpenQASM inputs from the source aliases"
            )
        source = _assign_qasm_input_identities(source, renamed)
        _, source_indices = _qasm_parameter_scopes(source)
    safe_inputs, aliases = _qasm_safe_inputs(source)
    export_view = _qasm_export_view(safe_inputs)
    parameter_lists = [(list(export_view.parameters), aliases)]
    if list(source.parameters) != parameter_lists[0][0]:
        parameter_lists.append((list(source.parameters), {}))
    # Old exporters reserved global names for bound indices before suppressing
    # their declarations. Recreate those slots when loading an older bundle
    # on a newer Qiskit, whose circuit parameter table omits lexical indices.
    historical = set(source.parameters) | source_indices
    if len(historical) > len(source.parameters) and len(
        {parameter.name for parameter in historical}
    ) == len(historical):
        parameter_lists.append((list(historical), {}))
    exported = [
        {
            name: identities.get(original, original)
            for name, parameter in _qasm_parameter_names(
                parameters, repair_inputs=False
            ).items()
            if (original := originals.get(parameter, parameter)) in export_parameters
        }
        for parameters, originals in parameter_lists
    ]
    imported_names = {parameter.name for parameter in imported_parameters}
    complete = [names for names in exported if imported_names == names.keys()]
    candidates: dict[str, set[Parameter]] = {name: set() for name in imported_names}
    for names in complete or exported:
        for name in candidates.keys() & names.keys():
            candidates[name].add(names[name])
    if not complete and any(
        name != renamed.get(parameter, parameter).name
        for names in exported
        for name, parameter in names.items()
    ):
        # Dropping an unused symbol can change later collision suffixes. With
        # a partial list, allow only names that identify one possible source.
        for parameter in source_parameters:
            original = renamed.get(parameter, parameter)
            single_names = {
                next(iter(_qasm_parameter_names([original], repair_inputs=repair)))
                for repair in (True, False)
            }
            for alone in single_names:
                stem = original.name if alone == f"{original.name}_0" else alone
                prefix = f"{stem}_"
                for name in candidates:
                    suffix = name.removeprefix(prefix)
                    if name == alone or (
                        name.startswith(prefix)
                        and suffix.isascii()
                        and suffix.isdecimal()
                    ):
                        candidates[name].add(parameter)
    bindings: dict[Parameter, Parameter] = {}
    for parameter in imported_parameters:
        if parameter in source_parameters:
            continue
        matches = candidates[parameter.name]
        if len(matches) != 1:
            raise ValueError(
                f"cannot uniquely identify the source parameter for {parameter.name!r}"
            )
        bindings[parameter] = next(iter(matches))
    restored = [bindings.get(parameter, parameter) for parameter in imported_parameters]
    if len(set(restored)) != len(restored):
        raise ValueError("multiple OpenQASM inputs identify the same source parameter")
    if bindings and not any(
        all(names.get(name.name) == parameter for name, parameter in bindings.items())
        for names in exported
    ):
        if not any(
            all(
                names.get(name.name) == renamed.get(parameter, parameter)
                for name, parameter in bindings.items()
            )
            for names in (
                _qasm_parameter_names(
                    [renamed.get(parameter, parameter) for parameter in restored],
                    repair_inputs=repair,
                )
                for repair in (True, False)
            )
        ):
            raise ValueError(
                "OpenQASM input names do not match their source parameters"
            )
    return bindings


def _manifest_parameter_text(params: Sequence[object]) -> str:
    """Show mismatched parameters even when NumPy cannot format an array."""
    shown = []
    for param in params:
        try:
            shown.append(repr(param))
        except OverflowError:
            if isinstance(param, np.ndarray):
                shown.append(
                    f"<{type(param).__name__} dtype={param.dtype} shape={param.shape}>"
                )
            else:
                shown.append(f"<{type(param).__name__}>")
    return "[" + ", ".join(shown) + "]"


def _written_gate_parameter(value: object) -> object:
    """Read an older manifest's closed parameter when its decimal is exact."""
    if (
        isinstance(value, Mapping)
        and value.keys() == {"type", "repr"}
        and value["type"] == "ParameterExpression"
        and isinstance(text := value["repr"], str)
        and _QASM_GATE_NUMBER.fullmatch(text)
    ):
        angle = float(text)
        if math.isfinite(angle):
            return angle
    return _closed_gate_parameter(value)


def _legacy_gate_parameter(value: object, expected: object) -> object:
    if isinstance(value, ParameterExpression):
        return _effective_gate_parameter(value)
    if isinstance(expected, int | float):
        return _written_gate_parameter(value)
    if isinstance(expected, Parameter) and (
        isinstance(value, Mapping)
        and value.keys() == {"type", "repr"}
        and value["type"] == "ParameterExpression"
        and isinstance(value["repr"], str)
        and value["repr"] == expected.name
    ):
        return expected
    return value


def _negated_gate_key(key: tuple[object, ...]) -> tuple[object, ...]:
    return key[1:] if key[0] == "USub" else ("USub", *key)


def _gate_expression_key(
    node: ast.expr, inputs: set[str], source: str
) -> tuple[object, ...] | None:
    if isinstance(node, ast.Name):
        # Python's AST normalizes identifiers. OpenQASM inputs keep their
        # spelling, so distinguish Unicode names by the original source text.
        name = ast.get_source_segment(source, node)
        if name is not None and name in inputs:
            return ("input", name)
    if isinstance(node, ast.Constant):
        if type(node.value) is int:
            return ("integer", node.value)
        if type(node.value) is float and math.isfinite(node.value):
            return ("float", node.value.hex())
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _gate_expression_key(node.operand, inputs, source)
        if operand is not None:
            if isinstance(node.op, ast.USub):
                return _negated_gate_key(operand)
            return ("UAdd", operand)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and len(node.args) == 1
        and not node.keywords
    ):
        operand = _gate_expression_key(node.args[0], inputs, source)
        name = ast.get_source_segment(source, node.func)
        if operand is not None and name is not None and name.isascii():
            function = _PHASE_FUNCTION_ALIASES.get(name, name)
            return ("function", function, operand)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
    ):
        left = _gate_expression_key(node.left, inputs, source)
        right = _gate_expression_key(node.right, inputs, source)
        if left is not None and right is not None:
            operation = type(node.op).__name__
            negative = False
            if isinstance(node.op, ast.Sub):
                # Qiskit can print a negative term as subtraction or addition.
                operation = "Add"
                right = _negated_gate_key(right)
            elif isinstance(node.op, ast.Mult):
                # A factor can carry the sign of a product without changing
                # how any of its arithmetic is grouped.
                left_negative = left[0] == "USub"
                right_negative = right[0] == "USub"
                if left_negative:
                    left = left[1:]
                if right_negative:
                    right = right[1:]
                negative = left_negative != right_negative
            if operation in {"Add", "Mult"} and repr(left) > repr(right):
                left, right = right, left
            result = (operation, left, right)
            return _negated_gate_key(result) if negative else result
    return None


def _same_gate_expression(named: object, actual: object) -> bool:
    """Accept SDK operand-order differences without reassociating arithmetic."""
    if not (
        isinstance(actual, ParameterExpression)
        and not isinstance(actual, Parameter)
        and isinstance(named, Mapping)
        and named.keys() == {"type", "repr"}
        and named["type"] == type(actual).__name__
        and isinstance(named["repr"], str)
    ):
        return False
    inputs = {parameter.name for parameter in actual.parameters}
    # Raw source parameter names are allowed to look like an expression. The
    # saved text cannot prove a different spelling of those ambiguous names.
    if not inputs or any(not name.isidentifier() for name in inputs):
        return False
    spellings = (named["repr"], _qasm_gate_argument_text(actual))
    if any(len(spelling) > 4096 for spelling in spellings):
        return False
    keywords = {name for name in inputs if iskeyword(name)}
    aliases = {}
    if keywords:
        prefix = "quport_keyword_"
        while any(prefix in spelling for spelling in (*spellings, *inputs)):
            prefix = "_" + prefix
        aliases = {
            name: f"{prefix}{index}" for index, name in enumerate(sorted(keywords))
        }
        inputs = inputs - keywords | set(aliases.values())
    keys = []
    for spelling in spellings:
        try:
            if aliases:
                # OpenQASM allows inputs such as import and True. Give exact
                # lexical name tokens temporary spellings Python can parse.
                tokens = tokenize.generate_tokens(StringIO(spelling).readline)
                spelling = tokenize.untokenize(
                    (
                        token._replace(string=aliases[token.string])
                        if token.type == tokenize.NAME and token.string in aliases
                        else token
                    )
                    for token in tokens
                )
            tree = ast.parse(spelling, mode="eval").body
            if sum(1 for _ in ast.walk(tree)) > 128:
                return False
            key = _gate_expression_key(tree, inputs, spelling)
        except (RecursionError, SyntaxError, ValueError, tokenize.TokenError):
            return False
        if key is None:
            return False
        keys.append(key)
    return keys[0] == keys[1]


def _manifest_complex(parameter: object) -> complex | None:
    if type(parameter) is complex:
        entry = parameter
    elif (
        isinstance(parameter, Mapping)
        and parameter.keys() == {"type", "real", "imag"}
        and parameter["type"] == "complex"
        and type(parameter["real"]) in (int, float)
        and type(parameter["imag"]) in (int, float)
    ):
        try:
            entry = complex(parameter["real"], parameter["imag"])
        except OverflowError:
            return None
    else:
        return None
    return entry if math.isfinite(entry.real) and math.isfinite(entry.imag) else None


def _manifest_unitary_matrix(params: object, *, width: int = 2) -> np.ndarray | None:
    if not 0 < width <= _MAX_UNITARY_QUBITS:
        return None
    size = 1 << width
    if not isinstance(params, Sequence) or len(params) != 1:
        return None
    (matrix,) = params
    if isinstance(matrix, np.ndarray):
        return (
            matrix
            if matrix.shape == (size, size) and matrix.dtype.kind == "c"
            else None
        )
    if not isinstance(matrix, list | tuple) or len(matrix) != size:
        return None
    rows = []
    for row in matrix:
        if not isinstance(row, list | tuple) or len(row) != size:
            return None
        values = [_manifest_complex(value) for value in row]
        if any(value is None for value in values):
            return None
        rows.append(values)
    return np.array(rows, dtype=complex)


def _manifest_diagonal_gate(
    params: Sequence[object], width: int
) -> DiagonalGate | None:
    """Recover a finite diagonal from a native or JSON gate payload."""
    size = len(params)
    if size.bit_length() != width + 1 or size & (size - 1):
        return None
    diagonal = []
    for parameter in params:
        entry = _manifest_complex(parameter)
        if entry is None:
            return None
        diagonal.append(entry)
    try:
        return DiagonalGate(diagonal)
    except CircuitError:
        return None


_LIVE_CONTROL_PROOF_FIELDS: dict[type[ControlFlowOp], tuple[str, ...]] = {
    IfElseOp: ("condition",),
    WhileLoopOp: ("condition",),
    SwitchCaseOp: ("target", "cases"),
    BoxOp: ("box_duration",),
    ForLoopOp: ("index_set", "loop_index"),
}


def _portable_live_duration(duration: object, unit: str) -> bool:
    """Require complete timing evidence for a retained live instruction."""
    from qiskit.qasm3.exceptions import QASM3ExporterError

    if isinstance(duration, expr.Expr) and not duration.const:
        return False
    try:
        return _control_duration(duration, unit) is not None
    except (ArithmeticError, QASM3ExporterError, RecursionError, TypeError, ValueError):
        return False


def _portable_live_control(operation: ControlFlowOp) -> bool:
    if type(operation) not in _LIVE_CONTROL_PROOF_FIELDS:
        return False
    if isinstance(operation, BoxOp):
        return not getattr(operation, "annotations", ()) and (
            operation.duration is None
            or _portable_live_duration(operation.duration, operation.unit)
        )
    # Lexical index evidence and captures are checked with the bodies.
    return True


def _portable_live_control_bodies(
    owner: ControlFlowOp,
    blocks: Sequence[QuantumCircuit],
    stage_names: Mapping[Parameter, str],
) -> bool:
    """Restrict live-proof comparison to leaves the control codec describes fully."""
    pending = [(block, owner) for block in blocks]
    while pending:
        block, enclosing = pending.pop()
        phase = _control_gate_angle(block.global_phase)
        # The control record identifies declared variables by lexical slot and
        # type, independently of the UUID generated when OpenQASM reloads them.
        if (
            block.num_input_vars
            or block.num_captured_vars
            or block.num_stretches
            or phase is None
            or any(
                not isinstance(variable.type, (types.Bool, types.Uint))
                for variable in block.iter_declared_vars()
            )
        ):
            return False
        if block.parameters and isinstance(enclosing, ForLoopOp):
            values, index, _ = enclosing.params
            # QASM may retain an unused loop binder only in a zero-valued
            # phase reference. Confirm the body has no other use of it.
            if (
                not isinstance(index, Parameter)
                or set(block.parameters) != {index}
                or not isinstance(block.global_phase, ParameterExpression)
                or block.global_phase.parameters != {index}
                or _legacy_loop_index_record(index, block, values=values) is not None
                or not _qasm_template_dummy_phase(block, phase)
            ):
                return False
        elif block.parameters and (
            not set(block.parameters) <= stage_names.keys()
            or isinstance(block.global_phase, ParameterExpression)
            and block.global_phase.parameters
        ):
            return False
        for item in block.data:
            operation = item.operation
            if isinstance(operation, ControlFlowOp) and _portable_live_control(
                operation
            ):
                pending.extend((child, operation) for child in operation.blocks)
            elif operation.base_class in (Store, Barrier, Measure, Reset):
                continue
            elif type(operation) in (BreakLoopOp, ContinueLoopOp):
                # A native exit carries the block's classical dependencies.
                # Their order can change when OpenQASM rebuilds its scope.
                if set(item.clbits) != set(block.clbits):
                    return False
            elif type(operation) is Delay:
                if not _portable_live_duration(operation.duration, operation.unit):
                    return False
            elif type(operation) is GlobalPhaseGate:
                angle = operation.params[0]
                if (
                    isinstance(angle, ParameterExpression)
                    and angle.parameters
                    or _control_gate_angle(angle) is None
                ):
                    return False
            elif not (
                _live_staged_control_gate(operation, stage_names) is not None
                or type(operation) in (Gate, PermutationGate, QFTGate, UnitaryGate)
                and _control_body_gate(
                    operation, None, (), None, instruction=item, parameterless=True
                )
                is not None
                or _bound_rotation_control_gate(operation) is not None
                or item.is_standard_gate()
                and is_standard_gate(operation)
                and operation.name in _QASM_BODY_GATES
                and all(
                    (not isinstance(angle, ParameterExpression) or not angle.parameters)
                    and _control_gate_angle(angle) is not None
                    for angle in operation.params
                )
            ):
                return False
    return True


def _live_staged_control_gate(
    operation: object, names: Mapping[Parameter, str]
) -> dict[str, Any] | None:
    if (
        not names
        or not isinstance(operation, Gate)
        or type(operation) is not Gate
        or not (inputs := _argument_parameters(operation)) <= names.keys()
        or (stage := _verified_qasm_staged_gate(operation, input_names=names)) is None
    ):
        return None
    definition = operation.definition
    assert definition is not None
    angles = [
        _live_stage_angle(angle, names)
        for angle in (
            *operation.params,
            definition.global_phase,
            *(angle for item in definition.data for angle in item.operation.params),
        )
    ]
    if any(angle is None for angle in angles):
        return None
    return {
        "stage": stage.signature,
        "inputs": sorted(names[parameter] for parameter in inputs),
        "angles": angles,
    }


def _live_stage_angle(
    angle: object, names: Mapping[Parameter, str]
) -> tuple[str, ...] | None:
    """Prove an actual SDK operand with at most one rounded addition."""
    if isinstance(angle, Parameter):
        return ("input", name) if (name := names.get(angle)) is not None else None
    if not isinstance(angle, ParameterExpression) or not angle.parameters:
        value = _control_gate_angle(angle)
        if value is None or type(angle) is int and value != angle:
            return None
        return ("literal", value.hex())
    if (
        len(angle.parameters) != 1
        or (parameter := next(iter(angle.parameters))) not in names
    ):
        return None
    literal: int | float | None = None
    if hasattr(angle, "_symbol_expr"):
        from symengine import Add, Integer, RealDouble

        # Symengine's formatted expression can hide the order of its terms.
        # Restrict the native operation itself to one symbol plus one literal.
        node = angle.sympify()
        symbol = angle._parameter_symbols[parameter]
        if isinstance(node, Add) and len(node.args) == 2:
            for term, offset in (node.args, node.args[::-1]):
                if term == symbol:
                    if isinstance(offset, Integer):
                        literal = int(offset)
                    elif isinstance(offset, RealDouble):
                        literal = float(offset)
    else:
        node = _phase_replay_expression(
            angle,
            legacy=False,
            allow_snapshot=False,
            parameter_name=lambda _: "quport_stage_input",
        )
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            for term, offset in ((node.left, node.right), (node.right, node.left)):
                if isinstance(term, ast.Name) and term.id == "quport_stage_input":
                    literal = _phase_numeric_literal(offset)
    value = finite_phase_angle(literal)
    if value is None or value != literal:
        return None
    return ("input plus literal", names[parameter], type(literal).__name__, value.hex())


def _live_control_stage_names(
    original: Sequence[QuantumCircuit],
    actual: Sequence[QuantumCircuit],
    mapped: QuantumCircuit,
) -> tuple[dict[Parameter, str], dict[Parameter, str]] | None:
    source = {
        parameter for block in original for parameter in _qasm_free_parameters(block)
    }
    target = {
        parameter for block in actual for parameter in _qasm_free_parameters(block)
    }
    if len(source) != len(target):
        return None
    if not source:
        return {}, {}
    global_inputs = {
        parameter.name: parameter for parameter in _qasm_free_parameters(mapped)
    }
    names = {}
    for parameter in source:
        if global_inputs.get(parameter.name) == parameter:
            matches = {parameter}
        else:
            stems = _qasm3_input_stems(parameter.name) | {parameter.name}
            matches = {global_inputs[name] for name in stems & global_inputs.keys()}
        if len(matches) != 1 or not matches <= target:
            return None
        names[parameter] = next(iter(matches)).name
    if len(set(names.values())) != len(target):
        return None
    return names, {parameter: parameter.name for parameter in target}


def _flat_loop_gate_signature(
    body: QuantumCircuit, *, allow_dummy_phase: bool = False
) -> tuple[Parameter, list[tuple[int, int, int | str]]] | None:
    """Prove flat stock gates with a bare index or a single literal product."""
    if (
        body.num_clbits
        or body.num_vars
        or body.num_stretches
        or len(body.parameters) != 1
    ):
        return None
    (index,) = body.parameters
    phase = body.global_phase
    if isinstance(phase, ParameterExpression):
        # The loader can add an exact zero reference to a literal phase to
        # retain the binder. Its gate arguments are checked independently.
        if (
            not allow_dummy_phase
            or phase.parameters != {index}
            or (angle := _control_gate_angle(phase)) is None
            or not _qasm_template_dummy_phase(body.copy_empty_like(), angle)
        ):
            return None
    elif _control_gate_angle(phase) is None:
        return None
    scales: list[tuple[int, int, int | str]] = []
    for offset, item in enumerate(body.data):
        operation = item.operation
        if (
            not item.is_standard_gate()
            or not is_standard_gate(operation)
            or operation.name not in _QASM_BODY_GATES
        ):
            return None
        for position, argument in enumerate(operation.params):
            if isinstance(argument, Parameter):
                if argument != index:
                    return None
            elif isinstance(argument, ParameterExpression):
                if argument.parameters != {index}:
                    return None
                coefficient = _literal_gate_scale(argument)
                if coefficient is None:
                    return None
                # The affine record alone identifies 3 and 3.0. Preserve
                # the actual literal kind because large loop indices differ.
                literal = (
                    coefficient.hex() if isinstance(coefficient, float) else coefficient
                )
                scales.append((offset, position, literal))
            elif _control_gate_angle(argument) is None:
                return None
    return index, scales


def _live_control_parameters_match(
    operation: ControlFlowOp,
    named: Sequence[object],
    written: Sequence[object],
    *,
    positions: Mapping[Clbit, int],
    wires: list[tuple[int, int]],
    classical_args: list[int],
    classical_slots: Mapping[int, int],
    register_layouts: set[tuple[int, ...]],
    mapped: QuantumCircuit,
    unitary_claims: dict[tuple[int, ...], Mapping[str, Any]],
    compare_structure: bool,
) -> bool | None:
    """Compare live scope bodies, returning None when the proof is incomplete."""
    if len(named) != len(written) or not _portable_live_control(operation):
        return None
    blocks = []
    for candidate, expected in zip(named, written, strict=True):
        if isinstance(expected, QuantumCircuit):
            if not isinstance(candidate, QuantumCircuit):
                return None
            blocks.append(candidate)
        elif not _param_matches(candidate, expected):
            return None
    source_args = sorted(classical_slots, key=classical_slots.__getitem__)
    if len(blocks) != len(operation.blocks) or any(
        block.num_qubits != len(wires) or block.num_clbits != len(source_args)
        for block in blocks
    ):
        return None
    source_index = None
    if (
        type(operation) is ForLoopOp
        and isinstance(declared := named[1], Mapping)
        and declared.get("kind") == "loop_parameter"
        and declared.get("used") is True
        and isinstance(index := operation.params[1], Parameter)
        and (
            actual_loop := _flat_loop_gate_signature(
                operation.blocks[0], allow_dummy_phase=True
            )
        )
        is not None
        and actual_loop[0] == index
        and (source_loop := _flat_loop_gate_signature(blocks[0])) is not None
    ):
        # The live body retains the original parameter identity, while the
        # mapped circuit's OpenQASM import creates a fresh lexical binder.
        source_index, source_scales = source_loop
        if source_scales != actual_loop[1]:
            return False
    if not compare_structure and not unitary_claims:
        return None
    # Staged symbolic bodies must not interpret a loop index as a free input.
    names = (
        ({}, {})
        if isinstance(operation, ForLoopOp)
        else _live_control_stage_names(blocks, operation.blocks, mapped)
    )
    if names is None:
        return None
    original_names, actual_names = names
    if (
        compare_structure
        and source_index is None
        and (
            not _portable_live_control_bodies(operation, blocks, original_names)
            or not _portable_live_control_bodies(
                operation, operation.blocks, actual_names
            )
        )
    ):
        return None
    try:
        phase_names: Callable[[], Mapping[Parameter, str]] | None = None
        if source_index is not None:
            original: ControlFlowOp = ForLoopOp(
                operation.params[0], source_index, blocks[0], label=operation.label
            )
            phase_names = dict
        else:
            original = operation.replace_blocks(blocks)
        source_wires = sorted(wires, key=operator.itemgetter(1))
        declared = _control_record(
            original,
            positions,
            wires=source_wires,
            classical_args=source_args,
            classical_slots=classical_slots,
            classical_accesses_only=True,
            phase_names=phase_names,
            live_stage_names=original_names,
            live_unitaries=unitary_claims,
        )
        if unitary_claims:
            return False
        if not compare_structure:
            return True
        actual = _control_record(
            operation,
            positions,
            wires=wires,
            classical_args=classical_args,
            classical_slots=classical_slots,
            classical_accesses_only=True,
            phase_names=phase_names,
            written_control=declared,
            trim_padding=True,
            live_stage_names=actual_names,
        )
        named_proof, actual_proof = (
            json.dumps(
                _json_safe_value(
                    _canonical_control_record(record, register_layouts, set())
                ),
                sort_keys=True,
                allow_nan=False,
            )
            for record in (declared, actual)
        )
        return named_proof == actual_proof
    except (ArithmeticError, CircuitError, KeyError, TypeError, ValueError):
        return None


def _control_unitary_claims(
    control: object, *, path: tuple[int, ...] = ()
) -> dict[tuple[int, ...], Mapping[str, Any]]:
    if not isinstance(control, Mapping):
        return {}
    claims = {}
    for field in ("body_gates", "nested"):
        items = control.get(field)
        if not isinstance(items, (list, tuple)):
            continue
        for item in items:
            if (
                not isinstance(item, Mapping)
                or type(block := item.get("block")) is not int
                or type(offset := item.get("instruction")) is not int
            ):
                continue
            child = (*path, block, offset)
            if field == "nested":
                claims.update(_control_unitary_claims(item.get("control"), path=child))
            elif "unitaries" in item:
                claims[child] = item
    return claims


def _check_manifest_describes(
    entry: int,
    op: RemoteOp,
    mapped: QuantumCircuit,
    index: int,
    *,
    wires: list[tuple[int, int]] | None,
    declarations: dict[Clbit, int] | None,
    phase_names: Callable[[], Mapping[Parameter, str]],
    phase_upgrades: _VerifiedPhaseUpgrades | None = None,
) -> dict[Parameter, str]:
    """Check that a manifest entry names the gate, parameters and bits it runs.

    Reassembly applies the mapped circuit's own operation, but a consumer of
    the manifest applies what the entry says, so an entry naming another gate,
    other parameters or other classical bits describes a different circuit.
    """
    source = mapped.data[index]
    digest = _manifest_definition_digest(op.definition_sha256)
    aliases = _manifest_qasm_input_aliases(op.qasm_input_aliases)
    unitary_width = _remote_unitary_width(op) if digest is not None else 0
    matrix = _manifest_unitary_matrix(op.params, width=unitary_width)
    unitary_body = _manifest_unitary_body_digest(op, digest, matrix)
    same_name = op.name == source.operation.name
    renamed = not same_name and _qasm3_renamed_gate(op.name, source.operation.name)
    verified_pauli_word = (
        _verified_legacy_pauli_word(op, source.operation)
        if digest is None and (same_name or renamed)
        else None
    )
    verified_permutation = (
        _verified_saved_permutation(op, source.operation) if digest is None else None
    )
    if (
        not same_name
        and verified_permutation is None
        and not (renamed and (digest is not None or verified_pauli_word))
    ):
        raise ValueError(
            f"remote_ops[{entry}] names gate {op.name!r}, but instruction {index} "
            f"is {source.operation.name!r}"
        )
    verified_unitary = None
    # Staged proofs number free inputs in the author's lexical order.
    # Check the saved call and alias mapping before using those names.
    staged_alias_proof = (
        digest is not None
        and unitary_body is None
        and bool(aliases)
        and _verified_qasm_staged_gate(source.operation) is not None
    )
    actual_digest = (
        _portable_gate_definition_digest(source.operation)
        if digest is not None and not staged_alias_proof
        else None
    )
    if (
        digest is not None
        and not staged_alias_proof
        and (unitary_body is not None or digest != actual_digest)
    ):
        operation = source.operation
        if (
            matrix is not None
            and type(operation) is UnitaryGate
            and (stored := _qasm_unitary_matrix(source, operation)) is not None
            and not _arrays_equal(matrix, stored)
        ):
            raise ValueError(
                f"remote_ops[{entry}] gives parameters {_manifest_parameter_text((matrix,))}, "
                f"but instruction {index} takes {_manifest_parameter_text((stored,))}"
            )
        if (
            matrix is not None
            and (
                actual_body := _unitary_body_digest(
                    source, matrix, declared_body=unitary_body
                )
            )
            is not None
            and digest == _unitary_definition_digest(actual_body, matrix)
        ):
            verified_unitary = matrix
        elif (
            unitary_body is None
            and type(source.operation) is Gate
            and not source.operation.params
            and actual_digest is not None
            and (
                controlled_word := _controlled_pauli_word(
                    op.params, source.operation.num_qubits
                )
            )
            is not None
            and digest
            == _controlled_pauli_definition_digest(actual_digest, controlled_word)
        ):
            verified_pauli_word = controlled_word
        else:
            state = _two_wire_phase_state(op.name) if unitary_body is None else None
            if state is None or digest != _two_wire_phase_digest(
                source.operation, state, phase_names
            ):
                raise ValueError(
                    f"remote_ops[{entry}] gives a different gate definition from instruction {index}"
                )
            if (
                phase_upgrades is not None
                and (
                    upgrade := _restore_two_wire_phase_precision(
                        source.operation, state
                    )
                )
                is not None
            ):
                phase_upgrades[()] = upgrade
    # A root operation tag identifies records that name the structure of
    # every control node. Older records only named selectors and typed loops.
    include_structure = isinstance(op.control, Mapping) and "operation" in op.control
    phase_aware = isinstance(op.control, Mapping) and "phase_segments" in op.control
    record_body_gates = isinstance(op.control, Mapping) and "body_gates" in op.control
    params = _remote_parameters(
        source.operation,
        include_structure=include_structure,
        declared_loop_index=(
            op.control.get("loop_index") if isinstance(op.control, Mapping) else None
        ),
    )
    named_params = _validate_manifest_sequence(
        op.params, label=f"remote_ops[{entry}].params"
    )
    if isinstance(source.operation, ControlFlowOp):
        named_params = _packed_control_parameters(named_params)
    if verified_unitary is not None:
        named_params = params = (verified_unitary,)
    elif verified_pauli_word is not None:
        params = (verified_pauli_word,)
    elif verified_permutation is not None:
        named_params = params = (verified_permutation,)
    elif digest is not None and type(source.operation) is Gate and not params:
        # Imported matrix and Pauli definitions take no angles. The saved
        # payload can still be proven through its exact executable definition.
        width = source.operation.num_qubits
        if (
            len(named_params) == 1
            and isinstance(word := named_params[0], str)
            and len(word) == width
            and all(letter in "IXYZ" for letter in word)
            and _portable_gate_definition_digest(PauliGate(word)) == digest
        ):
            params = (word,)
        elif (
            diagonal := _manifest_diagonal_gate(named_params, width)
        ) is not None and _portable_gate_definition_digest(diagonal) == digest:
            params = tuple(diagonal.params)
    input_names: dict[Parameter, str] = {}
    gate_arguments = isinstance(source.operation, Gate) and len(named_params) == len(
        params
    )
    if gate_arguments and all(isinstance(value, int | float) for value in params):
        constants = tuple(map(_legacy_gate_parameter, named_params, params))
        if any(
            before is not after
            for before, after in zip(named_params, constants, strict=True)
        ) and _params_match(constants, params):
            # Legacy expressions could keep input names after every argument
            # had become constant. There is no remaining symbol to substitute.
            aliases = {}
    if aliases:
        legacy_expression = gate_arguments and any(
            isinstance(value, ParameterExpression)
            and not isinstance(value, Parameter)
            or (
                isinstance(value, Mapping)
                and value.keys() == {"type", "repr"}
                and value["type"] == "ParameterExpression"
                and isinstance(value["repr"], str)
            )
            for value in named_params
        )
        restored, input_names = _source_gate_arguments(
            source.operation,
            params,
            aliases,
            phase_names,
            allow_declared_unused=legacy_expression,
        )
        params = restored
    if gate_arguments:
        named_params = tuple(map(_legacy_gate_parameter, named_params, params))
    if aliases:
        params = tuple(map(_aliased_gate_parameter, params))
        named_params = tuple(map(_aliased_gate_parameter, named_params))
    written_params = tuple(map(_gate_argument_manifest_value, params))
    named_params = tuple(map(_gate_argument_manifest_value, named_params))
    matched = _params_match(named_params, written_params)
    if (
        digest is None
        and op.name == "permutation"
        and type(source.operation) is PermutationGate
    ):
        width = source.operation.num_qubits
        native_pattern = _saved_permutation_pattern(params, width)
        matched = (
            native_pattern is not None
            and _saved_permutation_pattern(named_params, width) == native_pattern
        )
    elif not matched and gate_arguments and len(named_params) == len(params):
        matched = all(
            _param_matches(named, written) or _same_gate_expression(named, actual)
            for named, written, actual in zip(
                named_params, written_params, params, strict=True
            )
        )
    parameters_differ = not matched and not (
        digest is not None
        and _params_match(
            tuple(map(_written_gate_parameter, named_params)),
            tuple(map(_closed_gate_parameter, written_params)),
        )
    )

    def parameter_mismatch() -> ValueError:
        return ValueError(
            f"remote_ops[{entry}] gives parameters {_manifest_parameter_text(named_params)}, "
            f"but instruction {index} takes {_manifest_parameter_text(written_params)}"
        )

    can_check_live_body = (
        (proof_fields := _LIVE_CONTROL_PROOF_FIELDS.get(type(source.operation)))
        is not None
        and include_structure
        and phase_aware
        and record_body_gates
        and wires is not None
        and isinstance(op.control, Mapping)
        and all(field in op.control for field in proof_fields)
        and (
            {"source_clbits", "classical_accesses"} <= op.control.keys()
            or (
                not source.clbits
                and not op.clbits
                and {"source_clbits", "classical_accesses"}.isdisjoint(op.control)
            )
        )
    )
    if parameters_differ and not can_check_live_body:
        raise parameter_mismatch()
    if staged_alias_proof and digest != _portable_gate_definition_digest(
        source.operation, staged_input_names=input_names
    ):
        raise ValueError(
            f"remote_ops[{entry}] gives a different gate definition from instruction {index}"
        )
    clbits = [mapped.find_bit(clbit).index for clbit in source.clbits]
    manifest_clbits = [
        _validate_manifest_int(bit, label=f"remote_ops[{entry}].clbits index")
        for bit in _validate_manifest_sequence(
            op.clbits, label=f"remote_ops[{entry}].clbits"
        )
    ]
    declared_control: object = op.control
    positions = None
    classical_args = None
    classical_slots = None
    classical_accesses_only = False
    matching_clbits = manifest_clbits == clbits
    has_control = (
        op.control is not None
        or isinstance(source.operation, _DeferredControlledPhaseGate)
        or _has_typed_loop(source.operation)
        or _has_store(source.operation)
    )
    if isinstance(declared_control, Mapping) and "source_clbits" in declared_control:
        if declarations is None or not isinstance(source.operation, ControlFlowOp):
            raise ValueError(
                f"remote_ops[{entry}] has ambiguous classical declarations"
            )
        positions = declarations
    elif has_control:
        positions = {bit: position for position, bit in enumerate(mapped.clbits)}

    indexed_register_bits: set[int] = set()
    dead_classical_bits: set[int] = set()
    register_layouts: set[tuple[int, ...]] = set()
    if positions is not None:
        register_layouts = {
            tuple(positions[bit] for bit in register) for register in mapped.cregs
        }
        declared_control = _canonical_control_record(
            declared_control,
            register_layouts,
            indexed_register_bits,
            dead_classical_bits,
        )

    if isinstance(declared_control, Mapping) and "source_clbits" in declared_control:
        assert declarations is not None
        bindings = _validate_manifest_pairs(
            declared_control["source_clbits"], label="source_clbits"
        )
        source_bits = [bit for bit, _ in bindings]
        declared_bits = [declaration for _, declaration in bindings]
        classical_args = [declarations[bit] for bit in source.clbits]
        classical_slots = {bit: slot for slot, bit in enumerate(declared_bits)}
        matching_clbits = (
            source_bits == manifest_clbits
            and len(set(source_bits)) == len(source_bits)
            and max(source_bits, default=-1) < mapped.num_clbits
        )
        classical_accesses_only = "classical_accesses" in declared_control
        if classical_accesses_only:
            actual_accesses = _declared_classical_accesses(source, declarations)
            declared_accesses = [
                _validate_manifest_int(bit, label="classical access declaration index")
                for bit in _validate_manifest_sequence(
                    declared_control["classical_accesses"], label="classical_accesses"
                )
            ]
            dead_only = dead_classical_bits - set(actual_accesses)
            retired_accesses = [
                bit for bit in declared_accesses if bit not in dead_only
            ]
            legacy_accesses = sorted(
                (set(actual_accesses) | indexed_register_bits) - dead_only
            )
            if declared_accesses != actual_accesses and not (
                declared_accesses == sorted(set(declared_accesses))
                and max(declared_accesses, default=-1) < mapped.num_clbits
                and (
                    retired_accesses == actual_accesses
                    or (
                        max(indexed_register_bits, default=-1) < mapped.num_clbits
                        and retired_accesses == legacy_accesses
                    )
                )
            ):
                raise ValueError(
                    f"remote_ops[{entry}] gives different classical control from "
                    f"instruction {index}"
                )
            permitted_bits = classical_slots.keys() | set(actual_accesses)
            matching_clbits = (
                matching_clbits
                and len(classical_slots) == len(declared_bits)
                and max(declared_bits, default=-1) < mapped.num_clbits
                and set(classical_args) <= permitted_bits
            )
        else:
            matching_clbits = (
                matching_clbits
                and bool(source_bits)
                and sorted(declared_bits) == sorted(classical_args)
            )
        declared_control = {
            key: value
            for key, value in declared_control.items()
            if key not in {"source_clbits", "classical_accesses"}
        }
    if not matching_clbits:
        raise ValueError(
            f"remote_ops[{entry}] names classical bits {manifest_clbits}, but "
            f"instruction {index} uses {clbits}"
        )
    # Qiskit circuit equality can round away small, distinct phase angles.
    # Prove supported loop-exit bodies even when that check succeeds.
    compare_live_structure = parameters_differ or any(
        isinstance(value, QuantumCircuit) and _has_loop_control(value)
        for value in named_params
    )
    has_live_body = any(isinstance(value, QuantumCircuit) for value in named_params)
    unitary_claims = (
        _control_unitary_claims(declared_control)
        if can_check_live_body and has_live_body
        else {}
    )
    if can_check_live_body and (
        compare_live_structure
        or unitary_claims
        or has_live_body
        and type(source.operation) is ForLoopOp
    ):
        assert isinstance(source.operation, ControlFlowOp)
        assert wires is not None and positions is not None
        if classical_args is None:
            # Split omits the declarations for a scope with no classical bits.
            assert not clbits and not manifest_clbits
            classical_args, classical_slots = [], {}
        assert classical_slots is not None
        has_unitary_claims = bool(unitary_claims)
        matches_body = _live_control_parameters_match(
            source.operation,
            named_params,
            written_params,
            positions=positions,
            wires=wires,
            classical_args=classical_args,
            classical_slots=classical_slots,
            register_layouts=register_layouts,
            mapped=mapped,
            unitary_claims=unitary_claims,
            compare_structure=compare_live_structure,
        )
        if matches_body is False or (
            matches_body is None and (parameters_differ or has_unitary_claims)
        ):
            raise parameter_mismatch()
    if has_control:
        assert positions is not None
        control = _control_record(
            source.operation,
            positions,
            include_structure=include_structure,
            wires=wires,
            classical_args=classical_args,
            classical_slots=classical_slots,
            classical_accesses_only=classical_accesses_only,
            phase_aware=phase_aware,
            record_body_gates=record_body_gates,
            phase_names=phase_names,
            phase_upgrades=phase_upgrades,
            written_control=(
                declared_control if isinstance(declared_control, Mapping) else None
            ),
        )
        # Classical control is a typed JSON record. In particular, the
        # boolean true is not the wire index 1.
        declared, expected = (
            json.dumps(_json_safe_value(record), sort_keys=True, allow_nan=False)
            for record in (
                declared_control,
                _canonical_control_record(control, register_layouts, set()),
            )
        )
        if (
            declared != expected
            and wires is not None
            and isinstance(declared_control, Mapping)
        ):
            # The exporter adds trailing zero-duration references to keep an
            # idle formal qubit in the scope after OpenQASM import.
            if phase_upgrades is not None:
                phase_upgrades.clear()
            unpadded = _control_record(
                source.operation,
                positions,
                include_structure=include_structure,
                wires=wires,
                classical_args=classical_args,
                classical_slots=classical_slots,
                classical_accesses_only=classical_accesses_only,
                phase_aware=phase_aware,
                record_body_gates=record_body_gates,
                phase_names=phase_names,
                phase_upgrades=phase_upgrades,
                written_control=declared_control,
                trim_padding=True,
            )
            expected = json.dumps(
                _json_safe_value(
                    _canonical_control_record(unpadded, register_layouts, set())
                ),
                sort_keys=True,
                allow_nan=False,
            )
        if declared != expected:
            raise ValueError(
                f"remote_ops[{entry}] gives different classical control or scalar phase "
                f"or body gates, box duration, or delay duration from instruction {index}"
            )
    return input_names


def _params_match(named: Sequence[object], actual: Sequence[object]) -> bool:
    """True when a manifest's parameters are the instruction's.

    A live manifest is compared by value. One read back from JSON is compared
    with what the instruction's parameters are written as, a set's items in
    any order, except for two kinds whose text is not stable -- a control-flow
    body, drawn at the terminal's width, and an array, printed at NumPy's
    precision -- which are checked by their type alone, at any depth. An
    array of one element is written as that element, and an extended-precision
    number as the double it rounds to.
    """
    if len(named) != len(actual):
        return False
    return all(_param_matches(left, right) for left, right in zip(named, actual))


#: Parameters written as text that depends on the process.
_UNSTABLE_TYPES = (QuantumCircuit, np.ndarray)


def _param_matches(
    named: object, actual: object, *, live_array_items: bool = False
) -> bool:
    # Read back from JSON, or held in another form: compare the forms the two
    # are written in, keeping values that writing would blur or round away.
    form = _LIVE_ARRAY_COMPARED if live_array_items else _COMPARED
    return _matches_written(
        _json_safe_value(named, form=form),
        _json_safe_value(actual, form=form),
    )


def _same_extended(named: Any, actual: Any) -> bool:
    """Two extended-precision numbers unrounded, part by part, NaN equal to NaN."""
    parts = (
        (np.real(named), np.real(actual)),
        (np.imag(named), np.imag(actual)),
    )
    return all(
        bool(left == right) or bool(np.isnan(left) and np.isnan(right))
        for left, right in parts
    )


def _same_unstable(
    named: QuantumCircuit | np.ndarray, actual: QuantumCircuit | np.ndarray
) -> bool:
    """Two circuits, or two arrays, by value; a circuit is never an array."""
    if isinstance(named, np.ndarray) and isinstance(actual, np.ndarray):
        return named.shape == actual.shape and _arrays_equal(named, actual)
    if isinstance(named, QuantumCircuit) and isinstance(actual, QuantumCircuit):
        return bool(named == actual)
    return False


_OPAQUE = object()


@dataclass(frozen=True, eq=False)
class _Unstable:
    """A live circuit or array, with the item an array writes when it has one."""

    value: QuantumCircuit | np.ndarray
    item: Any = _OPAQUE


@dataclass(frozen=True, eq=False)
class _Extended:
    """A live extended-precision value and its written representation."""

    value: np.longdouble | np.clongdouble
    rounded: Any


@dataclass(frozen=True, eq=False)
class _SetOf:
    """A set's items, in no particular order."""

    name: str
    items: list[Any]


@dataclass(frozen=True, eq=False)
class _MappingEntries:
    """Mappings represented by their key-value pairs."""

    entries: list[list[Any]]


class _ComparedForm(_JsonForm):
    """Keep live values, and compare mapping entries and sets without order."""

    def opaque(self, value: object) -> Any:
        if isinstance(value, _UNSTABLE_TYPES):
            return _Unstable(value)
        return super().opaque(value)

    def set_items(self, value: Set[object], items: list[Any]) -> Any:
        return _SetOf(type(value).__name__, items)

    def mapping_entries(self, entries: list[list[Any]]) -> Any:
        return _MappingEntries(entries)

    def array_item(self, value: np.ndarray, item: Any) -> Any:
        return _Unstable(value, item)

    def extended(self, value: np.longdouble | np.clongdouble, rounded: Any) -> Any:
        return _Extended(value, rounded)


_COMPARED = _ComparedForm()


class _LiveArrayComparedForm(_ComparedForm):
    """Compare extended numeric values inside two live arrays without rounding."""

    @staticmethod
    def _real(value: np.longdouble) -> Any:
        if np.isfinite(value):
            return Fraction(*value.as_integer_ratio())
        return _json_safe_float(float(value))

    def extended(self, value: np.longdouble | np.clongdouble, rounded: Any) -> Any:
        if isinstance(value, np.clongdouble):
            return {
                "type": "complex",
                "real": self._real(value.real),
                "imag": self._real(value.imag),
            }
        return self._real(value)


_LIVE_ARRAY_COMPARED = _LiveArrayComparedForm()


def _matches_written(named: Any, expected: Any) -> bool:
    """True when the form ``named`` is ``expected``, both in the compared form.

    Where ``expected`` holds a circuit or an array, a live one in ``named`` is
    compared by value, and one read back from JSON by its type alone. Where it
    holds a set, the items may come in any order.
    """
    if isinstance(expected, _Unstable):
        if isinstance(named, _Unstable):
            return _same_unstable(named.value, expected.value)
        if expected.item is not _OPAQUE:
            return _matches_written(named, expected.item)
        return (
            isinstance(named, dict)
            and set(named) == {"type", "repr"}
            and named["type"] == type(expected.value).__name__
            and isinstance(named["repr"], str)
        )
    if isinstance(named, _Unstable) and named.item is not _OPAQUE:
        return _matches_written(named.item, expected)
    if isinstance(expected, _Extended):
        if isinstance(named, _Extended):
            if isinstance(named.value, np.clongdouble) != isinstance(
                expected.value, np.clongdouble
            ):
                return False
            return _same_extended(named.value, expected.value)
        return _matches_written(named, expected.rounded)
    if isinstance(named, _Extended):
        return _matches_written(named.rounded, expected)
    if isinstance(expected, _MappingEntries):
        if isinstance(named, _MappingEntries):
            entries = named.entries
        elif (
            isinstance(named, dict)
            and set(named) == {"type", "entries"}
            and named["type"] == "mapping"
            and isinstance(named["entries"], list)
        ):
            entries = named["entries"]
        else:
            return False
        return _same_items(entries, expected.entries)
    if isinstance(expected, _SetOf):
        if isinstance(named, _SetOf):
            name, items = named.name, named.items
        elif (
            isinstance(named, dict)
            and set(named) == {"type", "items"}
            and isinstance(named["items"], list)
        ):
            name, items = named["type"], named["items"]
        else:
            return False
        return name == expected.name and _same_items(items, expected.items)
    if isinstance(expected, dict):
        if not isinstance(named, dict):
            return False
        return named.keys() == expected.keys() and all(
            _matches_written(named[key], item) for key, item in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(named, list)
            and len(named) == len(expected)
            and all(map(_matches_written, named, expected))
        )
    # A string or a number compares as the base value it is written as.
    if isinstance(named, dict | list | _Unstable | _SetOf | _MappingEntries):
        return False
    return bool(_plain_key(named) == _plain_key(expected))


def _same_items(named: list[Any], expected: list[Any]) -> bool:
    """True when the items can be paired, each named one matching its own."""
    if len(named) != len(expected):
        return False
    if not any(map(_holds_kept, named)) and not any(map(_holds_kept, expected)):
        # Plain values match exactly when their keys are equal, so the items
        # pair up when the two sides hold the same keys as often.
        return Counter(map(_plain_key, named)) == Counter(map(_plain_key, expected))
    return _perfect_matching(named, expected)


def _holds_kept(form: Any) -> bool:
    """Whether a compared form needs more than equality to match."""
    if isinstance(form, _Unstable | _Extended | _SetOf | _MappingEntries):
        return True
    if isinstance(form, dict):
        return any(map(_holds_kept, form.values()))
    if isinstance(form, list):
        return any(map(_holds_kept, form))
    return False


def _plain_key(form: Any) -> Any:
    """A hashable key equal for two plain forms exactly when
    :func:`_matches_written` matches them: numbers compare by value, as
    ``==`` does, so ``True``, ``1`` and ``1.0`` share one.

    A subclass of ``str``, ``int`` or ``float`` keys as the base value it is
    written as, whatever hash, equality or conversions it defines, so a
    genuine manifest read back from JSON finds it.
    """
    if isinstance(form, dict):
        return (
            "dict",
            tuple((key, _plain_key(value)) for key, value in sorted(form.items())),
        )
    if isinstance(form, list):
        return ("list", tuple(map(_plain_key, form)))
    if isinstance(form, str):
        return str.__str__(form)
    if isinstance(form, int):
        return int.__int__(form)
    if isinstance(form, float):
        value = float.__float__(form)
        return int(value) if value.is_integer() else value
    return form


def _perfect_matching(named: list[Any], expected: list[Any]) -> bool:
    """Whether a bipartite matching pairs every expected item with a named
    one it matches. A read-back item can match several expected ones -- an
    array's text matches any array -- so a first fit is not enough."""
    fits = [
        [index for index, item in enumerate(named) if _matches_written(item, wanted)]
        for wanted in expected
    ]
    holder: list[int | None] = [None] * len(named)
    held: list[int | None] = [None] * len(expected)
    for start in range(len(expected)):
        # Breadth-first search for a path that frees a named item for start.
        reached: dict[int, int] = {}
        queue = deque([start])
        free: int | None = None
        while queue and free is None:
            wanted = queue.popleft()
            for index in fits[wanted]:
                if index in reached:
                    continue
                reached[index] = wanted
                current = holder[index]
                if current is None:
                    free = index
                    break
                queue.append(current)
        if free is None:
            return False
        index_or_none: int | None = free
        while index_or_none is not None:
            wanted = reached[index_or_none]
            previous = held[wanted]
            holder[index_or_none] = wanted
            held[wanted] = index_or_none
            index_or_none = previous
    return True


_ATTOSECONDS_PER_UNIT = {
    "W": 7 * 86400 * 10**18,
    "D": 86400 * 10**18,
    "h": 3600 * 10**18,
    "m": 60 * 10**18,
    "s": 10**18,
    "ms": 10**15,
    "us": 10**12,
    "ns": 10**9,
    "ps": 10**6,
    "fs": 10**3,
    "as": 1,
}
_MONTHS_PER_UNIT = {"Y": 12, "M": 1}
_UNIX_EPOCH = date(1970, 1, 1)
_NUMPY_NAT = -(2**63)


def _calendar_days(months: int) -> int:
    """Days from the epoch to the first day of an epoch-relative month."""
    # The proleptic Gregorian calendar repeats every 400 years. Keeping the
    # remainder in this cycle also handles negative and very distant years.
    cycles, offset = divmod(months, 400 * 12)
    years, month = divmod(offset, 12)
    first = date(_UNIX_EPOCH.year + years, month + 1, 1)
    return cycles * 146097 + (first - _UNIX_EPOCH).days


def _temporal_values(array: np.ndarray) -> Iterator[tuple[str, int] | None]:
    """Read temporal ticks without NumPy's fixed-width unit conversion."""
    unit, multiplier = np.datetime_data(array.dtype)
    calendar = unit in _MONTHS_PER_UNIT
    calendar_date = calendar and array.dtype.kind == "M"
    scale = multiplier * (
        _MONTHS_PER_UNIT[unit] if calendar else _ATTOSECONDS_PER_UNIT[unit]
    )
    basis = "months" if calendar and not calendar_date else "attoseconds"
    ticks = array.view(np.dtype("int64").newbyteorder(array.dtype.byteorder))
    for raw in ticks.flat:
        count = int(raw)
        if count == _NUMPY_NAT:
            yield None
            continue
        value = count * scale
        if calendar_date:
            value = _calendar_days(value) * _ATTOSECONDS_PER_UNIT["D"]
        yield basis, value


def _temporal_arrays_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Compare dates or durations of one kind, with NaT equal to NaT."""
    left_resolution = np.datetime_data(left.dtype)
    right_resolution = np.datetime_data(right.dtype)
    # Native dtype equality may try to promote a zero multiplier.
    if left_resolution == right_resolution and left_resolution[1] != 0:
        return bool(np.array_equal(left, right, equal_nan=True))
    units = (left_resolution[0], right_resolution[0])
    if "generic" in units:
        # NumPy's legacy generic unit adopts the other operand's resolution.
        return bool(np.array_equal(left.astype(np.int64), right.astype(np.int64)))
    return all(a == b for a, b in zip(_temporal_values(left), _temporal_values(right)))


def _arrays_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Element-wise equality, NaN equal to NaN; arrays of the same shape."""
    left = np.asarray(left)
    right = np.asarray(right)
    kinds = {left.dtype.kind, right.dtype.kind}
    # NumPy can treat an integer as a duration in the array's unit.
    if len(kinds) > 1 and "O" not in kinds and kinds & {"m", "M"}:
        return False
    if kinds == {"m"} or kinds == {"M"}:
        return _temporal_arrays_equal(left, right)
    if kinds == {"i", "u"}:
        return all(int(a) == int(b) for a, b in zip(left.ravel(), right.ravel()))
    if left.dtype.kind in "fc" and right.dtype.kind in "iu":
        left, right = right, left
    if left.dtype.kind in "iu" and right.dtype.kind in "fc":
        # Mixed arrays may be promoted to a float that rounds a large
        # integer. Compare integral real components as Python integers.
        # Floating components retain their own dtype, including long double.
        return (right.dtype.kind != "c" or not np.any(right.imag)) and all(
            np.isfinite(value)
            and value == np.floor(value)
            and int(integer) == int(value)
            for integer, value in zip(left.ravel(), right.real.ravel())
        )
    try:
        if left.dtype.kind == "c" or right.dtype.kind == "c":
            # array_equal treats a complex number with any NaN component as
            # entirely NaN, which can hide a difference in its other part.
            return bool(
                np.array_equal(left.real, right.real, equal_nan=True)
                and np.array_equal(left.imag, right.imag, equal_nan=True)
            )
        return bool(np.array_equal(left, right, equal_nan=True))
    except TypeError:
        # An object or text array: its elements are parameters in their own
        # right. As plain arrays, since a raveled matrix is still a matrix.
        return all(
            _param_matches(a, b, live_array_items=True)
            for a, b in zip(left.ravel(), right.ravel())
        )


def _manifest_marker_positions(
    ordinal: int, op: RemoteOp, involved: list[int]
) -> dict[int, int]:
    """Collect an operation's declared positions, including legacy endpoints."""
    markers = _validate_manifest_pairs(op.markers, label="markers")
    if markers and [qpu for qpu, _ in markers] != involved:
        raise ValueError(
            f"remote operation {ordinal} lists markers on QPUs "
            f"{[qpu for qpu, _ in markers]}, but its operands are on {involved}"
        )
    named: list[tuple[int, int | None]] = [
        (
            op.qpu0,
            _validate_optional_manifest_int(op.qpu0_marker, label="qpu0_marker"),
        ),
        (
            op.qpu1,
            _validate_optional_manifest_int(op.qpu1_marker, label="qpu1_marker"),
        ),
        *markers,
    ]
    declared: dict[int, int] = {}
    for qpu, position in named:
        if position is None:
            continue
        if declared.setdefault(qpu, position) != position:
            raise ValueError(
                f"remote operation {ordinal} names conflicting marker positions "
                f"on QPU {qpu}"
            )
    return declared


_OperationSignature: TypeAlias = tuple[str, type, int, int]


def _operation_signature(operation: Any) -> _OperationSignature:
    """Match a surviving operation through singleton copies and wire remapping."""
    return (
        operation.name,
        getattr(operation, "base_class", type(operation)),
        operation.num_qubits,
        operation.num_clbits,
    )


def _for_loop_iterations(operation: ForLoopOp) -> int:
    indexset = operation.params[0]
    if not indexset:
        return 0
    # A range can be longer than Python's sequence length limit.
    if isinstance(indexset, range):
        return (indexset[-1] - indexset.start) // indexset.step + 1
    return len(indexset)


def _structured_measurement_counts(
    operation: object,
    clbits: Sequence[Clbit],
    positions: Mapping[Clbit, int],
) -> Counter[int] | None:
    """Count executed writes through statically known control and definitions."""
    flow = _structured_measurement_flow(operation, clbits, positions)
    if flow is None:
        return None
    measurements, jump = flow
    return measurements if jump is None else None


def _structured_measurement_flow(
    operation: object,
    clbits: Sequence[Clbit],
    positions: Mapping[Clbit, int],
) -> tuple[Counter[int], BreakLoopOp | ContinueLoopOp | None] | None:
    """Track writes and any jump to the enclosing loop along a known path."""
    if type(operation) in (BreakLoopOp, ContinueLoopOp):
        return Counter(), cast(BreakLoopOp | ContinueLoopOp, operation)
    if _is_inactive_control(operation):
        return Counter(), None
    iterations = (
        _for_loop_iterations(operation) if isinstance(operation, ForLoopOp) else 1
    )
    if not iterations:
        return Counter(), None
    is_for = type(operation) is ForLoopOp
    is_constant_while = (
        type(operation) is WhileLoopOp
        and _constant_boolean(cast(WhileLoopOp, operation).condition) is True
    )
    is_constant_branch = False
    if isinstance(operation, (ForLoopOp, BoxOp)) or is_constant_while:
        assert isinstance(operation, ControlFlowOp)
        (body,) = operation.blocks
        check_operands = False
    elif isinstance(operation, (IfElseOp, SwitchCaseOp)):
        selected = _constant_branch_blocks(operation)
        if selected is None:
            return None
        if not selected:
            return Counter(), None
        (body,) = selected
        check_operands = False
        is_constant_branch = True
    else:
        if not clbits or isinstance(
            operation, (ControlFlowOp, BreakLoopOp, ContinueLoopOp, Store)
        ):
            return None
        definition = getattr(operation, "definition", None)
        if not isinstance(definition, QuantumCircuit):
            return None
        body = definition
        check_operands = True
    outside = {
        local: positions[outer]
        for local, outer in zip(body.clbits, clbits, strict=True)
    }
    measurements: Counter[int] = Counter()
    jump = None
    for item in body.data:
        if isinstance(item.operation, Measure):
            measurements[outside[item.clbits[0]]] += 1
        elif item.clbits or isinstance(
            item.operation, (ControlFlowOp, BreakLoopOp, ContinueLoopOp, Store)
        ):
            flow = _structured_measurement_flow(item.operation, item.clbits, outside)
            if flow is None:
                return None
            nested, jump = flow
            measurements.update(nested)
            if jump is not None:
                break
    if is_for:
        if isinstance(jump, BreakLoopOp):
            iterations = 1
        jump = None
    elif is_constant_while:
        if not isinstance(jump, BreakLoopOp):
            # A constant condition alone cannot bound the iteration count.
            return None
        jump = None
    elif jump is not None and not is_constant_branch:
        return None
    # An opaque instruction occupies even its idle formal classical operands
    # in the access queues. Match it by write counts only when all are written.
    if check_operands and measurements.keys() != set(outside.values()):
        return None
    return (
        Counter({bit: count * iterations for bit, count in measurements.items()}),
        jump,
    )


_OrderedClassicalEvent: TypeAlias = tuple[str, object]


def _has_classical_branch_work(operation: IfElseOp) -> bool:
    return any(
        child.clbits
        or isinstance(
            child.operation, (ControlFlowOp, BreakLoopOp, ContinueLoopOp, Store)
        )
        for block in operation.blocks
        for child in block.data
    )


def _local_classical_effects(
    instruction: CircuitInstruction,
    positions: Mapping[Clbit, int],
    register_layouts: set[tuple[int, ...]],
) -> object:
    """Describe the ordered classical effects of a retained store-owning scope."""
    record = _control_record(
        instruction.operation,
        positions,
        classical_args=[positions[bit] for bit in instruction.clbits],
        classical_effects_only=True,
        phase_aware=False,
        record_body_gates=False,
    )
    return _canonical_control_record(
        record, register_layouts, set(), local_store_effects=True
    )


def _ordered_local_accesses(
    instruction: CircuitInstruction, positions: Mapping[Clbit, int]
) -> dict[int, _OrderedClassicalEvent] | None:
    """Prove one primitive write or a retained selector read with quantum branches."""
    operation = instruction.operation
    if isinstance(operation, Measure):
        return {positions[instruction.clbits[0]]: ("measure", None)}
    if not isinstance(operation, IfElseOp):
        if instruction.clbits or isinstance(
            operation, (ControlFlowOp, BreakLoopOp, ContinueLoopOp, Store)
        ):
            return None
        return {}
    if _has_classical_branch_work(operation):
        return None

    selector = _ordered_condition_record(operation.condition, positions)
    if selector is None:
        return None
    return {
        positions[bit]: ("if_else", selector)
        for bit in _executed_classical_accesses(instruction)
    }


def _ordered_condition_record(
    condition: expr.Expr | tuple[Clbit | ClassicalRegister, int],
    positions: Mapping[Clbit, int],
) -> object | None:
    try:
        # Only clbits carry replayable selector state. A typed or captured
        # variable has no binding in this record and falls back to opaque flow.
        record = _classical_condition_record(condition, positions)
    except ValueError:
        return None
    register_layouts = {
        tuple(positions[bit] for bit in register)
        for register in condition_resources(condition).cregs
    }
    return _canonical_selector_record(record, register_layouts, set())


def _different_retained_local_guard(
    instruction: CircuitInstruction,
    positions: Mapping[Clbit, int],
    routed: Sequence[CircuitInstruction],
    unmatched: Mapping[int, deque[int]],
) -> bool:
    """Identify an apparent guard change at the heads of the access queues."""
    operation = instruction.operation
    if type(operation) is not IfElseOp or len(operation.blocks) != 1:
        return False
    expected = _ordered_local_accesses(instruction, positions)
    if not expected:
        return False
    queues = [unmatched.get(bit) for bit in expected]
    first = queues[0]
    if not first or not all(queue and queue[0] == first[0] for queue in queues):
        return False
    item = routed[first[0]]
    candidate = item.operation
    if type(candidate) is not IfElseOp or len(candidate.blocks) != 1:
        return False
    actual = _ordered_local_accesses(item, positions)
    return actual is not None and actual != expected


@dataclass(frozen=True)
class _OrderedScopeAccesses:
    events: dict[int, list[_OrderedClassicalEvent]]
    reads: bool
    writes: bool


def _ordered_scope_step(
    instruction: CircuitInstruction,
    positions: Mapping[Clbit, int],
    *,
    nested_scopes: bool,
) -> _OrderedScopeAccesses | None:
    operation = instruction.operation
    if nested_scopes and (
        type(operation) in (BoxOp, SwitchCaseOp, WhileLoopOp)
        or type(operation) is IfElseOp
        and _has_classical_branch_work(operation)
    ):
        scope = _ordered_retained_scope(instruction, positions)
        if scope is not None and type(operation) is BoxOp:
            return _OrderedScopeAccesses(
                {bit: [("box", tuple(events))] for bit, events in scope.events.items()},
                scope.reads,
                scope.writes,
            )
        return scope
    effects = _ordered_local_accesses(instruction, positions)
    if effects is None:
        return None
    return _OrderedScopeAccesses(
        {bit: [event] for bit, event in effects.items()},
        any(event[0] == "if_else" for event in effects.values()),
        any(event[0] == "measure" for event in effects.values()),
    )


def _ordered_scope_steps(
    body: QuantumCircuit,
    clbits: Sequence[Clbit],
    positions: Mapping[Clbit, int],
    *,
    nested_scopes: bool,
) -> Iterator[_OrderedScopeAccesses | None]:
    outside = {
        local: positions[outer]
        for local, outer in zip(body.clbits, clbits, strict=True)
    }
    for child in body.data:
        yield _ordered_scope_step(child, outside, nested_scopes=nested_scopes)


def _ordered_scope_accesses(
    body: QuantumCircuit,
    clbits: Sequence[Clbit],
    positions: Mapping[Clbit, int],
    *,
    nested_scopes: bool = False,
) -> _OrderedScopeAccesses | None:
    """Describe classical accesses by bit and by their retained scopes."""
    events: dict[int, list[_OrderedClassicalEvent]] = {}
    reads = writes = False
    for step in _ordered_scope_steps(
        body, clbits, positions, nested_scopes=nested_scopes
    ):
        if step is None:
            return None
        for bit, bit_events in step.events.items():
            events.setdefault(bit, []).extend(bit_events)
        reads |= step.reads
        writes |= step.writes
    return _OrderedScopeAccesses(events, reads, writes)


def _ordered_loop_period(
    instruction: CircuitInstruction, positions: Mapping[Clbit, int]
) -> tuple[int, dict[int, list[_OrderedClassicalEvent]]] | None:
    """Describe the ordered classical events of one static loop iteration."""
    operation = instruction.operation
    if not isinstance(operation, ForLoopOp) or not (
        iterations := _for_loop_iterations(operation)
    ):
        return None
    period = _ordered_scope_accesses(operation.blocks[0], instruction.clbits, positions)
    return (iterations, period.events) if period is not None and period.reads else None


def _ordered_loop_index_set(
    operation: ForLoopOp,
) -> dict[str, int] | tuple[int, ...] | None:
    """Canonicalize the executed integers without expanding a compact range."""
    index_set = operation.params[0]
    if not isinstance(index_set, range):
        try:
            index_set = tuple(map(operator.index, index_set))
        except TypeError:
            return None
        if len(index_set) > 1:
            start = index_set[0]
            step = index_set[1] - start
            if step and all(
                value == start + offset * step for offset, value in enumerate(index_set)
            ):
                index_set = range(start, start + len(index_set) * step, step)
    return _loop_values(index_set)


def _check_retained_loop_indices(source: ForLoopOp, actual: ForLoopOp) -> None:
    if _ordered_loop_index_set(source) != _ordered_loop_index_set(actual):
        raise ValueError(
            "a retained local for loop has a different iteration index set"
        )


def _ordered_retained_scope(
    instruction: CircuitInstruction, positions: Mapping[Clbit, int]
) -> _OrderedScopeAccesses | None:
    """Prove classical accesses in retained boxes, branches and loops."""
    operation = instruction.operation
    if isinstance(operation, BoxOp):
        return _ordered_scope_accesses(
            operation.blocks[0], instruction.clbits, positions, nested_scopes=True
        )
    if isinstance(operation, ForLoopOp):
        if not (values := _ordered_loop_index_set(operation)):
            return None
        period = _ordered_scope_accesses(
            operation.blocks[0], instruction.clbits, positions, nested_scopes=True
        )
        if period is None:
            return None
        return _OrderedScopeAccesses(
            {
                bit: [("for_loop", (values, tuple(events)))]
                for bit, events in period.events.items()
            },
            period.reads,
            period.writes,
        )
    if isinstance(operation, (IfElseOp, WhileLoopOp)):
        if (
            isinstance(operation, IfElseOp)
            and not _has_classical_branch_work(operation)
            or not condition_resources(operation.condition).clbits
        ):
            return None
        selector = _ordered_condition_record(operation.condition, positions)
        if isinstance(operation, IfElseOp):
            name = "if_else"
            cases: list[list[int | None]] = [[1], [0]]
        else:
            name = "while_loop"
            cases = [[1]]
    elif isinstance(operation, SwitchCaseOp):
        name = "switch_case"
        target = expr.lift(operation.target)
        if not any(_expression_classical_bits(target)):
            return None
        try:
            record = _classical_expression_record(target, positions, ())
            layouts = {
                tuple(positions[bit] for bit in variable.var)
                for variable in expr.iter_vars(target)
                if isinstance(variable.var, ClassicalRegister)
            }
        except (KeyError, ValueError):
            return None
        selector = _canonical_selector_record(record, layouts, set())
        normalized = _canonical_switch_cases(
            [
                [None if label is CASE_DEFAULT else int(label) for label in labels]
                for labels, _ in operation.cases_specifier()
            ],
            selector,
        )
        assert isinstance(normalized, list)
        cases = normalized
    else:
        return None
    if selector is None:
        return None
    branches = []
    for block in operation.blocks:
        branch = _ordered_scope_accesses(
            block, instruction.clbits, positions, nested_scopes=True
        )
        if branch is None:
            return None
        branches.append(branch)
    if isinstance(operation, IfElseOp) and len(branches) == 1:
        branches.append(_OrderedScopeAccesses({}, False, False))
    # Switch cases are selected by label, irrespective of their grouped spelling
    # or the order in which disjoint cases are declared.
    arms = sorted(
        (
            (label, branch)
            for group, branch in zip(cases, branches, strict=True)
            for label in group
        ),
        key=lambda arm: (arm[0] is None, arm[0] or 0),
    )
    events: dict[int, list[_OrderedClassicalEvent]] = {
        bit: [
            (
                name,
                (
                    selector,
                    tuple(
                        (label, tuple(branch.events.get(bit, ())))
                        for label, branch in arms
                    ),
                ),
            )
        ]
        for bit in (
            positions[clbit] for clbit in _executed_classical_accesses(instruction)
        )
    }
    return _OrderedScopeAccesses(
        events, True, any(branch.writes for branch in branches)
    )


def _routed_ordered_scope_accesses(
    instruction: CircuitInstruction,
    positions: Mapping[Clbit, int],
    routed: Sequence[CircuitInstruction],
    unmatched: Mapping[int, deque[int]],
) -> tuple[list[int], Counter[int]] | None:
    """Check a retained scope with both selector reads and primitive writes."""
    expected = _ordered_retained_scope(instruction, positions)
    if expected is None or not (expected.reads and expected.writes):
        return None
    queues = [unmatched.get(bit) for bit in expected.events]
    first = queues[0]
    kind = next(
        control
        for control in (BoxOp, ForLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp)
        if isinstance(instruction.operation, control)
    )
    if kind is ForLoopOp and not any(
        queue and isinstance(routed[queue[0]].operation, ForLoopOp) for queue in queues
    ):
        # An unrolled loop has no retained event to compare.
        return None
    if not (
        first
        and all(queue and queue[0] == first[0] for queue in queues)
        and isinstance(routed[first[0]].operation, kind)
        and _ordered_retained_scope(routed[first[0]], positions) == expected
    ):
        raise ValueError(
            f"a routed local {instruction.operation.name} has different classical accesses"
        )
    for queue in queues:
        assert queue
        queue.popleft()
    return list(expected.events), Counter()


def _routed_ordered_loop_accesses(
    instruction: CircuitInstruction,
    positions: Mapping[Clbit, int],
    routed: Sequence[CircuitInstruction],
    unmatched: Mapping[int, deque[int]],
) -> tuple[list[int], Counter[int]] | None:
    """Match a retained loop or its ordered reads and writes, bit by bit."""
    expected = _ordered_loop_period(instruction, positions)
    if expected is None:
        retained = _routed_ordered_scope_accesses(
            instruction, positions, routed, unmatched
        )
        if retained is not None:
            return retained
        return _routed_unrolled_scope_accesses(
            instruction, positions, routed, unmatched
        )
    iterations, period = expected
    queues = [unmatched.get(bit) for bit in period]
    first = queues[0]
    if first and isinstance(candidate := routed[first[0]].operation, ForLoopOp):
        if not all(queue and queue[0] == first[0] for queue in queues) or (
            _ordered_loop_period(routed[first[0]], positions) != expected
        ):
            raise ValueError(
                "a retained local for loop has a different classical access order"
            )
        source = instruction.operation
        assert isinstance(source, ForLoopOp)
        _check_retained_loop_indices(source, candidate)
        for queue in queues:
            assert queue
            queue.popleft()
        return list(period), Counter()

    accesses: list[int] = []
    primitive: Counter[int] = Counter()
    actual: dict[int, dict[int, _OrderedClassicalEvent] | None] = {}
    for bit, events in period.items():
        queue = unmatched.get(bit)
        length = len(events) * iterations
        if queue is None or len(queue) < length:
            raise ValueError(
                "an unrolled local for loop is missing an ordered access to "
                f"classical bit {bit}"
            )
        for offset in range(length):
            index = queue[0]
            if index not in actual:
                actual[index] = _ordered_local_accesses(routed[index], positions)
            effects = actual[index]
            if effects is None or effects.get(bit) != events[offset % len(events)]:
                raise ValueError(
                    "an unrolled local for loop has a different classical access "
                    f"order on bit {bit}"
                )
            queue.popleft()
            accesses.append(bit)
            if isinstance(routed[index].operation, Measure):
                primitive[bit] += 1
    return accesses, primitive


def _routed_unrolled_scope_accesses(
    instruction: CircuitInstruction,
    positions: Mapping[Clbit, int],
    routed: Sequence[CircuitInstruction],
    unmatched: Mapping[int, deque[int]],
) -> tuple[list[int], Counter[int]] | None:
    """Match a static loop unrolled with its inner classical scopes intact."""
    operation = instruction.operation
    assert isinstance(operation, ForLoopOp)
    if not (iterations := _for_loop_iterations(operation)):
        return None
    period = []
    for step in _ordered_scope_steps(
        operation.blocks[0], instruction.clbits, positions, nested_scopes=True
    ):
        if step is None:
            return None
        if step.events:
            period.append(step)
    if not (any(step.reads for step in period) and any(step.writes for step in period)):
        return None

    accesses: list[int] = []
    primitive: Counter[int] = Counter()
    for _ in range(iterations):
        for step in period:
            queues = [unmatched.get(bit) for bit in step.events]
            first = queues[0]
            # The occurrence must be the same on every bit used by this scope.
            # Otherwise, fragments of different conditionals could stand in for
            # one source conditional that reads its guard just once.
            if not (
                first
                and all(queue and queue[0] == first[0] for queue in queues)
                and _ordered_scope_step(routed[first[0]], positions, nested_scopes=True)
                == step
            ):
                raise ValueError(
                    "an unrolled local for loop has different scoped classical accesses"
                )
            if isinstance(routed[first[0]].operation, Measure):
                primitive.update(step.events.keys())
            for queue in queues:
                assert queue
                queue.popleft()
            accesses.extend(step.events)
    return accesses, primitive


def _routed_structured_accesses(
    instruction: CircuitInstruction,
    positions: Mapping[Clbit, int],
    routed: Sequence[CircuitInstruction],
    unmatched: Mapping[int, deque[int]],
) -> tuple[list[int], Counter[int]] | None:
    """Match emitted access events and count primitive measurements."""
    operation = instruction.operation
    if not isinstance(
        operation, (BoxOp, ForLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp)
    ):
        return None
    measurements = _structured_measurement_counts(
        operation, instruction.clbits, positions
    )
    if not measurements:
        if isinstance(operation, ForLoopOp):
            return _routed_ordered_loop_accesses(
                instruction, positions, routed, unmatched
            )
        return _routed_ordered_scope_accesses(instruction, positions, routed, unmatched)

    queues = [unmatched.get(bit) for bit in measurements]
    first = queues[0]
    candidate = (
        routed[first[0]]
        if first and all(queue and queue[0] == first[0] for queue in queues)
        else None
    )
    is_box = isinstance(operation, BoxOp)
    retains_scope = candidate is not None and (
        (is_box and isinstance(candidate.operation, BoxOp))
        or (
            type(operation) in (IfElseOp, SwitchCaseOp, WhileLoopOp)
            and type(candidate.operation) is type(operation)
        )
    )
    if is_box or retains_scope:
        # The retained scope remains one access event across its classical
        # wires. Check its measurements together.
        actual = None
        if candidate is not None and retains_scope:
            actual = _structured_measurement_counts(
                candidate.operation, candidate.clbits, positions
            )
        if actual is None or measurements - actual:
            raise _MissingLocalMeasurement(
                f"a routed local {operation.name} is missing a mapped measurement"
            )
        if actual != measurements:
            raise ValueError(
                f"a routed local {operation.name} has an unexpected measurement"
            )
        for queue in queues:
            assert queue
            queue.popleft()
        return list(measurements), Counter()

    # Consume each routed event on each bit exactly once. A retained loop or
    # instruction can perform several writes while remaining one ordered event.
    accesses = []
    primitive: Counter[int] = Counter()
    inner_counts: dict[int, Counter[int] | None] = {}
    if (
        candidate is not None
        and isinstance(operation, ForLoopOp)
        and isinstance(paired := candidate.operation, ForLoopOp)
        and _for_loop_iterations(paired) == _for_loop_iterations(operation)
    ):
        assert first
        inner_counts[first[0]] = _structured_measurement_counts(
            paired, candidate.clbits, positions
        )
        # Pair entire retained occurrences only. An unrolled source may
        # emit several shorter loops or individual measurement events.
        if inner_counts[first[0]] == measurements:
            _check_retained_loop_indices(operation, paired)
    for bit, remaining in measurements.items():
        queue = unmatched.get(bit)
        while remaining and queue:
            index = queue[0]
            item = routed[index]
            if isinstance(item.operation, Measure):
                count = 1
                primitive[bit] += 1
            else:
                if index not in inner_counts:
                    inner_counts[index] = _structured_measurement_counts(
                        item.operation, item.clbits, positions
                    )
                writes = inner_counts[index]
                count = 0 if writes is None else writes[bit]
            if not 0 < count <= remaining:
                break
            queue.popleft()
            accesses.append(bit)
            remaining -= count
        if remaining:
            scope = (
                "an unrolled local for loop"
                if isinstance(operation, ForLoopOp)
                else f"a routed local {operation.name}"
            )
            raise _MissingLocalMeasurement(
                f"{scope} is missing a mapped measurement into classical bit {bit}"
            )
    return accesses, primitive


def _routed_classical_accesses(
    operation: Any,
    clbits: list[int],
    routed: Sequence[CircuitInstruction],
    unmatched: Mapping[int, deque[int]],
) -> list[int]:
    """Account for the classical accesses of one source instruction occurrence."""
    if not clbits:
        return clbits
    standard = (
        operation.name in _standard_operation_names()
        and not is_standard_namesake(operation)
    )
    if not (standard or isinstance(operation, ControlFlowOp)):
        definition = getattr(operation, "definition", None)
        if isinstance(definition, QuantumCircuit):
            queues = [unmatched.get(bit) for bit in clbits]
            first = queues[0]
            survives = False
            if first and all(queue and queue[0] == first[0] for queue in queues):
                candidate = routed[first[0]].operation
                survives = (
                    _operation_signature(operation) == _operation_signature(candidate)
                    and operation == candidate
                )
                if survives and operation.label != candidate.label:
                    # A wrapper that only declares classical bits can disappear
                    # entirely from these queues. Its label distinguishes it
                    # from the same wrapper still present later in the program.
                    survives = any(
                        _executed_classical_accesses(item) for item in definition.data
                    )
            if not survives:
                positions = dict(zip(definition.clbits, clbits, strict=True))
                accesses: list[int] = []
                for inner in definition.data:
                    inner_bits = [
                        positions[bit] for bit in _executed_classical_accesses(inner)
                    ]
                    accesses.extend(
                        _routed_classical_accesses(
                            inner.operation, inner_bits, routed, unmatched
                        )
                    )
                return accesses

    for bit in clbits:
        if queue := unmatched.get(bit):
            queue.popleft()
    return clbits


@cache
def _standard_operation_names() -> frozenset[str]:
    """Names of the operations Qiskit defines as standard."""
    from qiskit.circuit.library import get_standard_gate_name_mapping

    return frozenset(get_standard_gate_name_mapping())


def _remote_operands(
    ordinal: int,
    op: RemoteOp,
    source_qpus: Sequence[int],
    marker_qubits: Mapping[tuple[int, int], list[int]],
) -> list[int]:
    """Rebuild a remote operation's operands from the markers that name them.

    :func:`split_into_qpus` emits one marker per participating QPU, over that
    QPU's operands in operand order. Walking the operation's operand-to-QPU
    sequence and taking each QPU's marked qubits in turn therefore recovers the
    whole operand list -- including the third and later operands of a wide
    operation, which the two-endpoint manifest does not name.

    The markers are also the only record of where routing left each operand, so
    the manifest's own endpoints are checked against them: a manifest paired
    with programs it was not written for names the wrong qubits, and that is a
    mistake worth reporting rather than merging.
    """
    operands = _marked_operands(
        ordinal,
        source_qpus,
        {qpu: marker_qubits[(ordinal, qpu)] for qpu in dict.fromkeys(source_qpus)},
    )

    # A manifest rebuilt from JSON holds lists where split_into_qpus holds tuples.
    named = _validate_manifest_pairs(op.operands, label="operands")
    if named and named != list(zip(source_qpus, operands)):
        raise ValueError(
            f"remote operation {ordinal} names operands {named}, but "
            f"the programs put them on {list(zip(source_qpus, operands))}; the "
            "manifest does not match these programs"
        )

    leading: dict[int, int] = {}
    for position, qpu in enumerate(source_qpus):
        leading.setdefault(qpu, operands[position])
    for named_qpu, named_qubit, field in (
        (op.qpu0, op.q0_phys, "q0_phys"),
        (op.qpu1, op.q1_phys, "q1_phys"),
    ):
        named_qubit = _validate_manifest_int(named_qubit, label=field)
        marked_qubit = leading.get(named_qpu)
        if marked_qubit != named_qubit:
            raise ValueError(
                f"remote operation {ordinal} names {field}={named_qubit} on QPU "
                f"{named_qpu}, but the programs put that operand on "
                f"{marked_qubit}; the manifest does not match these programs"
            )

    return operands


def _marked_operands(
    ordinal: int, source_qpus: Sequence[int], marker_qubits: Mapping[int, list[int]]
) -> list[int]:
    """Read the operands before each marker's optional ordering qubit."""
    for qpu, used in Counter(source_qpus).items():
        width = len(marker_qubits[qpu])
        if used <= width <= used + 1:
            continue
        sizing = "fewer" if width < used else "more"
        raise ValueError(
            f"the marker for remote operation {ordinal} on QPU {qpu} names "
            f"{width} qubits, {sizing} than the operation uses there"
        )
    by_qpu = {qpu: iter(qubits) for qpu, qubits in marker_qubits.items()}
    return [next(by_qpu[qpu]) for qpu in source_qpus]


def _local_routing_permutation(
    local_routed: Mapping[int, QuantumCircuit],
    arch: MultiQPUArchitecture,
    *,
    declared: Sequence[int] | None = None,
) -> list[int]:
    """Get the full local-routing permutation in physical wire order."""
    return _local_routing_positions(local_routed, arch, declared=declared)[1]


def _checked_qasm_routing_layout(
    value: object, width: int
) -> tuple[list[int], list[int]]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("invalid OpenQASM local routing layout")
    initial, final = value
    if (
        not isinstance(initial, list)
        or not isinstance(final, list)
        or len(initial) != len(final)
        or len(initial) < width
        or any(type(position) is not int for position in (*initial, *final))
        or set(initial) != set(range(len(initial)))
        or set(final) != set(initial)
    ):
        raise ValueError("invalid OpenQASM local routing layout")
    return initial, final


def _attach_qasm_routing_layout(circuit: QuantumCircuit, source: str) -> QuantumCircuit:
    """Recover an explicit placement note carried by an exported QPU program."""
    header, _, rest = source.partition("\n")
    if header.rstrip("\r") != "OPENQASM 3.0;":
        return circuit
    comment, _, rest = rest.partition("\n")
    if comment.startswith(_QASM_COORDINATED_INPUTS):
        comment, _, rest = rest.partition("\n")
    if not comment.startswith(_QASM_ROUTING_LAYOUT):
        return circuit
    payload = comment.removeprefix(_QASM_ROUTING_LAYOUT)
    if not payload.startswith(" ") or rest.startswith(_QASM_ROUTING_LAYOUT):
        raise ValueError("invalid OpenQASM local routing layout")
    try:
        value = json.loads(payload)
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid OpenQASM local routing layout") from exc
    _checked_qasm_routing_layout(value, circuit.num_qubits)
    circuit.metadata[_QASM_ROUTING_LAYOUT_KEY] = value
    return circuit


def _with_qasm_routing_layout(
    text: str, circuit: QuantumCircuit, qpu: int | None
) -> str:
    """Keep routed positions that cannot be inferred on reload."""
    layout = _nonidentity_qasm_routing_layout(circuit, qpu)
    if layout is None:
        return text
    _checked_qasm_routing_layout(list(layout), circuit.num_qubits)
    header, _, body = text.partition("\n")
    inputs, _, rest = body.partition("\n")
    if inputs.startswith(_QASM_COORDINATED_INPUTS):
        header, body = f"{header}\n{inputs}", rest
    payload = json.dumps(layout, separators=(",", ":"))
    return f"{header}\n{_QASM_ROUTING_LAYOUT} {payload}\n{body}"


def _nonidentity_qasm_routing_layout(
    circuit: QuantumCircuit, qpu: int | None
) -> tuple[list[int], list[int]] | None:
    layout = _local_program_routing_positions(circuit, qpu)
    if layout is not None:
        initial, final = layout
        if initial != final or initial != list(range(len(initial))):
            return layout
    return None


def _local_program_routing_positions(
    circuit: QuantumCircuit, qpu: int | None
) -> tuple[list[int], list[int]] | None:
    recorded = (
        _checked_qasm_routing_layout(
            circuit.metadata[_QASM_ROUTING_LAYOUT_KEY], circuit.num_qubits
        )
        if _QASM_ROUTING_LAYOUT_KEY in circuit.metadata
        else None
    )
    layout = circuit.layout
    if layout is None:
        return recorded
    location = "" if qpu is None else f" for QPU {qpu}"
    try:
        origins = layout.initial_index_layout(filter_ancillas=False)
        if (
            getattr(layout, "_output_qubit_list", None) is None
            and getattr(layout, "_input_qubit_count", None) is None
            and getattr(layout, "final_layout", None) is None
            and origins == list(range(circuit.num_qubits))
        ):
            # The importer supplies an identity layout only to mark physical wires.
            return recorded
        positions = layout.final_index_layout(filter_ancillas=False)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"routing layout{location} must describe every program wire"
        ) from exc
    if len(origins) != circuit.num_qubits or len(positions) != circuit.num_qubits:
        raise ValueError(f"routing layout{location} must describe every program wire")
    if recorded is not None and recorded != (origins, positions):
        raise ValueError(
            f"recorded routing layout disagrees with the live layout{location}"
        )
    return origins, positions


def _local_routing_positions(
    local_routed: Mapping[int, QuantumCircuit],
    arch: MultiQPUArchitecture,
    *,
    declared: Sequence[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Get the starting and ending physical positions of each source wire."""
    initial = list(range(arch.n_phys))
    if declared is None:
        final = initial.copy()
    else:
        final = [
            _validate_manifest_int(value, label="routing_permutation position")
            for value in _validate_manifest_sequence(
                declared, label="routing_permutation"
            )
        ]
        if len(final) != arch.n_phys:
            raise ValueError("routing_permutation must name every physical qubit")
        for qpu, block in enumerate(arch.all_blocks()):
            qubits = block.compute + block.comm
            if {final[phys] for phys in qubits} != set(qubits):
                raise ValueError(
                    f"routing_permutation for QPU {qpu} must permute its own block"
                )

    for qpu, routed in local_routed.items():
        layout = _local_program_routing_positions(routed, qpu)
        if layout is None:
            continue
        origins, positions = layout
        block = arch.block_of_qpu(qpu)
        physical_qubits = block.compute + block.comm
        starting_qubits = [
            origins[phys] if phys < len(origins) else phys for phys in physical_qubits
        ]
        routed_qubits = [
            positions[phys] if phys < len(positions) else phys
            for phys in physical_qubits
        ]
        if set(starting_qubits) != set(physical_qubits):
            raise ValueError(
                f"initial routing layout for QPU {qpu} must permute its own block"
            )
        if set(routed_qubits) != set(physical_qubits):
            raise ValueError(f"routing layout for QPU {qpu} must permute its own block")
        for before, after in zip(physical_qubits, starting_qubits, strict=True):
            initial[before] = after
        if declared is None:
            for before, after in zip(physical_qubits, routed_qubits, strict=True):
                final[before] = after
        elif routed_qubits != [final[phys] for phys in physical_qubits]:
            kind = "recorded" if _QASM_ROUTING_LAYOUT_KEY in routed.metadata else "live"
            raise ValueError(
                f"routing_permutation disagrees with the {kind} layout for QPU {qpu}"
            )
    return initial, final


def _append_layout_restoration(circuit: QuantumCircuit, final: list[int]) -> None:
    """Undo the physical wire permutation with swaps."""
    holder = [0] * len(final)
    for source, destination in enumerate(final):
        holder[destination] = source
    for target in range(len(final)):
        source = final[target]
        if source != target:
            circuit.swap(target, source)
            holder[target], holder[source] = holder[source], holder[target]
            final[holder[target]], final[holder[source]] = target, source


def _group_qubits_by_qpu_in_operand_order(
    qubits: list[int], qpus: list[int]
) -> tuple[tuple[int, ...], dict[int, list[int]]]:
    """Return participating QPUs and per-QPU qubits preserving operand order."""
    if len(qubits) != len(qpus):
        raise ValueError("qubits and qpus must have the same length")
    qpu_order = tuple(dict.fromkeys(qpus))
    qpu_qubits: dict[int, list[int]] = {}
    for q, qpu in zip(qubits, qpus, strict=True):
        qpu_qubits.setdefault(qpu, []).append(q)
    return qpu_order, qpu_qubits


def _local_cargs_for_qpu(
    local: dict[int, QuantumCircuit], qpu: int, cargs_idx: list[int]
) -> list[Any]:
    """Map source-circuit clbit indices into the target local QPU circuit."""
    if not cargs_idx:
        return []
    qpu_clbits = local[qpu].clbits
    return [qpu_clbits[i] for i in cargs_idx]


def _fresh_register_name(preferred: str, taken: Iterable[str]) -> str:
    """Return ``preferred``, or the first ``preferred_<n>`` not in ``taken``.

    QuPort adds registers of its own beside a circuit's classical registers,
    and Qiskit refuses two registers of one name, so a user's register that
    happens to be called ``q`` or ``cat`` must not stop the build.
    """
    names = set(taken)
    if preferred not in names:
        return preferred
    suffix = 1
    while f"{preferred}_{suffix}" in names:
        suffix += 1
    return f"{preferred}_{suffix}"


def _captured_variable_uses(
    circuit: QuantumCircuit, variables: set[expr.Var]
) -> set[expr.Var] | None:
    """Find captures read or written by classical effects that replay records."""
    used: set[expr.Var] = set()
    pending = [circuit]
    while pending:
        for item in pending.pop().data:
            operation = item.operation
            references = (
                *getattr(operation, "params", ()),
                getattr(operation, "condition", None),
                getattr(operation, "target", None),
                getattr(operation, "duration", None),
            )
            references_captures = {
                variable
                for reference in references
                if isinstance(reference, expr.Expr)
                for variable in expr.iter_vars(reference)
                if variable in variables
            }
            if references_captures and not isinstance(
                operation, (Store, IfElseOp, WhileLoopOp, SwitchCaseOp)
            ):
                return None
            used.update(references_captures)
            if isinstance(operation, ControlFlowOp):
                pending.extend(operation.blocks)
            elif isinstance(
                definition := getattr(operation, "_definition", None), QuantumCircuit
            ):
                # An opaque definition can use a capture even when its call
                # has no explicit expression operand.
                if not variables.isdisjoint(definition.iter_captured_vars()):
                    return None
    return used


def reject_classical_storage(circuit: QuantumCircuit, *, what: str) -> None:
    """Validate classical storage and the scope of owned runtime variables."""

    def visit(
        scope: QuantumCircuit,
        bound: tuple[expr.Var, ...],
        index: expr.Var | None,
        owner: CircuitInstruction | None,
        ancestor_vars: tuple[expr.Var, ...],
        initialized: set[expr.Var],
        *,
        exit_operands: bool = False,
    ) -> None:
        inputs = () if index is None else (index,)
        local_vars = (
            tuple(scope.iter_declared_vars()) if scope.num_declared_vars else ()
        )
        captures = {var for var in scope.iter_captured_vars() if var not in bound}
        if (
            (bool(local_vars) and owner is None)
            or scope.num_stretches
            or tuple(scope.iter_input_vars()) != inputs
            or not captures.issubset(ancestor_vars)
        ):
            raise ValueError(
                f"{what} does not support circuits with classical variables or stretches"
            )
        if captures:
            used = _captured_variable_uses(scope, captures)
            if used is None or (captures - used and not exit_operands):
                raise ValueError(
                    f"{what} cannot match the effects of captured classical variables"
                )
            if not used.issubset(initialized):
                raise ValueError(
                    f"{what} requires captured classical variables to be initialized "
                    "before entering their descendant scope"
                )
        if local_vars and owner is not None:
            if any(
                not isinstance(var.type, (types.Bool, types.Uint)) for var in local_vars
            ):
                raise ValueError(
                    f"{what} supports only Boolean and unsigned local classical variables"
                )
            if not _has_store(owner.operation, executed_only=True):
                raise ValueError(
                    f"{what} requires local classical variables to belong to a control "
                    "instruction with an executed store"
                )
        visible_locals = (*ancestor_vars, *local_vars)
        initialized_here = initialized.copy()
        for instruction in scope.data:
            operation = instruction.operation
            if isinstance(operation, Store):
                target = operation.lvalue
                if isinstance(target, expr.Index):
                    target = target.target
                if not (
                    isinstance(target, expr.Var)
                    and (
                        isinstance(target.var, (Clbit, ClassicalRegister))
                        or target in local_vars
                        or target in captures
                    )
                ):
                    raise ValueError(
                        f"{what} requires a classical store to target existing bits "
                        "or variables owned by the same control event"
                    )
                if target in visible_locals:
                    dependencies = set(expr.iter_vars(operation.rvalue))
                    if isinstance(operation.lvalue, expr.Index):
                        dependencies.update(expr.iter_vars(operation.lvalue.index))
                    if dependencies.intersection(visible_locals) - initialized_here:
                        if target in captures:
                            raise ValueError(
                                f"{what} requires a store to a captured classical "
                                "variable to read initialized variables"
                            )
                        initialized_here.discard(target)
                    elif isinstance(operation.lvalue, expr.Var):
                        initialized_here.add(target)
            if isinstance(operation, ControlFlowOp):
                owned = _typed_loop_index(operation)
                visible = bound if owned is None else (*bound, owned)
                # Loop exit repair captures a local variable solely to carry
                # its ordering dependency into the jump's containing blocks.
                carries_exit_operands = (
                    bool(visible_locals)
                    and any(block.num_captured_vars for block in operation.blocks)
                    and _may_exit_control_scope(operation)
                )
                for block in operation.blocks:
                    visit(
                        block,
                        visible,
                        owned,
                        instruction if owner is None else owner,
                        visible_locals,
                        initialized_here,
                        exit_operands=carries_exit_operands,
                    )

    visit(circuit, (), None, None, (), set())


def _new_local_circuit(mapped: QuantumCircuit, n_phys: int) -> QuantumCircuit:
    """Create an empty per-QPU circuit mirroring the source's classical layout.

    The circuit spans every physical qubit so physical indices stay usable
    directly as qubit positions.

    Its classical side reuses the *source* circuit's clbits and registers rather
    than allocating a fresh anonymous one.  Operations that carry a
    register-valued condition (``if_else``, ``while_loop``, ``switch_case``, and
    legacy ``c_if``) reference the registers of the circuit they came from, so a
    local circuit built with its own register leaves those references dangling
    and Qiskit cannot convert the result to a DAG.
    """
    name = _fresh_register_name("q", (creg.name for creg in mapped.cregs))
    circuit = QuantumCircuit(QuantumRegister(n_phys, name))
    if mapped.clbits:
        circuit.add_bits(mapped.clbits)
    for creg in mapped.cregs:
        circuit.add_register(creg)
    return circuit


#: The QPU whose program carries the instructions that act on no qubit.
_QPU_WITHOUT_QUBITS = 0


def split_into_qpus(
    mapped: QuantumCircuit, arch: MultiQPUArchitecture
) -> DistributedProgram:
    """Split a *mapped* circuit (physical qubits) into per-QPU circuits.

    Notes
    -----
    - This does not *implement* teleportation/entanglement swapping; it produces a program
      representation where inter-QPU gates are extracted as `RemoteOp` events.
    - Local circuits include 1Q and intra-QPU 2Q operations.
    - For remote ops, local circuits will include barriers on the involved QPUs to make
      synchronization explicit for downstream schedulers.
    - An instruction acting on no qubit, such as a condition whose body is empty, goes
      to QPU 0's program only, so it still runs once. So does the circuit's global
      phase.
    """
    mapped = _packed_operand_view(mapped)
    reject_classical_storage(mapped, what="split_into_qpus")
    _reject_unscoped_loop_exits(mapped)
    if mapped.num_parameters:
        # Local programs and live manifest bodies retain nested operations.
        # Detach them from a caller that may bind the mapped circuit later.
        mapped = _detach_parameterized_blocks(mapped)
    n_qpus = arch.cfg.n_qpus
    local: dict[int, QuantumCircuit] = {}
    # Create per-QPU circuits with the full physical register for clarity.
    # (You may later shrink them to only used qubits.)
    for q in range(n_qpus):
        local[q] = _new_local_circuit(mapped, arch.n_phys)
    # The phase belongs to no qubit, so it goes with the instructions that act
    # on none, and the programs' phases still add up to the circuit's.
    local[_QPU_WITHOUT_QUBITS].global_phase = mapped.global_phase

    remote_ops: list[RemoteOp] = []
    # Barriers emitted per QPU so far.  A remote operation records where its own
    # marker sits in this sequence, because an emitted QASM program carries no
    # labels and a routed program may list its barriers in a different order.
    barriers_emitted = [0] * n_qpus

    def emit_marker(qpu: int, operands: Sequence[int], label: str) -> None:
        """Mark a remote operation on ``qpu``, ordered against its other markers.

        A marker naming only the operation's own operand does not order itself
        against the QPU's *other* remote operations, so local routing is free to
        emit two of them in the opposite order -- and the local gates it then
        interleaves can tie those markers together in that order, leaving the
        per-QPU programs demanding an execution no schedule satisfies. Remote
        operations are synchronization points with other QPUs, so their program
        order is not the transpiler's to choose.

        Each marker therefore also names the qubit the QPU's previous marker
        sat on, which puts an edge between the two in the local DAG and, by
        transitivity, keeps every marker on this QPU in program order. Naming
        one extra qubit is the smallest constraint that does so; a marker over
        the whole block would order the QPU's local gates against every remote
        operation as well.

        The operation's own operands come first, in operand order, so a reader
        recovers them by position; the ordering qubit follows them.
        """
        marked = list(operands)
        previous = last_marker_qubit[qpu]
        if previous is not None and previous not in marked:
            marked.append(previous)
        local[qpu].barrier(*marked, label=label)
        barriers_emitted[qpu] += 1
        last_marker_qubit[qpu] = operands[0]

    # The qubit each QPU's most recent remote marker sat on, threaded through
    # the next one so the local DAG keeps them in order.
    last_marker_qubit: list[int | None] = [None] * n_qpus

    def append_local(qpu: int, op: Any, qargs: list[Any], cargs: list[Any]) -> None:
        """Append a local operation, counting any barriers nested inside it."""
        local[qpu].append(op, qargs, cargs)
        barriers_emitted[qpu] += _barrier_statements(op)

    qindex = {q: i for i, q in enumerate(mapped.qubits)}
    cindex = {c: i for i, c in enumerate(mapped.clbits)}
    declarations = _qasm_clbit_declarations(mapped)
    phase_names = cache(partial(_qasm_phase_input_names, mapped))

    def describe_control(
        instruction: CircuitInstruction, wires: list[tuple[int, int]] | None
    ) -> dict[str, Any] | None:
        operation = instruction.operation
        if not isinstance(operation, ControlFlowOp):
            return _control_record(
                operation, cindex, wires=wires, phase_names=phase_names
            )
        accesses = _declared_classical_accesses(instruction, declarations)
        if not instruction.clbits and not accesses:
            return _control_record(
                operation, cindex, wires=wires, phase_names=phase_names
            )
        classical_args = [declarations[bit] for bit in instruction.clbits]
        classical_slots = {bit: slot for slot, bit in enumerate(classical_args)}
        control = _control_record(
            operation,
            declarations,
            wires=wires,
            classical_args=classical_args,
            classical_slots=classical_slots,
            classical_accesses_only=True,
            phase_names=phase_names,
        )
        assert control is not None
        control["classical_accesses"] = accesses
        control["source_clbits"] = list(
            zip(
                (cindex[bit] for bit in instruction.clbits), classical_args, strict=True
            )
        )
        return control

    phase_indexing = isinstance(mapped.global_phase, ParameterExpression) or any(
        _is_qasm_scalar_gate(item.operation) for item in mapped.data
    )
    scalar_gates_before = 0
    for idx, inst in enumerate(mapped.data):
        cargs_idx = [cindex[c] for c in inst.clbits]
        op = inst.operation
        qs = [qindex[q] for q in inst.qubits]

        if not qs:
            if _is_qasm_scalar_gate(op):
                scalar_gates_before += 1
            if _is_barrier(op):
                for qpu, block in enumerate(arch.all_blocks()):
                    local[qpu].barrier(*(block.compute + block.comm))
                    barriers_emitted[qpu] += 1
            else:
                # No QPU owns an instruction without qubits, but it must still
                # run exactly once: a copy per program would apply it once per
                # QPU. QPU 0 takes it, as reassembly expects.
                append_local(
                    _QPU_WITHOUT_QUBITS,
                    op,
                    [],
                    _local_cargs_for_qpu(local, _QPU_WITHOUT_QUBITS, cargs_idx),
                )
            continue

        op_qpus = [arch.qpu_of_phys(q) for q in qs]

        if _is_barrier(op):
            qpu_order, qpu_qubits_barrier = _group_qubits_by_qpu_in_operand_order(
                qs, op_qpus
            )
            for qpu in qpu_order:
                local[qpu].barrier(*qpu_qubits_barrier[qpu])
                barriers_emitted[qpu] += 1
            continue

        source_operands = tuple(qs) if isinstance(op, ControlFlowOp) else ()
        wires = (
            [(phys, slot) for slot, phys in enumerate(source_operands)]
            if source_operands
            else None
        )
        index_without_phases = idx - scalar_gates_before if phase_indexing else None

        if len(qs) == 1:
            qpu = op_qpus[0]
            append_local(
                qpu,
                op,
                [local[qpu].qubits[qs[0]]],
                _local_cargs_for_qpu(local, qpu, cargs_idx),
            )

        elif len(qs) == 2:
            q0, q1 = qs
            qpu0, qpu1 = op_qpus
            if qpu0 == qpu1:
                append_local(
                    qpu0,
                    op,
                    [local[qpu0].qubits[q0], local[qpu0].qubits[q1]],
                    _local_cargs_for_qpu(local, qpu0, cargs_idx),
                )
            else:
                definition, unitary_body, unitary_matrix = (
                    _remote_gate_definition_proof(inst, phase_names)
                )
                remote_ops.append(
                    RemoteOp(
                        name=op.name,
                        q0_phys=q0,
                        q1_phys=q1,
                        qpu0=qpu0,
                        qpu1=qpu1,
                        params=(
                            (unitary_matrix,)
                            if unitary_matrix is not None
                            else _remote_parameters(op)
                        ),
                        clbits=tuple(cargs_idx),
                        index=idx,
                        qpu0_marker=barriers_emitted[qpu0],
                        qpu1_marker=barriers_emitted[qpu1],
                        operands=((qpu0, q0), (qpu1, q1)),
                        markers=(
                            (qpu0, barriers_emitted[qpu0]),
                            (qpu1, barriers_emitted[qpu1]),
                        ),
                        control=describe_control(inst, wires),
                        source_operands=source_operands,
                        index_without_phases=index_without_phases,
                        definition_sha256=definition,
                        qasm_input_aliases=_remote_qasm_input_aliases(op, phase_names),
                        unitary_body_sha256=unitary_body,
                    )
                )
                # Barriers mark the synchronization points.  They carry a
                # label naming the remote op so that the qubit each one lands
                # on can be recovered after local routing has permuted things;
                # see `remap_remote_ops_to_routed`.
                label = remote_barrier_label(len(remote_ops) - 1)
                emit_marker(qpu0, (q0,), label)
                emit_marker(qpu1, (q1,), label)

        else:
            # multi-qubit ops shouldn't appear if you translated to max_operands=2; keep safe.
            # We conservatively assign to QPU of first qubit if all in same QPU, else mark remote.
            qpu_order, qpu_qubits = _group_qubits_by_qpu_in_operand_order(qs, op_qpus)
            if len(qpu_order) == 1:
                qpu = qpu_order[0]
                append_local(
                    qpu,
                    op,
                    [local[qpu].qubits[q] for q in qs],
                    _local_cargs_for_qpu(local, qpu, cargs_idx),
                )
            else:
                # treat as remote composite operation
                q0_phys = qs[0]
                qpu0 = op_qpus[0]

                remote_idx = next(
                    (i for i, qpu in enumerate(op_qpus[1:], start=1) if qpu != qpu0),
                    None,
                )
                if remote_idx is None:
                    raise ValueError(
                        "remote composite operation must involve another QPU"
                    )
                q1_phys = qs[remote_idx]
                qpu1 = op_qpus[remote_idx]

                definition, unitary_body, unitary_matrix = (
                    _remote_gate_definition_proof(inst, phase_names)
                )
                remote_ops.append(
                    RemoteOp(
                        name=op.name,
                        q0_phys=q0_phys,
                        q1_phys=q1_phys,
                        qpu0=qpu0,
                        qpu1=qpu1,
                        params=(
                            (unitary_matrix,)
                            if unitary_matrix is not None
                            else _remote_parameters(op)
                        ),
                        clbits=tuple(cargs_idx),
                        index=idx,
                        qpu0_marker=barriers_emitted[qpu0],
                        qpu1_marker=barriers_emitted[qpu1],
                        operands=tuple(zip(op_qpus, qs)),
                        markers=tuple(
                            (qpu, barriers_emitted[qpu]) for qpu in qpu_order
                        ),
                        control=describe_control(inst, wires),
                        source_operands=source_operands,
                        index_without_phases=index_without_phases,
                        definition_sha256=definition,
                        qasm_input_aliases=_remote_qasm_input_aliases(op, phase_names),
                        unitary_body_sha256=unitary_body,
                    )
                )
                label = remote_barrier_label(len(remote_ops) - 1)
                for qpu in qpu_order:
                    emit_marker(qpu, qpu_qubits[qpu], label)

    return DistributedProgram(
        local_circuits=local,
        remote_ops=remote_ops,
        qasm_input_names=phase_names() if mapped.parameters else None,
    )


#: Label of the barriers that hold events in order while a circuit is routed.
#: They exist only for the duration of routing.
_ORDER_BARRIER_LABEL = "quport_order"


def _shared_clbits(mapped: QuantumCircuit, arch: MultiQPUArchitecture) -> set[Any]:
    """Classical bits that more than one QPU, or a remote operation, accesses."""
    qindex = {qubit: index for index, qubit in enumerate(mapped.qubits)}
    owners: dict[Any, set[tuple[str, int]]] = {}
    for position, instruction in enumerate(mapped.data):
        clbits = _classical_accesses(instruction)
        if not clbits:
            continue
        qpus = {arch.qpu_of_phys(qindex[qubit]) for qubit in instruction.qubits}
        if not qpus:
            owner = ("local", _QPU_WITHOUT_QUBITS)
        elif len(qpus) == 1:
            owner = ("local", qpus.pop())
        else:
            owner = ("remote", position)
        for clbit in clbits:
            owners.setdefault(clbit, set()).add(owner)
    return {
        clbit
        for clbit, who in owners.items()
        if len(who) > 1 or any(kind == "remote" for kind, _ in who)
    }


def _hold_cross_qpu_order(
    program: DistributedProgram, mapped: QuantumCircuit, arch: MultiQPUArchitecture
) -> dict[int, tuple[QuantumCircuit, str | None]]:
    """Copies of ``program``'s circuits whose cross-QPU events routing keeps in order.

    A program meets the others at its remote markers and at its accesses to
    classical bits another QPU or a remote operation also uses, and the order
    between programs is the mapped circuit's. Routing is free to emit two such
    events that share no wire in the opposite order, and the swaps it then adds
    can tie them together that way, leaving programs that no execution
    satisfies: a QPU waiting on a bit another QPU writes only after this QPU's
    later event. Each event is therefore tied to the one before it by a
    labelled barrier, which :func:`_release_order_barriers` takes out after
    routing. Events on bits no other program touches need no tie: their own
    wires order them. Measurements into one bit are tied as well; see
    :func:`_hold_measurement_order`.
    """
    shared = _shared_clbits(mapped, arch)

    def meets_others(instruction: Any) -> bool:
        return _remote_barrier_ordinal(instruction.operation) is not None or (
            not shared.isdisjoint(_classical_accesses(instruction))
        )

    return {
        qpu: _with_order_ties(circuit, meets_others)
        for qpu, circuit in program.local_circuits.items()
    }


def _hold_measurement_order(
    circuit: QuantumCircuit,
) -> tuple[QuantumCircuit, str | None]:
    """A copy of ``circuit`` whose measurements into one bit routing keeps in order.

    Qiskit's routing stage moves the final measurements behind a barrier and
    puts them back in qubit order, honouring their qubit wires but not their
    classical ones, so two final measurements into the same bit can swap and
    leave the earlier outcome in the bit. Tying each measurement to the
    previous one into its bit with a labelled barrier over both makes their
    order a qubit dependency, which it keeps;
    :func:`_release_order_barriers` takes the barriers out after routing.
    """
    return _with_order_ties(circuit, lambda instruction: False)


def _with_order_ties(
    circuit: QuantumCircuit, is_event: Callable[[Any], bool]
) -> tuple[QuantumCircuit, str | None]:
    """Copy ``circuit``, tying each event to the previous one, and each
    measurement to the previous measurement into the same bit.

    A tie is a labelled barrier spanning every qubit of both instructions, not
    one of each: routing drops the idle wires of a control-flow block, and
    unrolls a custom instruction into pieces on fewer qubits, either of which
    can cut a tie through a single qubit. Whatever survives of an instruction
    still touches the barrier, and one left with no qubit at all is ordered by
    its classical bits alone. Two markers that share a qubit are already ordered
    by it, since a circuit holding markers is routed keeping its wires (see
    :func:`_route_keeping_order`); two measurements on one qubit are tied all
    the same, because without a tie or a marker nothing keeps that wire.
    """
    out = circuit.copy_empty_like()
    order_label = _fresh_register_name(
        _ORDER_BARRIER_LABEL,
        (
            operation.label
            for operation in (instruction.operation for instruction in circuit.data)
            if _is_barrier(operation) and operation.label is not None
        ),
    )
    ties_added = False
    previous_event: Any = None
    last_access: dict[Any, Any] = {}
    for instruction in circuit.data:
        earlier: list[Any] = []
        if instruction.qubits and is_event(instruction):
            if previous_event is not None:
                earlier.append(previous_event)
            previous_event = instruction
        if isinstance(instruction.operation, Measure):
            for clbit in instruction.clbits:
                prior = last_access.get(clbit)
                if (
                    prior is not None
                    and isinstance(prior.operation, Measure)
                    and not any(prior is seen for seen in earlier)
                ):
                    earlier.append(prior)
        earlier = [
            prior
            for prior in earlier
            if not _ordered_by_a_shared_wire(prior, instruction)
        ]
        if earlier:
            tied = list(
                dict.fromkeys(
                    [qubit for prior in earlier for qubit in prior.qubits]
                    + list(instruction.qubits)
                )
            )
            out.append(Barrier(len(tied), label=order_label), tied)
            ties_added = True
        for clbit in _classical_accesses(instruction):
            last_access[clbit] = instruction
        out.append(instruction)
    return out, order_label if ties_added else None


def _ordered_by_a_shared_wire(first: Any, second: Any) -> bool:
    """True for two markers on a common qubit, which routing keeps in order.

    Routing keeps a marker whole, and routes a circuit holding one without the
    permutations that would move later operations off the shared wire.
    """
    return (
        _is_barrier(first.operation)
        and _is_barrier(second.operation)
        and not set(first.qubits).isdisjoint(second.qubits)
    )


def _holds_wire_order(
    circuit: QuantumCircuit, order_label: str | None, hold_remote_markers: bool
) -> bool:
    """True when ``circuit`` carries an order that only its wires encode.

    That is a remote marker -- the markers on one QPU are chained through a
    shared qubit -- or a tie the hold functions added.
    """
    if order_label is None and not hold_remote_markers:
        return False
    return any(
        _is_barrier(instruction.operation)
        and (
            (
                hold_remote_markers
                and _remote_barrier_ordinal(instruction.operation) is not None
            )
            or (order_label is not None and instruction.operation.label == order_label)
        )
        for instruction in circuit.data
    )


def _route_local_program(
    circuit: QuantumCircuit,
    coupling_map: CouplingMap,
    physical_qubits: list[int],
    *,
    order_label: str | None = None,
    **options: Any,
) -> QuantumCircuit:
    """Route a local program and keep its global physical qubit numbers."""
    if circuit.num_qubits == len(physical_qubits) or not any(
        isinstance(instruction.operation, ControlFlowOp) for instruction in circuit.data
    ):
        return _route_keeping_order(
            circuit,
            hold_remote_markers=True,
            order_label=order_label,
            coupling_map=coupling_map,
            initial_layout=list(range(circuit.num_qubits)),
            **options,
        )

    # Qiskit 2.0's SABRE control-flow reconciliation tries to swap idle tokens
    # through disconnected components. The other QPUs' wires are idle by
    # construction, so route on just this block and restore their labels after.
    local = _new_local_circuit(circuit, len(physical_qubits))
    local.global_phase = circuit.global_phase
    local_qubit = {
        circuit.qubits[phys]: qubit
        for phys, qubit in zip(physical_qubits, local.qubits)
    }
    for instruction in circuit.data:
        local.append(
            instruction.replace(qubits=[local_qubit[q] for q in instruction.qubits])
        )
    routed = _route_keeping_order(
        local,
        hold_remote_markers=True,
        order_label=order_label,
        coupling_map=coupling_map.reduce(physical_qubits),
        initial_layout=list(range(local.num_qubits)),
        **options,
    )

    out = circuit.copy_empty_like()
    out.global_phase = routed.global_phase
    for register in routed.cregs:
        if register not in out.cregs:
            out.add_register(register)
    # The router kept the original classical bits. Remapping them with
    # compose would apply the outer scope's map inside nested control blocks,
    # whose conditions may use their own classical registers.
    qubits = dict(
        zip(routed.qubits, (out.qubits[phys] for phys in physical_qubits), strict=True)
    )
    for instruction in routed.data:
        out.append(
            instruction.replace(qubits=[qubits[bit] for bit in instruction.qubits])
        )
    final = list(range(circuit.num_qubits))
    if routed.layout is not None:
        for before, after in enumerate(routed.layout.final_index_layout()):
            final[physical_qubits[before]] = physical_qubits[after]
    out._layout = TranspileLayout(
        initial_layout=Layout({qubit: i for i, qubit in enumerate(circuit.qubits)}),
        input_qubit_mapping={qubit: i for i, qubit in enumerate(circuit.qubits)},
        final_layout=Layout(dict(zip(out.qubits, final))),
        _input_qubit_count=circuit.num_qubits,
        _output_qubit_list=out.qubits,
    )
    return out


def _has_loop_control(circuit: QuantumCircuit) -> bool:
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
            return True
        if isinstance(operation, ControlFlowOp) and any(
            _has_loop_control(block) for block in operation.blocks
        ):
            return True
    return False


def _loop_control_target(
    circuit: QuantumCircuit,
    basis_gates: Sequence[str],
    coupling_map: CouplingMap | None = None,
) -> Target | None:
    """Add variable-width loop directives to Qiskit's basis when needed.

    Preset compilation adds the enclosing control-flow operations by name but
    omits break and continue. An explicit target keeps both directives along
    with the configured basis and connectivity.
    """
    if not _has_loop_control(circuit):
        return None
    controls = get_control_flow_name_mapping() | {
        "break_loop": BreakLoopOp,
        "continue_loop": ContinueLoopOp,
    }
    basis = set(basis_gates) | controls.keys() | {"measure", "reset", "delay"}
    try:
        return Target.from_configuration(
            basis_gates=sorted(basis),
            coupling_map=coupling_map,
            custom_name_mapping=controls,
        )
    except KeyError as exc:
        raise ValueError(exc.args[0]) from exc


def _box_labels(circuit: QuantumCircuit) -> Iterator[str]:
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, BoxOp) and operation.label is not None:
            yield operation.label
        if isinstance(operation, ControlFlowOp):
            for block in operation.blocks:
                yield from _box_labels(block)


def _protect_loop_exits(
    circuit: QuantumCircuit, label: str, *, inside_block: bool = False
) -> QuantumCircuit:
    """Give the router a normal exit at which to undo each gate's swaps.

    A routing permutation restored at the end of a block would leak out on a
    break or continue. A temporary box around each multi-qubit gate gives its
    router an earlier exit that is reached whenever the gate runs. The loop
    directives themselves retain their wire dependencies but need no routing.
    """
    if not _has_loop_control(circuit):
        return circuit
    out = circuit.copy_empty_like()
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
            operation = operation.copy()
            operation._directive = True
        elif isinstance(operation, ControlFlowOp):
            original_label = operation.label
            operation = operation.replace_blocks(
                _protect_loop_exits(block, label, inside_block=True)
                for block in operation.blocks
            )
            operation.label = original_label
        elif (
            inside_block and isinstance(operation, Gate) and len(instruction.qubits) > 1
        ):
            body = QuantumCircuit(len(instruction.qubits))
            body.append(operation, body.qubits)
            operation = BoxOp(body, label=label)
        out.append(instruction.replace(operation=operation))
    return out


def _unbox_loop_routing(circuit: QuantumCircuit, label: str) -> QuantumCircuit:
    """Keep each routing permutation local when removing the temporary boxes."""
    out = circuit.copy_empty_like()
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, BoxOp) and operation.label == label:
            for item in _unbox_gate(instruction):
                out.append(item)
            continue
        if isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
            operation = operation.copy()
            operation.__dict__.pop("_directive", None)
        elif isinstance(operation, ControlFlowOp):
            original_label = operation.label
            operation = operation.replace_blocks(
                _unbox_loop_routing(block, label) for block in operation.blocks
            )
            operation.label = original_label
        out.append(instruction.replace(operation=operation))
    return out


def _unbox_gate(instruction: CircuitInstruction) -> Iterator[CircuitInstruction]:
    """Expand a temporary quantum gate box without folding its local phase."""
    body = instruction.operation.blocks[0]
    if _has_qasm3_phase(body):
        yield CircuitInstruction(GlobalPhaseGate(body.global_phase))
    positions = dict(zip(body.qubits, instruction.qubits, strict=True))
    for item in body.data:
        yield item.replace(qubits=[positions[qubit] for qubit in item.qubits])


def _transpile_preserving_residual_phases(
    circuit: QuantumCircuit,
    run: Callable[[QuantumCircuit], QuantumCircuit],
    *,
    translate_box: Callable[[QuantumCircuit], QuantumCircuit] | None = None,
) -> QuantumCircuit:
    """Keep scalar offsets and phases owned by their control-flow scopes."""
    if not any(
        type(item.operation) in (GlobalPhaseGate, Gate)
        or isinstance(item.operation, ControlFlowOp)
        for item in circuit.data
    ):
        return run(circuit)

    scope_path = tuple[tuple[str, int], ...]
    exit_signature = tuple[tuple[scope_path, str, str | None], ...]

    @dataclass(frozen=True)
    class ExitBoundary:
        name: str
        original_label: str | None
        phases: list[CircuitInstruction]

    @dataclass(frozen=True)
    class PhaseScope:
        path: scope_path
        entry: list[CircuitInstruction]
        exits: dict[exit_signature, ExitBoundary]
        gate_segments: dict[str, int]

    markers: dict[str, PhaseScope] = {}
    exit_labels: dict[str, str | None] = {}
    gate_labels: set[str] = set()
    top_level: list[CircuitInstruction] = []
    used_labels: set[str] = set()
    pending = [circuit]
    while pending:
        for instruction in pending.pop().data:
            operation = instruction.operation
            if (label := getattr(operation, "label", None)) is not None:
                used_labels.add(label)
            if isinstance(operation, ControlFlowOp):
                pending.extend(operation.blocks)

    def copy_body(
        body: QuantumCircuit, instructions: Iterable[CircuitInstruction]
    ) -> QuantumCircuit:
        out = body.copy_empty_like()
        for instruction in instructions:
            out.append(instruction)
        return out

    def fresh_label(preferred: str) -> str:
        label = _fresh_register_name(preferred, used_labels)
        used_labels.add(label)
        return label

    def replace_blocks(
        operation: ControlFlowOp,
        transform: Callable[[QuantumCircuit, int], QuantumCircuit],
    ) -> ControlFlowOp:
        blocks = tuple(
            transform(block, index) for index, block in enumerate(operation.blocks)
        )
        if all(before is after for before, after in zip(operation.blocks, blocks)):
            return operation
        updated: ControlFlowOp = operation.replace_blocks(blocks)
        updated.label = operation.label
        return updated

    def factor_gate(
        gate: Gate, active: frozenset[int] = frozenset()
    ) -> tuple[Gate, list[CircuitInstruction]]:
        # A numeric scalar factor of an unconditional plain gate applies at
        # its call site. Leave parameter bindings in the definition intact.
        body = gate.definition
        if (
            body is None
            or id(body) in active
            or body.num_clbits
            or not all(isinstance(item.operation, Gate) for item in body.data)
        ):
            return gate, []
        residuals = []
        instructions = []
        active = active | {id(body)}
        for instruction in body.data:
            operation = instruction.operation
            if type(operation) is GlobalPhaseGate and isinstance(
                operation.params[0], (int, float)
            ):
                residuals.append(instruction)
                continue
            if type(operation) is Gate:
                stripped, offsets = factor_gate(operation, active)
                residuals.extend(offsets)
                if stripped is not operation:
                    instruction = instruction.replace(operation=stripped)
            instructions.append(instruction)
        if not residuals:
            return gate, []
        stripped = gate.copy()
        stripped.definition = copy_body(body, instructions)
        return stripped, residuals

    def escaping_jumps(
        operation: Any, path: scope_path = ()
    ) -> Iterator[tuple[scope_path, str, str | None]]:
        if isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
            yield path, operation.name, operation.label
        elif isinstance(operation, ControlFlowOp) and not isinstance(
            operation, (ForLoopOp, WhileLoopOp)
        ):
            for index, block in enumerate(operation.blocks):
                for item in block.data:
                    yield from escaping_jumps(
                        item.operation, (*path, (operation.name, index))
                    )

    def label_jumps(operation: Any) -> Any:
        if isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
            if operation.label not in exit_labels:
                label = fresh_label("quport_phase_exit")
                exit_labels[label] = operation.label
                operation = operation.copy()
                operation.label = label
        elif isinstance(operation, ControlFlowOp) and not isinstance(
            operation, (ForLoopOp, WhileLoopOp)
        ):

            def label_block(block: QuantumCircuit, _: int) -> QuantumCircuit:
                instructions = []
                changed = False
                for item in block.data:
                    operation = item.operation
                    updated = label_jumps(operation)
                    if updated is not operation:
                        item = item.replace(operation=updated)
                        changed = True
                    instructions.append(item)
                return copy_body(block, instructions) if changed else block

            operation = replace_blocks(operation, label_block)
        return operation

    def combine_segment_phases(
        phases: list[CircuitInstruction],
    ) -> list[CircuitInstruction]:
        # Numeric offsets commute in a segment that cannot exit. Sum them
        # before execution can round away a small term between cancelling angles.
        numeric: dict[int, Fraction] = {}
        for index, item in enumerate(phases):
            operation = item.operation
            if (
                operation.label is None
                and (angle := finite_phase_angle(operation.params[0])) is not None
            ):
                numeric[index] = Fraction(angle)
        if len(numeric) < 2:
            return phases
        first = next(iter(numeric))
        combined = [
            CircuitInstruction(GlobalPhaseGate(angle))
            for angle in split_raw_phase(sum(numeric.values(), Fraction()))
        ]
        return [
            *phases[:first],
            *combined,
            *(
                item
                for index, item in enumerate(phases[first:], first)
                if index not in numeric
            ),
        ]

    def prepare(body: QuantumCircuit, path: scope_path) -> QuantumCircuit:
        entry: list[CircuitInstruction] = []
        instructions: list[CircuitInstruction] = []
        after_exit: dict[int, list[CircuitInstruction]] = {}
        gate_segments: dict[str, int] = {}
        segment = entry
        changed = False
        for instruction in body.data:
            operation = instruction.operation
            if type(operation) is GlobalPhaseGate:
                offsets = [instruction]
            else:
                offsets = []
                if isinstance(operation, ControlFlowOp):
                    updated = replace_blocks(
                        operation,
                        lambda block, index: prepare(
                            block, (*path, (operation.name, index))
                        ),
                    )
                    if updated is not operation:
                        instruction = instruction.replace(operation=updated)
                        changed = True
                elif type(operation) is Gate:
                    stripped, offsets = factor_gate(operation)
                    if stripped is not operation:
                        instruction = instruction.replace(operation=stripped)
                        changed = True
                if (
                    after_exit
                    and isinstance(operation, (Gate, AnnotatedOperation))
                    and not instruction.clbits
                    and instruction.qubits
                ):
                    # Basis translation and optimization can introduce a
                    # global phase. Keep it local to the gate's execution.
                    gate = instruction.operation
                    box = QuantumCircuit(gate.num_qubits)
                    box.append(gate, box.qubits)
                    if isinstance(gate, AnnotatedOperation):
                        # Older Qiskit skips high-level synthesis of annotations
                        # inside control flow. Synthesize inside the gate's box.
                        from qiskit.transpiler import PassManager
                        from qiskit.transpiler.passes import HighLevelSynthesis

                        box = PassManager(HighLevelSynthesis()).run(box)
                    label = fresh_label("quport_phase_gate")
                    gate_labels.add(label)
                    gate_segments[label] = len(after_exit)
                    instruction = instruction.replace(operation=BoxOp(box, label=label))
                instructions.append(instruction)
            segment.extend(offsets)
            if next(escaping_jumps(operation), None) is not None:
                segment = []
                after_exit[len(instructions) - 1] = segment
        late_phases = bool(gate_segments) or any(after_exit.values())
        if not changed and not entry and not late_phases:
            return body
        entry = combine_segment_phases(entry)
        boundaries: dict[exit_signature, ExitBoundary] = {}
        if late_phases:
            # A scalar phase commutes within a segment that cannot exit.
            # Tag all possible exits so a pass cannot move an exit across a
            # phase without our detecting it. The jumps retain their labels
            # in routing, even when an enclosing switch loses its own label.
            for index, phases in after_exit.items():
                instruction = instructions[index]
                operation = instruction.operation
                updated = label_jumps(operation)
                signature = tuple(escaping_jumps(updated))
                boundaries[signature] = ExitBoundary(
                    operation.name, operation.label, combine_segment_phases(phases)
                )
                instructions[index] = instruction.replace(operation=updated)
        if boundaries or (entry and path):
            label = fresh_label("quport_phase")
            markers[label] = PhaseScope(path, entry, boundaries, gate_segments)
            instructions.insert(0, CircuitInstruction(Barrier(0, label)))
        elif entry:
            top_level.extend(entry)
        return copy_body(body, instructions)

    prepared = prepare(circuit, ())
    if prepared is circuit:
        return run(circuit)

    # QuantumCircuit metadata is lost when some native passes rebuild nested
    # blocks. Zero-wire barriers keep the scope identity through transpilation.
    # Restore offsets at the appropriate segment entry and verify coverage.
    restored: set[str] = set()
    restored_jumps: set[str] = set()
    restored_gates: set[str] = set()

    def restore(body: QuantumCircuit, path: scope_path) -> QuantumCircuit:
        scope: PhaseScope | None = None
        for instruction in body.data:
            operation = instruction.operation
            label = getattr(operation, "label", None)
            if label in markers:
                if (
                    scope is not None
                    or not isinstance(operation, Barrier)
                    or operation.num_qubits
                    or label in restored
                    or markers[label].path != path
                ):
                    raise ValueError(
                        "transpilation changed a symbolic phase offset's scope"
                    )
                scope = markers[label]
                restored.add(label)
        boundaries = {} if scope is None else scope.exits
        signatures = (
            [tuple(escaping_jumps(item.operation)) for item in body.data]
            if boundaries
            else []
        )
        if boundaries and tuple(
            signature for signature in signatures if signature
        ) != tuple(boundaries):
            raise ValueError(
                "transpilation changed the loop exits around a scalar phase"
            )

        entry = scope.entry if scope is not None else ([] if path else top_level)
        instructions = list(entry)
        changed = scope is not None or bool(entry)
        segment = 0
        for index, instruction in enumerate(body.data):
            operation = instruction.operation
            label = getattr(operation, "label", None)
            if label in markers:
                continue
            if label in gate_labels:
                if (
                    not isinstance(operation, BoxOp)
                    or scope is None
                    or scope.gate_segments.get(label) != segment
                    or label in restored_gates
                ):
                    raise ValueError(
                        "transpilation moved a phased gate across a loop exit"
                    )
                if translate_box is not None:
                    # Older Qiskit can leave foreign gates in a box when its
                    # neighbor already uses the basis. Translate before unboxing
                    # so any resulting phase stays after the same exit.
                    box = operation.blocks[0]
                    translated = translate_box(box)
                    if translated is not box:
                        instruction = instruction.replace(
                            operation=BoxOp(translated, label=label)
                        )
                instructions.extend(_unbox_gate(instruction))
                restored_gates.add(label)
                continue
            boundary = boundaries.get(signatures[index]) if boundaries else None
            if isinstance(operation, ControlFlowOp):
                updated = replace_blocks(
                    operation,
                    lambda block, index: restore(
                        block, (*path, (operation.name, index))
                    ),
                )
                if updated is not operation:
                    instruction = instruction.replace(operation=updated)
                    changed = True
            if label in exit_labels:
                if label in restored_jumps or not isinstance(
                    operation, (BreakLoopOp, ContinueLoopOp)
                ):
                    raise ValueError(
                        "transpilation changed the loop exits around a scalar phase"
                    )
                updated = operation.copy()
                updated.label = exit_labels[label]
                instruction = instruction.replace(operation=updated)
                restored_jumps.add(label)
                changed = True
            elif boundary is not None:
                if operation.name != boundary.name:
                    raise ValueError(
                        "transpilation changed the loop exits around a scalar phase"
                    )
                if label != boundary.original_label:
                    updated = instruction.operation.copy()
                    updated.label = boundary.original_label
                    instruction = instruction.replace(operation=updated)
            instructions.append(instruction)
            if boundary is not None:
                segment += 1
                instructions.extend(boundary.phases)
        return copy_body(body, instructions) if changed else body

    result = run(prepared)
    result = restore(result, ())
    if restored != markers.keys():
        raise ValueError("transpilation lost a symbolic phase offset's scope")
    if restored_jumps != exit_labels.keys():
        raise ValueError("transpilation changed the loop exits around a scalar phase")
    if restored_gates != gate_labels:
        raise ValueError("transpilation lost a phased gate around a loop exit")
    return result


def _routing_scopes(circuit: QuantumCircuit) -> Iterator[QuantumCircuit]:
    yield circuit
    for item in circuit.data:
        if isinstance(item.operation, ControlFlowOp):
            for block in item.operation.blocks:
                yield from _routing_scopes(block)


def _transpile_with_classical_q(
    circuit: QuantumCircuit, run: Callable[[QuantumCircuit], QuantumCircuit]
) -> QuantumCircuit:
    """Keep classical registers named q through Qiskit's physical layout."""
    originals = dict.fromkeys(
        reg
        for scope in _routing_scopes(circuit)
        for reg in scope.cregs
        if reg.name == "q"
    )
    if not originals:
        return _transpile_preserving_residual_phases(circuit, run)

    def with_registers(
        source: QuantumCircuit,
        aliases: Mapping[ClassicalRegister, ClassicalRegister],
        physical_name: str | None = None,
    ) -> QuantumCircuit:
        replacements = {}
        for index, item in enumerate(source.data):
            operation = item.operation
            if isinstance(operation, ControlFlowOp):
                old_blocks = operation.blocks
                blocks = [
                    with_registers(block, aliases, physical_name)
                    for block in old_blocks
                ]
                if any(old is not new for old, new in zip(old_blocks, blocks)):
                    updated = operation.replace_blocks(blocks)
                    updated.label = operation.label
                    replacements[index] = item.replace(operation=updated)
        if replacements:
            updated_source = source.copy_empty_like()
            updated_source.data = [
                replacements.get(index, item) for index, item in enumerate(source.data)
            ]
            source = updated_source
        cregs = [aliases.get(reg, reg) for reg in source.cregs]
        if cregs == source.cregs:
            return source
        qregs = [
            (
                QuantumRegister(bits=list(reg), name=physical_name)
                if physical_name is not None and reg.name == "q"
                else reg
            )
            for reg in source.qregs
        ]
        view = QuantumCircuit(name=source.name, metadata=source.metadata)
        view.add_bits([*source.qubits, *source.clbits])
        view.add_register(*qregs, *cregs)
        # Some routed leaf blocks use noncontiguous physical indices. The
        # native batch compose can misread them when replacing registers.
        _inline_scope(
            view,
            source,
            view.qubits,
            view.clbits,
            registers=dict(zip(source.cregs, cregs, strict=True)),
        )
        return view

    # The router creates a quantum register named q in physical blocks too.
    names = {
        reg.name
        for scope in _routing_scopes(circuit)
        for reg in (*scope.qregs, *scope.cregs)
    }
    aliases = {}
    for original in originals:
        name = _fresh_register_name("quport_classical", names)
        names.add(name)
        aliases[original] = ClassicalRegister(bits=list(original), name=name)
    temporary = with_registers(circuit, aliases)
    routed = _transpile_preserving_residual_phases(temporary, run)
    output_name = _fresh_register_name(
        "quport_physical",
        (
            reg.name
            for scope in _routing_scopes(routed)
            for reg in (*scope.qregs, *scope.cregs)
        ),
    )
    restored = with_registers(
        routed, {alias: original for original, alias in aliases.items()}, output_name
    )
    # Both aliases keep the original bits, including the keys in the layout.
    restored._layout = routed.layout
    return restored


_TINY_ROTATION_ANGLE_LIMIT = 8 * math.ulp(1.0)


def _transpile_with_tiny_angles(
    circuit: QuantumCircuit,
    run: Callable[[QuantumCircuit], QuantumCircuit],
    basis: set[str],
) -> QuantumCircuit:
    """Keep tiny native angles out of tolerance-based optimizations."""
    protected: dict[Parameter, tuple[float, str, int]] = {}
    names: set[str] = set()

    def prepare(source: QuantumCircuit) -> QuantumCircuit:
        items = []
        changed = False
        for item in source.data:
            original = operation = item.operation
            if isinstance(operation, ControlFlowOp):
                blocks = [prepare(block) for block in operation.blocks]
                if any(new is not old for new, old in zip(blocks, operation.blocks)):
                    label = operation.label
                    operation = operation.replace_blocks(blocks)
                    operation.label = label
            elif operation.name in basis and is_standard_gate(operation):
                params = list(operation.params)
                for index, value in enumerate(params):
                    if (
                        not isinstance(value, float)
                        or not 0 < abs(value) < _TINY_ROTATION_ANGLE_LIMIT
                    ):
                        continue
                    if not protected:
                        for scope in _routing_scopes(circuit):
                            names.update(
                                parameter.name for parameter in scope.parameters
                            )
                            # An unused loop input does not occur in parameters.
                            for scoped_item in scope.data:
                                loop = scoped_item.operation
                                if isinstance(loop, ForLoopOp) and isinstance(
                                    index_parameter := loop.params[1], Parameter
                                ):
                                    names.add(index_parameter.name)
                    name = _fresh_register_name(
                        f"_quport_subnormal_{len(protected)}", names
                    )
                    parameter = Parameter(name)
                    names.add(name)
                    protected[parameter] = (value, operation.name, index)
                    params[index] = parameter
                if params != operation.params:
                    operation = operation.to_mutable()
                    operation.params = params
            if operation is not original:
                changed = True
                item = item.replace(operation=operation)
            items.append(item)
        if not changed:
            return source
        prepared = source.copy_empty_like()
        prepared.data = items
        return prepared

    routed = run(prepare(circuit))
    if not protected:
        return routed

    restored: dict[Parameter, float] = {}
    for scope in _routing_scopes(routed):
        phase = scope.global_phase
        if (
            isinstance(phase, ParameterExpression)
            and protected.keys() & phase.parameters
        ):
            raise ValueError("routing moved a preserved tiny angle into a global phase")
        for item in scope.data:
            for index, value in enumerate(getattr(item.operation, "params", ())):
                if not isinstance(value, ParameterExpression) or not (
                    protected.keys() & value.parameters
                ):
                    continue
                if not isinstance(value, Parameter) or value in restored:
                    raise ValueError("routing combined a preserved tiny angle")
                angle, name, position = protected[value]
                if (item.operation.name, index) != (name, position):
                    raise ValueError("routing changed a preserved tiny angle's gate")
                restored[value] = angle
    if restored.keys() != protected.keys():
        raise ValueError("routing removed a preserved tiny angle")
    return _assign_parameters_copy(routed, restored)


def _transpile_with_store_operands(
    circuit: QuantumCircuit, run: Callable[[QuantumCircuit], QuantumCircuit]
) -> QuantumCircuit:
    """Expose Store's implicit classical operands to Qiskit 2.0 SABRE."""
    labels: set[str] = set()
    protected: dict[str, str | None] = {}
    restored: set[str] = set()

    def rewrite(
        source: QuantumCircuit,
        leaf: Callable[[CircuitInstruction], CircuitInstruction],
    ) -> QuantumCircuit:
        replacements = {}
        for index, item in enumerate(source.data):
            operation = item.operation
            if isinstance(operation, ControlFlowOp):
                originals = operation.blocks
                blocks = [rewrite(block, leaf) for block in originals]
                if any(
                    old is not new for old, new in zip(originals, blocks, strict=True)
                ):
                    updated = operation.replace_blocks(blocks)
                    updated.label = operation.label
                    if isinstance(operation, ForLoopOp):
                        _carry_unused_uint_loop_declaration(operation, updated)
                    replacements[index] = item.replace(operation=updated)
            else:
                updated_item = leaf(item)
                if updated_item is not item:
                    replacements[index] = updated_item
        if not replacements:
            return source
        out = source.copy_empty_like()
        out._layout = source.layout
        if out.global_phase != source.global_phase:
            out.global_phase = 0
            out.append(GlobalPhaseGate(source.global_phase), [])
        for index, item in enumerate(source.data):
            out.append(replacements.get(index, item), copy=False)
        return out

    def expose(item: CircuitInstruction) -> CircuitInstruction:
        operation = item.operation
        if not isinstance(operation, Store) or item.clbits:
            return item
        accesses = _classical_accesses(item)
        if not accesses:
            return item
        if not protected:
            labels.update(
                label
                for scope in _routing_scopes(circuit)
                for instruction in scope.data
                if isinstance(
                    label := getattr(instruction.operation, "label", None), str
                )
            )
        marker = _fresh_register_name(f"quport_store_{len(protected)}", labels)
        labels.add(marker)
        protected[marker] = operation.label
        explicit = operation.copy()
        explicit.label = marker
        explicit.num_clbits = len(accesses)
        return item.replace(operation=explicit, clbits=accesses)

    def restore(item: CircuitInstruction) -> CircuitInstruction:
        operation = item.operation
        marker = getattr(operation, "label", None)
        if not isinstance(marker, str) or marker not in protected:
            return item
        if (
            not isinstance(operation, Store)
            or marker in restored
            or not item.clbits
            or set(item.clbits) != set(_classical_accesses(item.replace(clbits=())))
        ):
            raise ValueError("routing changed a preserved classical store")
        implicit = operation.copy()
        implicit.label = protected[marker]
        implicit.num_clbits = 0
        restored.add(marker)
        return item.replace(operation=implicit, clbits=())

    routed = run(rewrite(circuit, expose))
    if protected:
        routed = rewrite(routed, restore)
        if restored != protected.keys():
            raise ValueError("routing removed a preserved classical store")
    return routed


class _RouteSwapsAsUnitaries(TransformationPass):
    """Give SWAPs to the SDK's basis-aware unitary synthesis."""

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        # Qiskit 2.0's DAG control-flow traversal skips BoxOp. Early loop
        # exits use routing boxes to keep each gate's swaps inside the loop.
        for node in dag.op_nodes():
            operation = node.op
            if isinstance(operation, ControlFlowOp):
                dag.substitute_node(node, map_blocks(self.run, operation))
            elif isinstance(operation, SwapGate):
                dag.substitute_node(
                    node, UnitaryGate(operation.to_matrix(), label=operation.label)
                )
        return dag


def _route_keeping_order(
    circuit: QuantumCircuit,
    *,
    order_label: str | None = None,
    hold_remote_markers: bool = False,
    **options: Any,
) -> QuantumCircuit:
    """Route a circuit and synthesize inserted SWAPs if translation needs it."""
    route = partial(
        _route_with_order_passes,
        circuit,
        order_label=order_label,
        hold_remote_markers=hold_remote_markers,
    )
    try:
        return route(**options)
    except TranspilerError as error:
        from qiskit import __version__ as qiskit_version

        _, failure, operations = str(error).partition(
            "Unable to translate the operations in the circuit: "
        )
        unavailable = operations.partition(" to the backend")[0]
        if (
            failure
            and '"u"' in unavailable
            and qiskit_version.startswith("2.2.")
            and options.get("optimization_level") in (2, 3)
            and set(options.get("basis_gates") or ()) == {"p", "x", "cx", "crx"}
            and any(type(item.operation) is CRXGate for item in circuit.data)
        ):
            # Qiskit 2.2 can consolidate this native block at init and
            # resynthesize it to U, which this target cannot execute.
            return route(skip_initial_consolidation=True, **options)
        if (
            options.get("coupling_map") is None
            or options.get("translation_method") is not None
            or not failure
            or '"swap"' not in unavailable
        ):
            raise
    return route(synthesize_swaps=True, **options)


def _route_with_order_passes(
    circuit: QuantumCircuit,
    *,
    order_label: str | None,
    hold_remote_markers: bool,
    synthesize_swaps: bool = False,
    skip_initial_consolidation: bool = False,
    **options: Any,
) -> QuantumCircuit:
    """Transpile ``circuit`` as ``transpile(circuit, **options)`` does, keeping
    the order its barriers encode.

    From optimization level 2, Qiskit's init stage elides a SWAP -- a gate, or
    a block equivalent to one -- by renaming every later qubit instead. That is
    exact for the state, but it moves the later operations onto other wires,
    and an order encoded through a shared wire is cut: a QPU's remote markers
    can then be routed out of order, and two measurements into one bit put
    back the wrong way round. A circuit that holds such an order is routed by
    the same preset pass manager with those two permutations switched off.
    Routing a loop with an early exit also turns them off to keep each
    temporary box on its original wires.
    """
    box_label = None
    coupling_map = options.get("coupling_map")
    basis_gates = options.get("basis_gates")
    target = options.get("target")
    backend = options.get("backend")
    clock_period = options.get("dt")
    # Match Qiskit's clock precedence when checking or repairing a duration.
    if target is not None:
        clock_period = target.dt
    elif clock_period is None and backend is not None:
        clock_period = backend.target.dt
    if basis_gates is not None and "target" not in options:
        target = _loop_control_target(circuit, basis_gates, coupling_map)
        if target is not None:
            target.dt = clock_period
            options.pop("basis_gates")
            options["target"] = target
            if coupling_map is not None:
                box_label = _fresh_register_name(
                    "quport_loop_gate", _box_labels(circuit)
                )
    holds_order = box_label is not None or _holds_wire_order(
        circuit, order_label, hold_remote_markers
    )
    from qiskit import __version__ as qiskit_version

    routing_method = options.get("routing_method")
    legacy_sabre = qiskit_version.startswith("2.0.") and routing_method in (
        None,
        "default",
        "sabre",
    )
    preserve_stores = (
        (legacy_sabre or routing_method == "lookahead")
        and any(_has_store(item.operation, executed_only=True) for item in circuit.data)
        and (
            coupling_map is not None
            or target is not None
            and target.build_coupling_map() is not None
        )
    )
    if (
        preserve_stores
        and routing_method == "lookahead"
        and not any(isinstance(item.operation, ControlFlowOp) for item in circuit.data)
    ):
        # Lookahead can discard a Store even when its operands are explicit.
        options["routing_method"] = "basic"

    preserve_legacy_phase = (
        qiskit_version.startswith("2.0.")
        and options.get("optimization_level") in (2, 3)
        and basis_gates is not None
        and {"rz", "sx", "cx"}.issubset(basis_gates)
    )
    idle_wire_contraction: tuple[type[Any], ...] = ()
    if options.get("optimization_level") != 0 and any(
        _has_typed_loop(item.operation) for item in circuit.data
    ):
        from qiskit.transpiler import passes

        contraction = getattr(passes, "ContractIdleWiresInControlFlow", None)
        if contraction is not None:
            # The SDK contraction rebuilds loop bodies without their input
            # variables. Earlier passes can leave new idle wires in a body.
            idle_wire_contraction = (contraction,)
    native_basis = set(basis_gates or (target.operation_names if target else ()))

    def run_with_phases(
        run: Callable[[QuantumCircuit], QuantumCircuit],
    ) -> QuantumCircuit:
        if preserve_stores and legacy_sabre:
            run = partial(_transpile_with_store_operands, run=run)
        if native_basis and options.get("optimization_level") in (1, 2, 3):
            run = partial(_transpile_with_tiny_angles, run=run, basis=native_basis)
        native_timing = (
            options.get("scheduling_method") is not None
            or backend is not None
            or options.get("dt") is not None
            or getattr(options.get("instruction_durations"), "dt", None) is not None
            or clock_period is not None
        )
        run = partial(
            _transpile_preserving_delay_precision,
            run=run,
            native_timing=native_timing,
            target_dt=clock_period,
        )
        with _report_legacy_sabre_scope_failure(circuit, options.get("routing_method")):
            return _transpile_preserving_unused_uint_declarations(
                circuit, partial(_transpile_with_classical_q, run=run)
            )

    if not (
        holds_order
        or preserve_legacy_phase
        or idle_wire_contraction
        or synthesize_swaps
        or skip_initial_consolidation
    ):
        return run_with_phases(partial(transpile, **options))

    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ElidePermutations, Split2QUnitaries
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    manager = generate_preset_pass_manager(**options)
    if synthesize_swaps:
        manager.translation = (
            PassManager(_RouteSwapsAsUnitaries()) + manager.translation
        )
    skip_optimization = idle_wire_contraction
    if preserve_legacy_phase:
        from qiskit.transpiler.passes import ConsolidateBlocks, UnitarySynthesis

        # Qiskit 2.0's optimization-stage resynthesis can change the exact
        # phase of consolidated RZ/SX/CX blocks. Keep translation, routing and
        # the other optimization passes of the requested preset.
        skip_optimization += (ConsolidateBlocks, UnitarySynthesis)
    if skip_optimization and manager.optimization is not None:
        from qiskit.passmanager import DoWhileController

        tasks = []
        for task in manager.optimization.to_flow_controller().tasks:
            if isinstance(task, skip_optimization):
                continue
            if isinstance(task, DoWhileController):
                task = DoWhileController(
                    [
                        item
                        for item in task.tasks
                        if not isinstance(item, skip_optimization)
                    ],
                    do_while=task.do_while,
                )
            tasks.append(task)
        manager.optimization = PassManager(tasks)
    skip_initialization = idle_wire_contraction
    if skip_initial_consolidation:
        from qiskit.transpiler.passes import ConsolidateBlocks

        skip_initialization += (ConsolidateBlocks,)
    if (holds_order or skip_initialization) and manager.init is not None:
        tasks = []
        for task in manager.init.to_flow_controller().tasks:
            if isinstance(task, skip_initialization) or (
                holds_order and isinstance(task, ElidePermutations)
            ):
                continue
            if holds_order and isinstance(task, Split2QUnitaries):
                task.split_swap = False
            elif holds_order and hasattr(task, "tasks"):
                # Qiskit's init stage is a flat list of passes; a nested one
                # could hide a permutation this does not reach.
                raise RuntimeError(
                    "this Qiskit version nests its init stage; QuPort cannot "
                    "route it without the passes that elide permutations"
                )
            tasks.append(task)
        manager.init = PassManager(tasks)
    if box_label is None:
        return run_with_phases(manager.run)

    def route_loop(circuit: QuantumCircuit) -> QuantumCircuit:
        return manager.run(_protect_loop_exits(circuit, box_label))

    routed = run_with_phases(route_loop)
    return _unbox_loop_routing(routed, box_label)


def _release_order_barriers(
    circuit: QuantumCircuit, order_label: str | None
) -> QuantumCircuit:
    """Take the barriers the hold functions added out of ``circuit``."""
    if order_label is None:
        return circuit
    circuit.data = [
        instruction
        for instruction in circuit.data
        if not (
            _is_barrier(instruction.operation)
            and instruction.operation.label == order_label
        )
    ]
    return circuit
