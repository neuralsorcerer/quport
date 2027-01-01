# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import importlib
import json
import math
import os
import re
from collections.abc import Collection, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, TypeVar, cast

import typer
from qiskit import QuantumCircuit, qasm2, qasm3
from qiskit.circuit import BoxOp, CircuitError, ControlFlowOp, Parameter
from qiskit.exceptions import MissingOptionalLibraryError
from qiskit.qasm3.exceptions import QASM3ExporterError, QASM3ImporterError
from qiskit.transpiler.exceptions import TranspilerError
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from quport._artifacts import (
    is_windows_null,
    open_text_output,
    stage_output,
    stage_output_with_rollback,
)
from quport._qiskit_compat import _legacy_mcx_synthesis
from quport.architecture import MultiQPUArchitecture, validate_architecture_config
from quport.compiler import compile_distributed
from quport.config import (
    LatencyModel,
    MultiQPUConfig,
    dump_config,
    load_config,
    optional_module_available,
)
from quport.distributed import (
    _QASM_GATE_MATH_COMMENT,
    _attach_coordinated_qasm_inputs,
    _attach_qasm_routing_layout,
    _local_routing_permutation,
    _preflight_bundle_output,
    _read_qasm_staged_inputs,
    _render_remote_ops_json,
    _restore_qasm_staged_inputs,
    _write_bundle_files,
    is_bundle_file,
    qasm3_text,
)
from quport.entanglement import is_standard_gate
from quport.exact import DEFAULT_MAX_NODES, Objective, partition_gap
from quport.interaction import extract_twoq_weights, validate_temporal_decay
from quport.network import build_qpu_graph, topology_metrics
from quport.pipeline import (
    _link_target_unwritable,
    _lstat_if_present,
    _names_a_directory,
    _validate_strategy_sequence,
    benchmark_method_labels,
    benchmark_random_circuits,
    map_and_transpile,
    random_benchmark_circuit,
    sweep_topologies,
    validate_transpiler_settings,
)
from quport.schedule import (
    audit_entanglement_schedule,
    audit_topology_schedule_plan,
    validate_network_limits,
)
from quport.temporal import optimize_temporal_partition, split_windows

app = typer.Typer(
    add_completion=False, help="QuPort: multi-QPU circuit mapping + benchmarks"
)
console = Console()


def _write_output_text(out: str, text: str) -> None:
    with open_text_output(Path(out)) as stream:
        stream.write(text)


def _print_path(message: str) -> None:
    """Print a message containing a filesystem path, keeping it on one line.

    Rich wraps at the console width -- 80 columns when stdout is not a
    terminal -- which splits long paths across lines and breaks copy/paste
    and any downstream parsing. Deep temporary directories on macOS and
    Windows cross that width routinely. Markup and highlighting are off so a
    path containing square brackets is printed verbatim rather than being
    read as markup.
    """
    console.print(message, soft_wrap=True, markup=False, highlight=False)


def _skip_qasm_header_trivia(
    source: str, index: int, *, block_comments: bool = False
) -> int:
    """Skip whitespace and comments allowed at this point in the header."""
    end = len(source)
    while index < end:
        if source[index] in " \t\r\n\f\v":
            index += 1
        elif source.startswith("//", index):
            index += 2
            while index < end and source[index] not in "\r\n":
                index += 1
        elif block_comments and source.startswith("/*", index):
            closing = source.find("*/", index + 2)
            if closing < 0:
                return end
            index = closing + 2
        else:
            break
    return index


def _qasm_version(source: str) -> int | None:
    """Return the declared OpenQASM major version, ignoring leading comments."""
    index = 0
    end = len(source)
    while index < end and source[index] in "\ufeff \t\r\n":
        index += 1
    while True:
        if source.startswith("//", index):
            terminator = "\n"
        elif source.startswith("/*", index):
            terminator = "*/"
        else:
            break
        closing = source.find(terminator, index + 2)
        if closing < 0:
            return None
        index = closing + len(terminator)
        while index < end and source[index] in " \t\r\n":
            index += 1

    keyword = "OPENQASM"
    if not source.startswith(keyword, index):
        return None
    after_keyword = index + len(keyword)
    version_start = _skip_qasm_header_trivia(source, after_keyword)
    if version_start == after_keyword:
        return None
    index = version_start
    while index < end and "0" <= source[index] <= "9":
        index += 1
    major = source[version_start:index].lstrip("0")
    if major not in ("2", "3"):
        return None

    if source.startswith(".", index):
        index += 1
        minor = index
        while index < end and "0" <= source[index] <= "9":
            index += 1
        if index == minor:
            return None

    # OpenQASM 3's version token ends its special lexer mode. Block comments
    # are legal between that token and its terminating semicolon.
    index = _skip_qasm_header_trivia(source, index, block_comments=major == "3")
    return int(major) if source.startswith(";", index) else None


_QASM2_COMMENT_OR_STRING_RE = re.compile(r'"[^"]*"|//[^\n]*')
_QASM2_INCLUDE = r'\binclude\s*"(?P<include>[^"]+)"\s*;'
_QASM2_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
# Keep opaque declarations within their name lists, even if a terminator is missing.
_QASM2_NAMES = rf"{_QASM2_NAME}(?:\s*,\s*{_QASM2_NAME})*(?:\s*,)?"
_QASM2_DECLARATION_RE = re.compile(
    rf'{_QASM2_INCLUDE}|"[^"]*"|'
    rf"\b(?P<kind>gate|qreg|creg)\s+(?P<defined>{_QASM2_NAME})|"
    rf"\bopaque\s+(?P<opaque>{_QASM2_NAME})(?![A-Za-z0-9_])\s*"
    rf"(?:\((?:\s*(?P<params>{_QASM2_NAMES}))?\s*\)\s*)?"
    rf"(?P<qubits>{_QASM2_NAMES})\s*;"
)
_QASM2_STATEMENT_BOUNDARY_RE = re.compile(rf'{_QASM2_INCLUDE}|"[^"]*"|[{{}};]')
_QASM3_DISCRETE_VIEW_RE = re.compile(r"\[(?:\s|//[^\r\n]*|/\*(?:[^*]|\*(?!/))*\*/)*\{")


def _qasm2_without_comments(source: str) -> str:
    return _QASM2_COMMENT_OR_STRING_RE.sub(
        lambda match: match[0] if match[0].startswith('"') else " " * len(match[0]),
        source,
    )


def _qasm2_declarations(
    source: str,
    include_path: tuple[str, ...],
    includes: dict[str, Path],
    *,
    include_sources: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, tuple[int, int]]]:
    """Return defined OpenQASM 2 name kinds and opaque gate signatures.

    The opaque declarations come with their signatures, as ``(parameters,
    qubits)``. Declarations in the files the program includes count too, found
    on ``include_path`` as the parser finds them; ``qelib1.inc`` is the parser's
    own and is skipped. Record the files found so an output cannot overwrite
    one of them. A file that cannot be read is left for the parser to report.
    """

    names: dict[str, str] = {}
    opaque: dict[str, tuple[int, int]] = {}
    pending = [_QASM2_DECLARATION_RE.finditer(_qasm2_without_comments(source))]
    while pending:
        declaration = next(pending[-1], None)
        if declaration is None:
            pending.pop()
            continue
        if name := declaration["defined"]:
            names[name] = declaration["kind"]
        if name := declaration["opaque"]:
            opaque[name] = (
                _count_qasm2_names(declaration["params"] or ""),
                _count_qasm2_names(declaration["qubits"]),
            )
        included = declaration["include"]
        if included is None:
            continue
        if included == "qelib1.inc" or included in includes:
            continue
        for directory in include_path:
            candidate = Path(directory) / included
            if candidate.is_file():
                includes[included] = candidate
                try:
                    text = candidate.read_text(encoding="utf-8-sig")
                except (OSError, UnicodeDecodeError):
                    break
                if include_sources is not None:
                    include_sources[included] = text
                pending.append(
                    _QASM2_DECLARATION_RE.finditer(_qasm2_without_comments(text))
                )
                break
    return names, opaque


def _inline_qasm2_includes(source: str, include_sources: Mapping[str, str]) -> str:
    """Inline local includes after the SDK fails to parse its file stream."""

    def pieces(text: str) -> Iterator[str | re.Match[str]]:
        code = _qasm2_without_comments(text)
        depth = boundary = start = 0
        for token in _QASM2_STATEMENT_BOUNDARY_RE.finditer(code):
            if token[0] == "{":
                depth += 1
            elif token[0] == "}":
                depth -= 1
                if depth == 0:
                    boundary = token.end()
            elif depth == 0 and token[0] == ";":
                boundary = token.end()
            elif (
                depth == 0
                and token["include"]
                and not code[boundary : token.start()].strip()
            ):
                boundary = token.end()
                if token["include"] in include_sources:
                    yield text[start : token.start()]
                    yield token
                    start = boundary
        yield text[start:]

    expanded = []
    frames: list[tuple[str | None, Iterator[str | re.Match[str]]]] = [
        (None, pieces(source))
    ]
    active: set[str] = set()
    while frames:
        name, pending = frames[-1]
        piece = next(pending, None)
        if piece is None:
            frames.pop()
            if name is not None:
                active.remove(name)
                expanded.append("\n")
        elif isinstance(piece, str):
            expanded.append(piece)
        else:
            included = piece["include"]
            if included in active:
                return source  # Let the SDK report the original include cycle.
            active.add(included)
            expanded.append("\n")
            frames.append((included, pieces(include_sources[included])))
    return "".join(expanded)


def _count_qasm2_names(text: str) -> int:
    """How many comma-separated names an OpenQASM 2 declaration lists."""
    return sum(1 for name in text.split(",") if name.strip())


def _qasm2_custom_instructions(
    defined: Mapping[str, str], opaque: Mapping[str, tuple[int, int]]
) -> list[qasm2.CustomInstruction]:
    """The custom instructions an OpenQASM 2 program is read with.

    Qiskit's own exporter writes gates such as ``sx``, ``swap`` and ``cp`` that
    the paper-era ``qelib1.inc`` lacks; ``QuantumCircuit.from_qasm_file`` reads
    them through the legacy definitions, and so does this. A program can use
    one of those names for its own gate or register. Leave the name available
    so the parser can read the declaration as written.

    An ``opaque`` declaration supplies no definition to keep -- it is how a
    program declares a native gate -- so a standard gate's name declared opaque
    reads as Qiskit's gate, provided the signature is that gate's. Read as a
    bodiless custom gate instead, it could be neither translated nor trusted.
    """
    from qiskit.circuit.library import get_standard_gate_name_mapping

    instructions = []
    for instruction in qasm2.LEGACY_CUSTOM_INSTRUCTIONS:
        signature = (instruction.num_params, instruction.num_qubits)
        if (
            instruction.name not in defined
            and opaque.get(instruction.name, signature) == signature
        ):
            instructions.append(instruction)
    legacy = {instruction.name for instruction in instructions}
    standard = get_standard_gate_name_mapping()
    for name, (num_params, num_qubits) in opaque.items():
        gate = standard.get(name)
        if (
            name in defined
            or name in legacy
            or gate is None
            or not is_standard_gate(gate)
            or (len(gate.params), gate.num_qubits) != (num_params, num_qubits)
        ):
            continue
        instructions.append(
            qasm2.CustomInstruction(name, num_params, num_qubits, gate.base_class)
        )
    return instructions


def _validate_qasm_numbers(
    circuit: QuantumCircuit, *, declared_qasm2_gates: Collection[str] = ()
) -> QuantumCircuit:
    """Check numeric data, including lazily bound user-authored QASM 2 gates."""
    pending = [circuit]
    seen: dict[int, QuantumCircuit] = {}
    checked_bindings: set[tuple[str, tuple[object, ...]]] = set()
    while pending:
        body = pending.pop()
        if id(body) in seen:
            continue
        seen[id(body)] = body
        phase = body.global_phase
        if isinstance(phase, float) and not math.isfinite(phase):
            raise ValueError("an OpenQASM global phase must be finite")
        for instruction in body.data:
            operation = instruction.operation
            values = operation.params
            if isinstance(operation, BoxOp):
                values = [*values, operation.duration]
            if any(
                isinstance(value, float) and not math.isfinite(value)
                for value in values
            ):
                raise ValueError(
                    f"numeric values for {operation.name!r} must be finite"
                )
            if isinstance(operation, ControlFlowOp):
                pending.extend(operation.blocks)
                continue
            if operation.name in declared_qasm2_gates:
                # Gates are defined once, so one expansion per binding also
                # covers repeated and broadcast calls. Keep signed zero distinct.
                binding = operation.name, tuple(
                    value.hex() if isinstance(value, float) else value
                    for value in values
                )
                if binding in checked_bindings:
                    continue
                checked_bindings.add(binding)
                definition = operation.definition
            else:
                definition = getattr(operation, "_definition", None)
            if isinstance(definition, QuantumCircuit):
                pending.append(definition)
    return circuit


def _load_qasm_circuit(
    input_qasm: str, *, include_files: list[Path] | None = None
) -> QuantumCircuit:
    """Load an OpenQASM 2/3 circuit with clear errors for optional dependencies."""
    input_path = Path(input_qasm)
    try:
        source = input_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise typer.BadParameter(
            f"Unable to read --input-qasm file {input_qasm!r}: {exc}"
        ) from exc

    # Parse the text that was already decoded rather than re-reading the path.
    # `utf-8-sig` above drops a byte-order mark, which the OpenQASM 2 parser
    # rejects as a non-ASCII byte -- and a file written by a Windows editor
    # routinely has one.
    def parse_qasm2() -> QuantumCircuit:
        # `qasm2.load` appends the input file's own directory to the include
        # path; keep that, so a program including a sibling file still resolves.
        include_path = (".", str(input_path.parent))
        includes: dict[str, Path] = {}
        include_sources: dict[str, str] = {}
        defined, opaque = _qasm2_declarations(
            source, include_path, includes, include_sources=include_sources
        )
        read = functools.partial(
            qasm2.loads,
            include_path=include_path,
            custom_instructions=_qasm2_custom_instructions(defined, opaque),
        )
        legacy_math = qasm2.LEGACY_CUSTOM_CLASSICAL
        declared_names = defined.keys() | opaque.keys()
        functions = (math.asin, math.acos, math.atan)
        if any(function.__name__ in declared_names for function in functions):
            # Qiskit installs each custom function in the top-level symbol
            # table, where it can collide with a gate or register declaration.
            legacy_math = tuple(
                qasm2.CustomClassical(function.__name__, 1, function)
                for function in functions
                if function.__name__ not in declared_names
            )

        def parse(text: str) -> QuantumCircuit:
            try:
                return read(text)
            except qasm2.QASM2ParseError as without_legacy_math:
                # Legacy functions reserve additional names. Retry only when
                # needed so ordinary programs can still define those names.
                try:
                    return read(text, custom_classical=legacy_math)
                except qasm2.QASM2ParseError:
                    raise without_legacy_math from None

        try:
            try:
                circuit = parse(source)
            except qasm2.QASM2ParseError as original:
                if not include_sources:
                    raise
                expanded = _inline_qasm2_includes(source, include_sources)
                if expanded == source:
                    raise
                try:
                    circuit = parse(expanded)
                except qasm2.QASM2ParseError:
                    raise original from None
        except IndexError as exc:
            if defined.get("store") == "gate" or "store" in opaque:
                raise ValueError(
                    "Qiskit could not load a custom gate named 'store'; rename the "
                    "gate and its uses in the OpenQASM 2 input"
                ) from exc
            raise
        _validate_qasm_numbers(
            circuit,
            declared_qasm2_gates={
                name for name, kind in defined.items() if kind == "gate"
            },
        )
        if include_files is not None:
            include_files.extend(includes.values())
        return circuit

    def parse_qasm3(source: str) -> QuantumCircuit:
        # Keep the source prefilter broad enough for comments between tokens.
        # The converter checks the parsed operands before replacing any view.
        may_have_wire_ranges = "[" in source and ":" in source
        may_have_discrete_view = (
            "{" in source and _QASM3_DISCRETE_VIEW_RE.search(source) is not None
        )
        may_have_gate_power = (
            "@" in source and re.search(r"\bpow\b", source) is not None
        )
        may_have_integer_operands = (
            re.search(
                r"(?:\[[^;\]]*|\b(?:ctrl|negctrl)\b[^;]*)"
                r"(?:(?<![/*])/(?![/*])|%|\*\*)",
                source,
            )
            is not None
        )

        def parse_compatible(*, required_comparisons: bool) -> QuantumCircuit | None:
            may_have_control = required_comparisons and (
                re.search(r"\b(?:if|while|switch)\b", source) is not None
            )
            if (
                "uint" not in source
                and "gphase" not in source
                and "measure" not in source
                and _QASM_GATE_MATH_COMMENT not in source
                and not may_have_control
                and not may_have_wire_ranges
                and not may_have_discrete_view
                and not may_have_gate_power
                and not may_have_integer_operands
                and (not required_comparisons or "=" not in source)
                and re.search(
                    r"\b(?:bool|box|delay|gate|let|for|int|stretch)\b", source
                )
                is None
            ):
                return None
            try:
                from quport._qasm_import import load_compatible_qasm3
            except ImportError:
                return None
            return load_compatible_qasm3(
                source, required_comparisons=required_comparisons
            )

        parse_compatible_first = (
            may_have_integer_operands
            or may_have_gate_power
            or ("gphase" in source and "@" in source)
        )
        # Some Qiskit versions pass a zero-wire fractional phase to the
        # native unitary decomposer. Matrix powers of symbolic gates also
        # need the compatibility converter before the native parser. The
        # native integer quotient can also select a different wire or arity.
        if parse_compatible_first:
            if (compatible := parse_compatible(required_comparisons=True)) is not None:
                return compatible

        try:
            with _legacy_mcx_synthesis():
                circuit = qasm3.loads(source)
        except (
            QASM3ImporterError,
            CircuitError,
            TypeError,
            ValueError,
            IndexError,
            OverflowError,
            ZeroDivisionError,
        ) as exc:
            # Qiskit can pass a real-time loop offset to a register's Python
            # indexing API before it wraps the error as an importer diagnostic.
            typed_index_error = (
                isinstance(exc, TypeError)
                and "uint" in source
                and str(exc) == "index must be int, slice or list"
            )
            # Incorrectly empty alias views may fail only at their first use.
            alias_index_error = (
                isinstance(exc, IndexError)
                and str(exc) == "index out of range"
                and re.search(r"\blet\b", source) is not None
            )
            # Indexing an incorrectly empty inline slice can fail the same way.
            range_index_error = (
                may_have_wire_ranges
                and isinstance(exc, IndexError)
                and str(exc) == "list index out of range"
            )
            # An incorrectly shortened range can break a broadcast measurement.
            range_size_error = (
                may_have_wire_ranges
                and isinstance(exc, CircuitError)
                and exc.message == "register size error"
            )
            # A re-read bit can be packed without constructing an SDK register.
            repeated_bit_error = (
                may_have_discrete_view
                and isinstance(exc, CircuitError)
                and exc.message == "Register bits must not be duplicated."
            )
            # Symbolic gate calls can collide with same-named formals in
            # the SDK's sequential parameter binding.
            gate_binding_conflict = (
                isinstance(exc, CircuitError)
                and "name conflict" in str(exc).lower()
                and ("gphase" in source or re.search(r"\bgate\b", source) is not None)
            )
            # New and legacy parameter backends fail differently when an
            # integer phase coefficient is too wide for symbolic multiplication.
            phase_integer_scale = (
                isinstance(exc, TypeError)
                and "gphase" in source
                and str(exc).startswith(
                    (
                        "unsupported operand type(s) for *:",
                        "ufunc 'isfinite' not supported",
                        "Unsupported data type for __rmul__",
                    )
                )
            )
            # A phase literal or a timing operand can round to zero while
            # the compatibility parser can still recover the exact divisor.
            literal_division = isinstance(exc, ZeroDivisionError) and (
                "gphase" in source
                or re.search(r"\b(?:box|delay)\b", source) is not None
            )
            # The native duration parser can round a valid wide tick literal
            # outside the circuit's signed integer range before appending it.
            timing_overflow = (
                isinstance(exc, OverflowError)
                and "dt" in source
                and re.search(r"\b(?:box|delay)\b", source) is not None
            )
            if not (
                isinstance(exc, QASM3ImporterError)
                or typed_index_error
                or alias_index_error
                or range_index_error
                or range_size_error
                or repeated_bit_error
                or gate_binding_conflict
                or phase_integer_scale
                or literal_division
                or timing_overflow
            ):
                raise
            if not parse_compatible_first:
                if (
                    compatible := parse_compatible(required_comparisons=True)
                ) is not None:
                    return compatible
            raise
        compatible = parse_compatible(required_comparisons=False)
        return circuit if compatible is None else compatible

    version = _qasm_version(source)
    if version == 2:
        try:
            return parse_qasm2()
        except Exception as exc:
            raise typer.BadParameter(
                f"Unable to parse OpenQASM 2 input {input_qasm!r}: {exc}"
            ) from exc

    if version == 3:
        try:
            staged_source, staged = _read_qasm_staged_inputs(source)
            circuit = _restore_qasm_staged_inputs(parse_qasm3(staged_source), staged)
            circuit = _validate_qasm_numbers(circuit)
            circuit = _attach_coordinated_qasm_inputs(circuit, source)
            return _attach_qasm_routing_layout(circuit, source)
        except MissingOptionalLibraryError as exc:
            raise typer.BadParameter(
                "OpenQASM 3 input requires Qiskit's optional importer. "
                "Install it with: pip install qiskit_qasm3_import"
            ) from exc
        except Exception as exc:
            raise typer.BadParameter(
                f"Unable to parse OpenQASM 3 input {input_qasm!r}: {exc}"
            ) from exc

    try:
        return _validate_qasm_numbers(parse_qasm3(source))
    except MissingOptionalLibraryError:
        try:
            return parse_qasm2()
        except Exception as exc:
            raise typer.BadParameter(
                "Unable to detect an OpenQASM version header and the input could "
                f"not be parsed as OpenQASM 2: {exc}"
            ) from exc
    except Exception as qasm3_exc:
        try:
            return parse_qasm2()
        except Exception as qasm2_exc:
            raise typer.BadParameter(
                "Unable to detect an OpenQASM version header. Parsing failed as "
                f"OpenQASM 3 ({qasm3_exc}) and OpenQASM 2 ({qasm2_exc})."
            ) from qasm2_exc


def _load_or_random_circuit(
    *,
    input_qasm: str | None,
    n_logical: int | None,
    depth: int,
    seed: int,
    cfg: MultiQPUConfig | None = None,
    output_files: tuple[tuple[str, str | None], ...] = (),
    out_dir: str | None = None,
) -> QuantumCircuit:
    """Load an OpenQASM 2/3 circuit or generate the configured random benchmark.

    With ``cfg``, either is refused, as a usage error, when it is wider than the
    configured machine. With destinations, an OpenQASM include is protected
    from replacement or bundle cleanup alongside the main input.
    """
    if input_qasm:
        include_files: list[Path] = []
        circuit = _load_qasm_circuit(input_qasm, include_files=include_files)
        for include in include_files:
            if out_dir is not None:
                _refuse_input_in_bundle("--input-qasm include", str(include), out_dir)
            for output_option, output_file in output_files:
                _refuse_input_output_alias(
                    output_option, output_file, included_qasm=str(include)
                )
        if cfg is not None:
            _require_room(circuit.num_qubits, cfg)
        return circuit
    if n_logical is None:
        # Typer/Rich may syntax-highlight option-looking text inside validation
        # errors (for example under FORCE_COLOR), which can split the literal
        # "--n-logical" with ANSI escape codes.  Emit a plain copy first so CLI
        # users and tests can reliably match the actionable requirement.
        typer.echo(
            "--n-logical is required when --input-qasm is not provided", color=False
        )
        raise typer.BadParameter(
            "--n-logical is required when --input-qasm is not provided"
        )
    if cfg is not None:
        _require_room(n_logical, cfg)
    return random_benchmark_circuit(n_logical, depth, seed)


def _layout_text(
    initial: list[int], final: list[int], *, routing_permutation: list[int]
) -> str:
    """Render where each input qubit starts and ends on the physical machine.

    The OpenQASM 3 programs record no layout, so without this a reader of the
    files alone cannot tell which physical qubit holds which input qubit, nor
    where routing left it. The physical permutation includes ancilla positions.
    """
    return (
        json.dumps(
            {
                "initial_layout": initial,
                "final_layout": final,
                "routing_permutation": routing_permutation,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def _mapped_layouts(mapped: QuantumCircuit) -> tuple[list[int], list[int]]:
    """Input qubits' physical positions before and after a mapped circuit runs."""
    layout = mapped.layout
    if layout is None:
        identity = list(range(mapped.num_qubits))
        return identity, identity
    return (
        layout.initial_index_layout(filter_ancillas=True),
        layout.final_index_layout(filter_ancillas=True),
    )


def _qasm3_or_exit(
    circuit: QuantumCircuit, *, input_names: Mapping[Parameter, str] | None = None
) -> str:
    """Render ``circuit`` as OpenQASM 3, or say why it cannot be and exit."""
    try:
        text = qasm3_text(circuit, _input_names=input_names)
        text.encode("utf-8")
        return text
    except (ValueError, QASM3ExporterError) as exc:
        console.print(
            f"[bold red]Cannot write OpenQASM 3:[/bold red] {escape(str(exc))}"
        )
        raise typer.Exit(code=1) from exc


def _checked_temporal_decay(value: str) -> float:
    """Refuse a ``--temporal-decay`` outside ``(0, 1]`` as a usage error."""
    try:
        return validate_temporal_decay(value, label="--temporal-decay")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _names_bundle_file(path: Path) -> bool:
    """Whether a path names a bundle entry on this filesystem."""
    if is_bundle_file(path.name):
        return True
    name = path.name.lower()
    if is_bundle_file(name):
        try:
            return path.samefile(path.with_name(name))
        except OSError:
            pass
    return False


def _input_uses_bundle_entry(source: Path, directory: Path) -> bool:
    """Check the input spelling and the intermediate links it traverses."""
    pending = [source]
    checked: set[Path] = set()
    while pending:
        path = pending.pop()
        for part in (path, *path.parents):
            # Resolve the parent only. An exact name in the bundle is replaced
            # even when it currently links to a file or directory elsewhere.
            entry = Path(os.path.realpath(part.parent)) / part.name
            if entry in checked:
                continue
            checked.add(entry)
            if _names_bundle_file(entry):
                if entry.parent == directory:
                    return True
                try:
                    # Windows can return a device-prefixed target from readlink.
                    if entry.parent.samefile(directory):
                        return True
                except OSError:
                    pass
            if entry.is_symlink():
                pending.append(entry.parent / os.readlink(entry))
    return False


def _refuse_input_in_bundle(
    input_option: str, input_path: str | None, out_dir: str
) -> None:
    """Refuse an input that the bundle about to be written would replace.

    A file in the output directory named like one of the bundle's -- a
    program, the manifest, the layout or a schedule summary -- would be
    overwritten, removed as stale, or read as part of the new bundle.
    """
    if not input_path:
        return
    source = Path(input_path)
    target = Path(os.path.realpath(out_dir))
    # A bundle file already there that is the input, through a symlink or a
    # hard link, also counts as an alias of the input.
    if _input_uses_bundle_entry(source, target) or (
        source.exists()
        and target.is_dir()
        and any(
            _one_file(str(entry), input_path)
            for entry in target.iterdir()
            if _names_bundle_file(entry)
        )
    ):
        raise typer.BadParameter(
            f"{input_option} {input_path} is, or is named like, a file of the bundle "
            f"written to {out_dir}; move it or choose another --out-dir"
        )


_Command = TypeVar("_Command", bound=Callable[..., Any])


def _reports_errors(command: _Command) -> _Command:
    """Report what the library refuses as a one-line error, not a traceback.

    A config that cannot map the circuit, a circuit Qiskit cannot route, or an
    output path that cannot be written ends the command with its message and
    exit code 1. A bad option value is still a usage error, exit code 2.
    """

    @functools.wraps(command)
    def reported(*args: Any, **kwargs: Any) -> Any:
        try:
            return command(*args, **kwargs)
        except (ValueError, TranspilerError, OSError) as exc:
            console.print(
                f"[bold red]Error:[/bold red] {escape(str(exc))}", highlight=False
            )
            raise typer.Exit(code=1) from exc

    return cast(_Command, reported)


def _blocking_ancestor(path: Path) -> Path | None:
    """The nearest existing ancestor of ``path`` if it is not a directory.

    A broken symlink counts as existing: no directory can be made in its place.
    """
    for ancestor in path.parents:
        if ancestor.exists() or ancestor.is_symlink():
            return None if ancestor.is_dir() else ancestor
    return None


def _check_output_path(path: Path) -> None:
    """Report filesystem errors encountered by option callbacks as usage errors."""
    try:
        _lstat_if_present(path)
    except NotADirectoryError:
        # Callers report the parent entry that obstructs this path.
        pass
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(f"{path} cannot be used: {exc}") from exc


def _is_existing_non_file(path: str) -> bool:
    """Whether a path is a device, pipe, directory or other non-file entry."""
    return is_windows_null(path) or (os.path.exists(path) and not os.path.isfile(path))


def _checked_output_file(value: str | None) -> str | None:
    """Refuse a file option that cannot be written, before any work is done.

    An empty value means the option was not given, as the commands read it.
    """
    if not value or is_windows_null(value):
        return value
    path = Path(value)
    _check_output_path(path)
    try:
        _refuse_a_directory(value)
        blocker = _blocking_ancestor(path)
        if blocker is not None:
            raise typer.BadParameter(
                f"{blocker} is not a directory, so {value} cannot be written"
            )
        if path.is_symlink() and not path.exists() and _link_target_unwritable(path):
            raise typer.BadParameter(f"{value} is a broken link that cannot be written")
    except OSError as exc:
        raise typer.BadParameter(f"{value} cannot be used: {exc}") from exc
    return value


def _refuse_a_directory(value: str) -> None:
    """Refuse a file option naming a directory, or ending in a directory's
    name: ``Path`` drops what makes it one, so ``out/`` would write ``out``."""
    if Path(value).is_dir():
        raise typer.BadParameter(f"{value} is a directory; name a file to write")
    if _names_a_directory(value):
        raise typer.BadParameter(f"{value} names a directory; name a file to write")


def _checked_plot_file(value: str | None) -> str | None:
    """As :func:`_checked_output_file`, for the file the plot is written to.

    Given a name without an extension, matplotlib strips its trailing dots
    and adds ``.png``; the option names that file, so it is the one checked,
    written -- in :func:`_plot_format`, so matplotlib renames nothing -- and
    reported. A directory's name, say ``results``, gets ``results.png``.
    """
    if not value:
        return value
    if _names_a_directory(value):
        raise typer.BadParameter(f"{value} names a directory; name a file to write")
    name = os.fspath(Path(value))
    if not os.path.splitext(name)[1][1:]:
        name = name.rstrip(".") + ".png"
    return _checked_output_file(name)


def _plot_format(name: str) -> str:
    """The format of a plot written to ``name``, as checked by
    :func:`_checked_plot_file`: its extension, or PNG where that added one
    ``os.path.splitext`` does not see, as in ``.png`` from ``...``."""
    return os.path.splitext(name)[1][1:].lower() or "png"


def _refuse_one_file_for_two(
    first_option: str, first: str | None, second_option: str, second: str | None
) -> None:
    """Refuse two outputs of one command naming the same file, where the
    second write would replace the first and the command report both, or
    one reached through the other as a directory, which cannot both be
    written."""
    if not first or not second:
        return
    if _one_file(first, second):
        raise typer.BadParameter(
            f"{second} is the {first_option} file; name another",
            param_hint=second_option,
        )
    if _passes_through(second, first) or _passes_through(first, second):
        raise typer.BadParameter(
            f"{second} and the {first_option} file {first} cannot both be "
            "written: one is reached through the other; name another",
            param_hint=second_option,
        )


def _passes_through(path: str, other: str) -> bool:
    """Whether reaching ``path`` goes through ``other`` as a directory.

    Each leading part of ``path`` is resolved on its own, so ``x/../y`` goes
    through ``x``, which :func:`os.path.realpath` drops while ``x`` does not
    exist yet.
    """
    target = os.path.realpath(other)
    parts = Path(path).parts
    return any(
        os.path.realpath(os.path.join(*parts[:depth])) == target
        for depth in range(1, len(parts))
    )


def _one_file(first: str, second: str) -> bool:
    """Whether two output names reach one regular file, now or once written.

    A device or a pipe, such as ``/dev/null``, takes both writes without
    one replacing the other.
    """
    same = os.path.realpath(first) == os.path.realpath(second)
    if not same:
        try:
            same = os.path.samefile(first, second)
        except OSError:
            same = False
    # By the name itself: the system follows /dev/stdout to its pipe, which
    # os.path.realpath cannot name.
    return same and not _is_existing_non_file(first)


def _refuse_replacing(first_option: str, first: str | None, second: str) -> None:
    """Refuse, just before writing ``second``, to replace the file ``first``
    has just been written to, under a name only that file's existence
    reveals as the same, such as another case of it, or a bind mount."""
    if first and _one_file(first, second):
        raise ValueError(
            f"{second} is the {first_option} file just written; not replacing it"
        )


def _refuse_input_output_alias(
    output_option: str,
    output: str | None,
    *,
    config: str | None = None,
    input_qasm: str | None = None,
    included_qasm: str | None = None,
) -> None:
    """Refuse a file output that would replace a command input."""
    if not output:
        return
    for option, source in (
        ("--config", config),
        ("--input-qasm", input_qasm),
        ("--input-qasm include", included_qasm),
    ):
        if source and _one_file(source, output):
            raise typer.BadParameter(
                f"{output} would replace {option} file {source}; name another",
                param_hint=output_option,
            )


def _checked_required_output_file(value: str) -> str:
    """As :func:`_checked_output_file`, for an option that always writes."""
    if not value:
        raise typer.BadParameter("name a file to write")
    checked = _checked_output_file(value)
    assert checked is not None
    return checked


def _checked_output_dir(value: str) -> str:
    """Refuse an ``--out-dir`` that is, or lies under, something other than a
    directory, or that is empty: a bundle replaces the files it finds, so an
    unset variable must not write it into the working directory."""
    if not value:
        raise typer.BadParameter("name a directory to write")
    path = Path(value)
    _check_output_path(path)
    try:
        if is_windows_null(value) or (
            (path.exists() or path.is_symlink()) and not path.is_dir()
        ):
            raise typer.BadParameter(f"{value} is not a directory")
        blocker = _blocking_ancestor(path)
        if blocker is not None:
            raise typer.BadParameter(
                f"{blocker} is not a directory, so {value} cannot be created"
            )
    except OSError as exc:
        raise typer.BadParameter(f"{value} cannot be used: {exc}") from exc
    return value


#: Partition strategies the mapping and compiling commands take.
_STRATEGIES = ("balanced", "cluster", "ebit", "tpccap", "tpccap_sa")


def _checked_strategy(value: str) -> str:
    """Refuse an unknown ``--strategy`` as a usage error naming the option."""
    if value not in _STRATEGIES:
        raise typer.BadParameter(f"must be one of: {', '.join(_STRATEGIES)}")
    return value


def _checked_strategies(value: str) -> str:
    """Refuse an unknown or repeated name in ``--strategies`` as a usage error."""
    try:
        _validate_strategy_sequence(
            [name.strip() for name in value.split(",") if name.strip()],
            label="--strategies",
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return value


def _require_room(
    n_qubits: int, cfg: MultiQPUConfig, *, param_hint: str | None = None
) -> None:
    """Refuse a circuit wider than the configured machine before compiling it."""
    available = cfg.total_physical_qubits()
    if n_qubits > available:
        raise typer.BadParameter(
            f"the circuit has {n_qubits} qubits, more than the {available} "
            "physical qubits the configuration provides",
            param_hint=param_hint,
        )


def _config_parse_errors() -> tuple[type[BaseException], ...]:
    """Return the exception types a bad config file raises.

    ``json.JSONDecodeError`` is a ``ValueError``, as are the field checks in
    ``MultiQPUConfig``; PyYAML raises its own hierarchy, and is optional, so it
    is added only when it is installed.
    """
    errors: tuple[type[BaseException], ...] = (ValueError,)
    if optional_module_available("yaml"):
        errors += (importlib.import_module("yaml").YAMLError,)
    return errors


def _load_config_or_default(config: str | None) -> MultiQPUConfig:
    """Load a config file, or fall back to defaults when none is given.

    Every way a config file can be wrong is reported as a CLI error rather than
    a traceback: a path that cannot be read, text neither parser accepts, and a
    document that parses but does not describe a buildable architecture --
    ``topology-info`` reads the inter-QPU graph without constructing one, so it
    used to report a table for a config every other command rejects.

    That includes the fields read lazily. The grid dimensions and
    ``inter_degree`` are read only when a coupling map is built, and the link
    and switch limits only when a schedule is estimated -- for
    ``compile-dist``, after partitioning and routing have already run -- so all
    of them are checked here, by the same code that reads them later. So are
    the transpiler settings, against Qiskit's own plugin and gate registries.
    ``load_config`` also raises
    ``RuntimeError`` when a YAML path is requested without the optional PyYAML
    dependency, whose message is the install hint, matching how the plotting
    extra is handled.
    """
    if config is None:
        return MultiQPUConfig()
    try:
        cfg = load_config(config)
        validate_architecture_config(cfg)
        validate_network_limits(cfg)
        validate_transpiler_settings(cfg)
        return cfg
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc
    except OSError as exc:
        raise typer.BadParameter(
            f"Unable to read --config file {config!r}: {exc}"
        ) from exc
    except _config_parse_errors() as exc:
        raise typer.BadParameter(f"Invalid --config file {config!r}: {exc}") from exc


def _dump_config_or_fail(cfg: MultiQPUConfig, out: str) -> None:
    """Write a config file, reporting a missing optional dependency cleanly."""
    try:
        dump_config(cfg, out)
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _load_plot_modules() -> tuple[Any, Any]:
    missing = [
        module_name
        for module_name in ("matplotlib.pyplot", "pandas")
        if not optional_module_available(module_name)
    ]
    if missing:
        raise typer.BadParameter("Plot requires extras: pip install -e '.[viz]'")
    return importlib.import_module("matplotlib.pyplot"), importlib.import_module(
        "pandas"
    )


def _pretty_config(cfg: MultiQPUConfig) -> None:
    t = Table(title="MultiQPUConfig")
    t.add_column("field")
    t.add_column("value")
    for k, v in cfg.__dict__.items():
        t.add_row(k, Text(str(v)))
    console.print(t)


@app.command()
@_reports_errors
def gen_config(
    out: str = typer.Option(
        "quport_config.json",
        callback=_checked_required_output_file,
        help="Output path. Use a .yaml/.yml suffix for YAML (needs quport\\[yaml]).",
    ),
) -> None:
    """Generate an example config file."""
    cfg = MultiQPUConfig()
    _dump_config_or_fail(cfg, out)
    _print_path(f"Wrote config to {out}")
    _pretty_config(cfg)


@app.command("topology-info")
@_reports_errors
def topology_info(
    config: str | None = typer.Option(None, help="Path to config JSON/YAML"),
) -> None:
    """Print structural metrics for the configured inter-QPU topology."""
    cfg = _load_config_or_default(config)
    metrics = topology_metrics(build_qpu_graph(cfg))

    t = Table(title="Inter-QPU Topology Metrics")
    t.add_column("metric")
    t.add_column("value")
    for key, value in asdict(metrics).items():
        if isinstance(value, float):
            t.add_row(key, f"{value:.6g}")
        else:
            t.add_row(key, str(value))
    console.print(t)


@app.command()
@_reports_errors
def map(
    n_logical: int | None = typer.Option(
        None, min=0, help="Number of logical qubits for generated random circuits"
    ),
    depth: int = typer.Option(20, min=0, help="Random circuit depth"),
    seed: int = typer.Option(0, min=0, help="Seed for random circuit + transpiler"),
    strategy: str = typer.Option(
        "tpccap",
        callback=_checked_strategy,
        help="Partition strategy: balanced, cluster, ebit, tpccap, tpccap_sa",
    ),
    config: str | None = typer.Option(None, help="Path to config JSON/YAML"),
    input_qasm: str | None = typer.Option(
        None,
        "--input-qasm",
        help="Load an OpenQASM 2/3 circuit instead of generating one",
    ),
    out: str | None = typer.Option(
        None, callback=_checked_output_file, help="Write mapped circuit as OpenQASM 3.0"
    ),
) -> None:
    """Map+transpile a single random circuit and print key metrics."""
    _refuse_input_output_alias("--out", out, config=config, input_qasm=input_qasm)
    cfg = _load_config_or_default(config)
    latency = LatencyModel()
    qc = _load_or_random_circuit(
        input_qasm=input_qasm,
        n_logical=n_logical,
        depth=depth,
        seed=seed,
        cfg=cfg,
        output_files=(("--out", out),),
    )

    res = map_and_transpile(qc, cfg, latency=latency, seed=seed, strategy=strategy)
    m = res.metrics

    console.print(
        f"[bold]SWAPs:[/bold] {m.swaps}  [bold]Remote2Q:[/bold] {m.remote_2q}  [bold]Depth:[/bold] {m.depth}"
    )
    console.print(
        f"[bold]Cost:[/bold] {res.cost.total:.2f} (local={res.cost.local:.2f}, remote={res.cost.remote:.2f})"
    )
    console.print(
        f"[bold]Times:[/bold] mapping={res.mapping_time_s:.4f}s  transpile={res.transpile_time_s:.4f}s"
    )

    if out:
        text = _qasm3_or_exit(res.mapped_circuit)
        _write_output_text(out, text)
        _print_path(f"Wrote mapped circuit to {out}")


@app.command()
@_reports_errors
def bench(
    n_logical: int = typer.Option(..., min=0, help="Number of logical qubits"),
    depth: int = typer.Option(20, min=0, help="Random circuit depth"),
    trials: int = typer.Option(10, min=0, help="Number of random circuits"),
    seed: int = typer.Option(0, min=0, help="Base seed"),
    strategies: str = typer.Option(
        "baseline,balanced,tpccap",
        callback=_checked_strategies,
        help="Comma-separated strategies: baseline,balanced,cluster,ebit,tpccap,tpccap_sa",
    ),
    config: str | None = typer.Option(None, help="Path to config JSON/YAML"),
    out: str = typer.Option(
        "results.csv", callback=_checked_required_output_file, help="Output CSV path"
    ),
) -> None:
    """Benchmark baseline vs QuPort on multiple random circuits."""
    _refuse_input_output_alias("--out", out, config=config)
    cfg = _load_config_or_default(config)
    latency = LatencyModel()
    _require_room(n_logical, cfg)

    strats = [s.strip() for s in strategies.split(",") if s.strip()]
    rows = benchmark_random_circuits(
        cfg,
        n_logical,
        depth,
        trials,
        seed=seed,
        latency=latency,
        out_csv=out,
        strategies=strats,
    )
    _print_path(f"Wrote {len(rows)} rows to {out}")
    _pretty_config(cfg)


@app.command()
@_reports_errors
def sweep(
    n_logical: int = typer.Option(..., min=0, help="Number of logical qubits"),
    depth: int = typer.Option(20, min=0, help="Random circuit depth"),
    trials: int = typer.Option(5, min=0, help="Trials per setting"),
    seed: int = typer.Option(0, min=0, help="Base seed"),
    out: str = typer.Option(
        "sweep.csv",
        callback=_checked_required_output_file,
        help="Output CSV summary",
    ),
    strategies: str = typer.Option(
        "baseline,balanced,tpccap",
        callback=_checked_strategies,
        help="Comma-separated strategies: baseline,balanced,cluster,ebit,tpccap,tpccap_sa",
    ),
    plot: str | None = typer.Option(
        None,
        callback=_checked_plot_file,
        help="Optional plot (requires quport\\[viz]), in the format its extension "
        "names; a name without one gets .png in place of any trailing dots",
    ),
) -> None:
    """Sweep multiple topologies and comm-port counts; save summary CSV."""
    _refuse_one_file_for_two("--out", out, "--plot", plot)
    comm_ports = (1, 2)
    largest = MultiQPUConfig(comm_qubits_per_qpu=max(comm_ports))
    _require_room(n_logical, largest, param_hint="--n-logical")
    if plot and _is_existing_non_file(out):
        raise typer.BadParameter(
            f"the plot is drawn from the --out CSV read back, and {out} is not a "
            "file to read it from",
            param_hint="--plot",
        )
    with ExitStack() as resources:
        if plot:
            plt, pd = _load_plot_modules()
            fig = plt.figure()
            resources.callback(plt.close, fig)
            plot_format = _plot_format(plot)
            formats = fig.canvas.get_supported_filetypes()
            if plot_format not in formats:
                raise typer.BadParameter(
                    f"unsupported plot format {plot_format!r}; choose one of "
                    f"{', '.join(sorted(formats))}",
                    param_hint="--plot",
                )

        sweep_topologies(
            n_logical=n_logical,
            depth=depth,
            trials=trials,
            seed=seed,
            out_csv=out,
            comm_ports=comm_ports,
            compute_per_qpu=largest.compute_qubits_per_qpu,
            n_qpus=largest.n_qpus,
            strategies=[s.strip() for s in strategies.split(",") if s.strip()],
        )
        _print_path(f"Wrote sweep summary to {out}")

        if plot:
            _refuse_replacing("--out", out, plot)
            # The sweep writes plain UTF-8 to a local path regardless of its
            # spelling. Read it as a stream so pandas cannot infer a codec or URL.
            with Path(out).open(encoding="utf-8", newline="") as csv_file:
                df = pd.read_csv(csv_file)
            axes = fig.add_subplot()
            method_labels = benchmark_method_labels()
            for method, rows in df.groupby("method"):
                axes.scatter(
                    rows["ports"],
                    rows["cost_mean"],
                    label=method_labels.get(float(method), str(method)),
                )
            axes.set_xlabel("comm ports per QPU")
            axes.set_ylabel("mean estimated cost")
            if not df.empty:
                axes.legend()
            _refuse_a_directory(plot)
            with stage_output(Path(plot), stage_linked_files=True) as staged:
                _refuse_replacing("--out", out, plot)
                try:
                    fig.savefig(
                        staged, format=plot_format, dpi=180, bbox_inches="tight"
                    )
                except RuntimeError as exc:
                    raise ValueError(f"Cannot save plot {plot!r}: {exc}") from exc
            _print_path(f"Wrote plot to {plot}")


@app.command()
@_reports_errors
def schedule(
    n_logical: int | None = typer.Option(
        None, min=0, help="Number of logical qubits for generated random circuits"
    ),
    depth: int = typer.Option(20, min=0, help="Random circuit depth"),
    seed: int = typer.Option(0, min=0, help="Seed"),
    strategy: str = typer.Option(
        "tpccap",
        callback=_checked_strategy,
        help="Partition strategy: balanced, cluster, ebit, tpccap, tpccap_sa",
    ),
    config: str | None = typer.Option(None, help="Path to config JSON/YAML"),
    input_qasm: str | None = typer.Option(
        None,
        "--input-qasm",
        help="Load an OpenQASM 2/3 circuit instead of generating one",
    ),
) -> None:
    """Estimate parallel multi-QPU makespan for a mapped random circuit."""
    from .schedule import estimate_parallel_makespan_layered

    cfg = _load_config_or_default(config)
    latency = LatencyModel()
    qc = _load_or_random_circuit(
        input_qasm=input_qasm,
        n_logical=n_logical,
        depth=depth,
        seed=seed,
        cfg=cfg,
    )
    res = map_and_transpile(qc, cfg, latency=latency, seed=seed, strategy=strategy)
    arch = MultiQPUArchitecture(cfg)
    summ = estimate_parallel_makespan_layered(res.mapped_circuit, arch, latency)
    console.print(
        f"[bold]Makespan:[/bold] {summ.makespan:.2f}  [bold]RemoteOps:[/bold] {summ.remote_ops}  [bold]Layers:[/bold] {summ.steps}"
    )


@app.command()
@_reports_errors
def split(
    n_logical: int | None = typer.Option(
        None, min=0, help="Number of logical qubits for generated random circuits"
    ),
    depth: int = typer.Option(20, min=0, help="Random circuit depth"),
    seed: int = typer.Option(0, min=0, help="Seed"),
    strategy: str = typer.Option(
        "tpccap",
        callback=_checked_strategy,
        help="Partition strategy: balanced, cluster, ebit, tpccap, tpccap_sa",
    ),
    config: str | None = typer.Option(None, help="Path to config JSON/YAML"),
    input_qasm: str | None = typer.Option(
        None,
        "--input-qasm",
        help="Load an OpenQASM 2/3 circuit instead of generating one",
    ),
    out_dir: str = typer.Option(
        "distributed_out",
        callback=_checked_output_dir,
        help="Output directory for per-QPU QASM files",
    ),
) -> None:
    """Split a mapped circuit into per-QPU local circuits + remote-op list (JSON).

    Writes qpu_<id>.qasm per QPU, remote_ops.json, and layout.json with each
    input qubit's initial and final positions and an identity local permutation.
    """
    from .distributed import split_into_qpus

    _refuse_input_in_bundle("--input-qasm", input_qasm, out_dir)
    _refuse_input_in_bundle("--config", config, out_dir)
    cfg = _load_config_or_default(config)
    latency = LatencyModel()
    qc = _load_or_random_circuit(
        input_qasm=input_qasm,
        n_logical=n_logical,
        depth=depth,
        seed=seed,
        cfg=cfg,
        out_dir=out_dir,
    )
    _preflight_bundle_output(out_dir)
    res = map_and_transpile(qc, cfg, latency=latency, seed=seed, strategy=strategy)
    arch = MultiQPUArchitecture(cfg)
    prog = split_into_qpus(res.mapped_circuit, arch)

    files = {
        f"qpu_{qpu}.qasm": _qasm3_or_exit(circuit, input_names=prog.qasm_input_names)
        for qpu, circuit in prog.local_circuits.items()
    }
    files["remote_ops.json"] = _render_remote_ops_json(
        prog.remote_ops, circuits=prog.local_circuits
    )
    files["layout.json"] = _layout_text(
        *_mapped_layouts(res.mapped_circuit),
        routing_permutation=list(range(arch.n_phys)),
    )
    _write_bundle_files(out_dir, files)

    _print_path(
        f"Wrote {len(prog.local_circuits)} local circuits and {len(prog.remote_ops)} remote ops to {out_dir}"
    )


@app.command()
@_reports_errors
def ebits(
    n_logical: int | None = typer.Option(
        None, min=0, help="Number of logical qubits for generated random circuits"
    ),
    depth: int = typer.Option(20, min=0, help="Random circuit depth"),
    seed: int = typer.Option(0, min=0, help="Seed for random circuit + transpiler"),
    strategy: str = typer.Option(
        "ebit",
        callback=_checked_strategy,
        help="Partition strategy: balanced, cluster, ebit, tpccap, tpccap_sa",
    ),
    config: str | None = typer.Option(None, help="Path to config JSON/YAML"),
    input_qasm: str | None = typer.Option(
        None,
        "--input-qasm",
        help="Load an OpenQASM 2/3 circuit instead of generating one",
    ),
    out: str | None = typer.Option(
        None,
        callback=_checked_output_file,
        help="Optional JSON path for the full entanglement plan",
    ),
    emit_qasm: str | None = typer.Option(
        None,
        "--emit-qasm",
        callback=_checked_output_file,
        help=(
            "Optional OpenQASM 3 path for the executable telegate circuit "
            "(explicit EPR pairs, mid-circuit measurement, and feedforward)"
        ),
    ),
    verify: bool = typer.Option(
        False,
        "--verify",
        help=(
            "Check by state-vector simulation that the emitted protocol "
            "reproduces the mapped circuit (small circuits only)"
        ),
    ),
) -> None:
    """Report EPR-pair (e-bit) demand after communication aggregation.

    Compares the entanglement a per-gate telegate compiler would consume against
    the aggregated plan, then schedules that plan against the configured
    comm-port and link budgets.
    """
    _refuse_one_file_for_two("--out", out, "--emit-qasm", emit_qasm)
    _refuse_input_output_alias("--out", out, config=config, input_qasm=input_qasm)
    _refuse_input_output_alias(
        "--emit-qasm", emit_qasm, config=config, input_qasm=input_qasm
    )
    cfg = _load_config_or_default(config)
    latency = LatencyModel()
    qc = _load_or_random_circuit(
        input_qasm=input_qasm,
        n_logical=n_logical,
        depth=depth,
        seed=seed,
        cfg=cfg,
        output_files=(("--out", out), ("--emit-qasm", emit_qasm)),
    )

    res = compile_distributed(qc, cfg, latency=latency, seed=seed, strategy=strategy)
    plan = res.aggregation
    report = res.ebits
    sched = res.entanglement_schedule

    table = Table(title="Entanglement Demand")
    table.add_column("metric")
    table.add_column("value")
    table.add_row("cross-QPU gates", str(plan.remote_gates))
    table.add_row("EPR pairs (aggregated)", str(plan.epr_pairs))
    table.add_row("EPR pairs (per gate)", str(plan.baseline_epr_pairs))
    table.add_row("saved", f"{plan.reduction * 100:.1f}%")
    table.add_row("blocks", str(len(plan.blocks)))
    table.add_row("port evictions", str(plan.evictions))
    table.add_row("peak cat copies per QPU", str(list(plan.peak_cat_copies)))
    table.add_row("e-bits (port-unconstrained)", str(report.ebits))
    table.add_row("packets reaching another QPU", str(report.active_packets))
    table.add_row("makespan (entanglement-aware)", f"{sched.makespan:.2f}")
    table.add_row("makespan (topology-aware)", f"{res.schedule.makespan:.2f}")
    table.add_row("unschedulable gates", str(sched.unschedulable_gates))
    console.print(table)

    if sched.unschedulable_gates and (emit_qasm or verify):
        action = "emit QASM" if emit_qasm else "verify this plan"
        raise typer.BadParameter(
            f"Cannot {action}. Some remote gates are unschedulable."
        )

    arch = MultiQPUArchitecture(cfg)
    if out:
        problems = audit_entanglement_schedule(
            sched, res.physical_circuit, arch, latency, plan=plan
        )
        if problems:
            console.print("[bold red]Entanglement schedule is inconsistent:[/bold red]")
            for problem in problems[:10]:
                console.print(f"  {escape(problem)}")
            raise typer.Exit(code=1)

        plan_text = json.dumps(
            {
                "aggregation": plan.to_dict(),
                "ebits": report.to_dict(),
                "schedule": sched.to_dict(),
            },
            indent=2,
            allow_nan=False,
        )

    if emit_qasm or verify:
        from .protocol import build_telegate_circuit, verify_telegate_equivalence

    if emit_qasm:
        program = build_telegate_circuit(
            res.physical_circuit, arch, plan, coherent=False
        )
        text = _qasm3_or_exit(program.circuit)

    if verify:
        try:
            equivalent = verify_telegate_equivalence(res.physical_circuit, arch, plan)
        except ValueError as exc:
            raise typer.BadParameter(f"Cannot verify this plan: {exc}") from exc
        if equivalent:
            console.print("[bold green]Verified:[/bold green] protocol matches circuit")
        else:
            console.print("[bold red]Verification failed[/bold red]")
            raise typer.Exit(code=1)

    rollback_plan = False
    companion_committed = False

    def mark_companion_committed(_path: Path, _observed: os.stat_result) -> None:
        nonlocal companion_committed
        companion_committed = True

    with ExitStack() as recovery, ExitStack() as outputs:
        staged_program = None
        if out and emit_qasm and not _is_existing_non_file(emit_qasm):
            # Finish preparing the companion file before publishing the plan.
            # Devices keep their original sequential stream writes.
            staged_program = outputs.enter_context(
                stage_output(
                    Path(emit_qasm),
                    stage_linked_files=True,
                    _published=mark_companion_committed,
                    _recover_partial=True,
                )
            )
            staged_program.write_text(text, encoding="utf-8")
        if out:
            rollback_plan = staged_program is not None and not _is_existing_non_file(
                out
            )
            if rollback_plan:
                with stage_output_with_rollback(
                    Path(out), recovery, lambda: companion_committed
                ) as staged_plan:
                    staged_plan.write_text(plan_text, encoding="utf-8")
            else:
                _write_output_text(out, plan_text)
                _print_path(f"Wrote entanglement plan to {out}")
        if emit_qasm:
            _refuse_replacing("--out", out, emit_qasm)
            if staged_program is None:
                _write_output_text(emit_qasm, text)
    if rollback_plan:
        _print_path(f"Wrote entanglement plan to {out}")
    if emit_qasm:
        _print_path(
            f"Wrote telegate circuit ({program.n_ancillas} protocol ancillas) "
            f"to {emit_qasm}"
        )


@app.command()
@_reports_errors
def optimal(
    n_logical: int | None = typer.Option(
        None, min=0, help="Number of logical qubits for generated random circuits"
    ),
    depth: int = typer.Option(12, min=0, help="Random circuit depth"),
    seed: int = typer.Option(0, min=0, help="Seed for random circuit + transpiler"),
    strategy: str = typer.Option(
        "ebit",
        callback=_checked_strategy,
        help="Partition strategy to score: balanced, cluster, ebit, tpccap, tpccap_sa",
    ),
    config: str | None = typer.Option(None, help="Path to config JSON/YAML"),
    input_qasm: str | None = typer.Option(
        None,
        "--input-qasm",
        help="Load an OpenQASM 2/3 circuit instead of generating one",
    ),
    max_nodes: int = typer.Option(
        DEFAULT_MAX_NODES,
        "--max-nodes",
        min=1,
        help="Branch-and-bound node budget; exhausting it reports a bound, not a proof",
    ),
    out: str | None = typer.Option(
        None,
        callback=_checked_output_file,
        help="Optional JSON path for the gap report",
    ),
) -> None:
    """Score a strategy's partition against the exact optimum.

    Solves the same instance exactly by branch and bound and reports how much
    the heuristic leaves on the table, under both the classical cut objective
    and the e-bit objective. The tree is over set partitions, so this is for
    calibration on small instances -- roughly a dozen qubits -- not compiling.
    """
    _refuse_input_output_alias("--out", out, config=config, input_qasm=input_qasm)
    cfg = _load_config_or_default(config)
    qc = _load_or_random_circuit(
        input_qasm=input_qasm,
        n_logical=n_logical,
        depth=depth,
        seed=seed,
        cfg=cfg,
        output_files=(("--out", out),),
    )

    res = compile_distributed(qc, cfg, seed=seed, strategy=strategy)
    # Gate counts with each block's operands tied, as compile_distributed ties
    # them: what balanced and cluster partition on. tpccap, tpccap_sa and ebit
    # partition on time-decayed weights, so for them the cut gap is measured on
    # plain counts, not on the weights they optimised.
    weights = extract_twoq_weights(res.basis_circuit, block_operands=True)
    capacity = cfg.capacity_per_qpu()

    table = Table(title=f"Optimality gap ({strategy}, {res.basis_circuit.num_qubits}q)")
    table.add_column("objective")
    table.add_column("heuristic", justify="right")
    table.add_column("optimal", justify="right")
    table.add_column("gap", justify="right")
    table.add_column("proved", justify="right")

    payload: dict[str, Any] = {"strategy": strategy, "n_qpus": cfg.n_qpus}
    objectives: tuple[tuple[Objective, dict[str, Any]], ...] = (
        ("cut", {"weights": weights}),
        ("ebits", {"packets": res.packets}),
    )
    for objective, kwargs in objectives:
        try:
            gap = partition_gap(
                res.partition,
                cfg.n_qpus,
                capacity,
                objective=objective,
                max_nodes=max_nodes,
                **kwargs,
            )
        except ValueError as exc:
            # A heuristic below a proved optimum is a bug in one of the two, not
            # a bad command line, so say which comparison failed and stop.
            console.print(f"[bold red]{objective}:[/bold red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc
        # Without a proof, `optimal` is only an upper bound on the true optimum,
        # so the computed gap is a lower bound on the real one -- and can even
        # come out negative. Render it as the bound it is rather than as a
        # number that reads like a measurement.
        if gap.proved_optimal:
            rendered = f"{gap.relative * 100:.1f}%"
        else:
            rendered = f">= {max(gap.relative, 0.0) * 100:.1f}%"
        table.add_row(
            objective,
            f"{gap.heuristic:g}",
            f"{gap.optimal:g}",
            rendered,
            "yes" if gap.proved_optimal else "no",
        )
        payload[objective] = {
            "heuristic": gap.heuristic,
            "optimal": gap.optimal,
            "absolute": gap.absolute,
            # `relative` is infinite when the optimum is zero and the heuristic
            # is not. JSON has no infinity, so that case is written as null
            # rather than as a finite number that would misreport it.
            "relative": gap.relative if math.isfinite(gap.relative) else None,
            "proved_optimal": gap.proved_optimal,
        }

    console.print(table)
    if not all(payload[key]["proved_optimal"] for key in ("cut", "ebits")):
        console.print(
            "[yellow]Node budget exhausted:[/yellow] the reported optimum is an "
            "upper bound, so the true gap is at least as large as shown."
        )

    if out:
        _write_output_text(out, json.dumps(payload, indent=2, allow_nan=False))
        _print_path(f"Wrote gap report to {out}")


@app.command()
@_reports_errors
def migrate(
    n_logical: int | None = typer.Option(
        None, min=0, help="Number of logical qubits for generated random circuits"
    ),
    depth: int = typer.Option(20, min=0, help="Random circuit depth"),
    seed: int = typer.Option(0, min=0, help="Seed for random circuit + transpiler"),
    strategy: str = typer.Option(
        "ebit",
        callback=_checked_strategy,
        help="Partition strategy for the static placement to improve on",
    ),
    windows: int = typer.Option(
        3, min=1, help="Number of time windows to cut the instruction stream into"
    ),
    migration_cost: int = typer.Option(
        1,
        "--migration-cost",
        min=0,
        help="EPR pairs to teleport one qubit between QPUs",
    ),
    config: str | None = typer.Option(None, help="Path to config JSON/YAML"),
    input_qasm: str | None = typer.Option(
        None,
        "--input-qasm",
        help="Load an OpenQASM 2/3 circuit instead of generating one",
    ),
    out: str | None = typer.Option(
        None,
        callback=_checked_output_file,
        help="Optional JSON path for the placement plan",
    ),
) -> None:
    """Report what letting qubits move between QPUs mid-circuit would save.

    Cuts the instruction stream into windows, gives each its own placement, and
    charges a teleport for every qubit whose QPU changes between neighbouring
    windows. The search starts from the static placement, so the reported plan
    never costs more than holding one assignment for the whole circuit.
    """
    _refuse_input_output_alias("--out", out, config=config, input_qasm=input_qasm)
    cfg = _load_config_or_default(config)
    qc = _load_or_random_circuit(
        input_qasm=input_qasm,
        n_logical=n_logical,
        depth=depth,
        seed=seed,
        cfg=cfg,
        output_files=(("--out", out),),
    )

    res = compile_distributed(qc, cfg, seed=seed, strategy=strategy)
    capacity = cfg.capacity_per_qpu()

    window_ranges = split_windows(res.packets, windows)
    result = optimize_temporal_partition(
        res.packets,
        res.partition,
        cfg.n_qpus,
        capacity,
        window_ranges,
        migration_cost=migration_cost,
        seed=seed,
    )

    table = Table(title=f"Time-varying placement ({len(window_ranges)} windows)")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("EPR pairs, seed placement", str(result.static_cost))
    table.add_row("EPR pairs, best static", str(result.stationary_cost))
    table.add_row("EPR pairs, time-varying", str(result.cost.total))
    table.add_row("  of which cat copies", str(result.cost.packet_ebits))
    table.add_row("  of which teleported gates", str(result.cost.unpackable_ebits))
    table.add_row("  of which migrations", str(result.cost.migration_ebits))
    table.add_row("qubit migrations", str(result.cost.moves))
    table.add_row("saved vs seed", f"{result.reduction * 100:.1f}%")
    table.add_row("saved by migration", f"{result.migration_reduction * 100:.1f}%")
    table.add_row("search passes", str(result.passes))
    console.print(table)

    for qubit, boundary, source, target in result.partition.migrations():
        console.print(
            f"  qubit {qubit}: QPU {source} -> {target} after window {boundary}"
        )

    if out:
        _write_output_text(
            out,
            json.dumps(
                {
                    "strategy": strategy,
                    "n_qpus": cfg.n_qpus,
                    "migration_cost": migration_cost,
                    "seed_ebits": result.static_cost,
                    "best_static_ebits": result.stationary_cost,
                    "temporal_ebits": result.cost.total,
                    "packet_ebits": result.cost.packet_ebits,
                    "unpackable_ebits": result.cost.unpackable_ebits,
                    "migration_ebits": result.cost.migration_ebits,
                    "moves": result.cost.moves,
                    "reduction_vs_seed": result.reduction,
                    "reduction_by_migration": result.migration_reduction,
                    "passes": result.passes,
                    "plan": result.partition.to_dict(),
                },
                indent=2,
                allow_nan=False,
            ),
        )
        _print_path(f"Wrote placement plan to {out}")


@app.command()
@_reports_errors
def compile_dist(
    n_logical: int | None = typer.Option(
        None, min=0, help="Number of logical qubits for generated random circuits"
    ),
    depth: int = typer.Option(20, min=0, help="Random circuit depth"),
    seed: int = typer.Option(0, min=0, help="Seed for random circuit + transpiler"),
    strategy: str = typer.Option(
        "tpccap_sa",
        callback=_checked_strategy,
        help="Partition strategy: balanced, cluster, ebit, tpccap, tpccap_sa",
    ),
    temporal_decay: float = typer.Option(
        0.98,
        parser=_checked_temporal_decay,
        metavar="FLOAT",
        help="Time-decay factor for 2Q weights (<=1). Use 1 for uniform.",
    ),
    config: str | None = typer.Option(None, help="Path to config JSON/YAML"),
    input_qasm: str | None = typer.Option(
        None,
        "--input-qasm",
        help="Load an OpenQASM 2/3 circuit instead of generating one",
    ),
    out_dir: str = typer.Option(
        "compile_out",
        callback=_checked_output_dir,
        help="Output directory (per-QPU QASM3 + remote/schedule JSON)",
    ),
) -> None:
    """Distributed compile (no cross-QPU SWAPs).

    Outputs:
      - qpu_<id>_routed.qasm : routed per-QPU local programs
      - remote_ops.json     : ordered remote-op trace, in the routed programs'
        physical-qubit labelling
      - layout.json         : each input qubit's initial and final positions,
        and the full local-routing permutation of physical qubits
      - schedule.json       : topology-aware schedule summary
      - schedule_trace.json : detailed per-layer/per-round communication plan with absolute timing
      - entanglement_plan.json : aggregated EPR blocks, e-bit report, and the
        entanglement-aware schedule summary
    """
    _refuse_input_in_bundle("--input-qasm", input_qasm, out_dir)
    _refuse_input_in_bundle("--config", config, out_dir)
    cfg = _load_config_or_default(config)
    latency = LatencyModel()
    qc = _load_or_random_circuit(
        input_qasm=input_qasm,
        n_logical=n_logical,
        depth=depth,
        seed=seed,
        cfg=cfg,
        out_dir=out_dir,
    )
    _preflight_bundle_output(out_dir)

    res = compile_distributed(
        qc,
        cfg,
        latency=latency,
        seed=seed,
        strategy=strategy,
        temporal_decay=temporal_decay,
    )

    arch = MultiQPUArchitecture(cfg)
    # The trace is written for downstream consumers to schedule against, and a
    # consumer cannot tell a sound manifest from a self-consistent-looking wrong
    # one. Re-derive its numbers before shipping it, and refuse to ship a
    # manifest that does not add up.
    inconsistencies = audit_topology_schedule_plan(
        res.schedule_plan, arch, latency, res.physical_circuit
    )
    if inconsistencies:
        console.print("[bold red]Schedule plan is inconsistent:[/bold red]")
        for problem in inconsistencies[:10]:
            console.print(f"  {escape(problem)}")
        if len(inconsistencies) > 10:
            console.print(f"  ... and {len(inconsistencies) - 10} more")
        raise typer.Exit(code=1)

    entanglement_problems = audit_entanglement_schedule(
        res.entanglement_schedule,
        res.physical_circuit,
        arch,
        latency,
        plan=res.aggregation,
    )
    if entanglement_problems:
        console.print("[bold red]Entanglement schedule is inconsistent:[/bold red]")
        for problem in entanglement_problems[:10]:
            console.print(f"  {escape(problem)}")
        raise typer.Exit(code=1)

    files = {
        f"qpu_{qpu}_routed.qasm": _qasm3_or_exit(
            circuit, input_names=res.program.qasm_input_names
        )
        for qpu, circuit in res.local_routed.items()
    }
    # The manifest uses the physical positions in the routed programs. Local
    # routing can permute qubits within a QPU.
    files["remote_ops.json"] = _render_remote_ops_json(
        res.routed_remote_ops, circuits=res.local_routed
    )
    initial, _ = _mapped_layouts(res.physical_circuit)
    routing_permutation = _local_routing_permutation(res.local_routed, arch)
    files["layout.json"] = _layout_text(
        initial,
        [routing_permutation[phys] for phys in initial],
        routing_permutation=routing_permutation,
    )
    files["schedule.json"] = json.dumps(
        res.schedule.to_dict(), indent=2, allow_nan=False
    )
    files["schedule_trace.json"] = json.dumps(
        res.schedule_plan.to_dict(), indent=2, allow_nan=False
    )
    files["entanglement_plan.json"] = json.dumps(
        {
            "aggregation": res.aggregation.to_dict(),
            "ebits": res.ebits.to_dict(),
            "schedule": res.entanglement_schedule.to_dict(),
        },
        indent=2,
        allow_nan=False,
    )
    _write_bundle_files(out_dir, files)

    swaps_total = sum(m.get("swap", 0) for m in res.local_metrics.values())
    console.print(
        f"[bold]Remote2Q:[/bold] {res.global_metrics.remote_2q}  [bold]Local SWAPs:[/bold] {swaps_total}"
    )
    console.print(
        f"[bold]EPR pairs:[/bold] {res.aggregation.epr_pairs} "
        f"(un-aggregated {res.aggregation.baseline_epr_pairs}, "
        f"saved {res.aggregation.reduction * 100:.1f}%)  "
        f"[bold]Blocks:[/bold] {len(res.aggregation.blocks)}"
    )
    console.print(
        f"[bold]Makespan (topology-aware):[/bold] {res.schedule.makespan:.2f}  [bold]Remote rounds:[/bold] {res.schedule.remote_rounds}"
    )
    console.print(
        f"[bold]Makespan (entanglement-aware):[/bold] {res.entanglement_schedule.makespan:.2f}"
    )
    console.print(
        f"[bold]Times:[/bold] mapping={res.mapping_time_s:.4f}s  local_transpile={res.local_transpile_time_s:.4f}s"
    )
    _print_path(f"Wrote artifacts to {out_dir}")
