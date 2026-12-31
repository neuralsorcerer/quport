# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import re
from math import pi
from pathlib import Path

import pytest
import typer

pytest.importorskip("qiskit")

from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import ForLoopOp, Gate
from qiskit.circuit.classical.expr import Var
from qiskit.exceptions import MissingOptionalLibraryError
from rich.text import Text
from typer.testing import CliRunner

from quport.cli import _load_or_random_circuit, _load_qasm_circuit, _qasm_version, app


def _diagnostic_text(output: str) -> str:
    """Read the message across Rich panel lines and ANSI styles."""
    plain = Text.from_ansi(output).plain
    return " ".join(plain.replace("│", "").split())


@pytest.mark.parametrize(
    ("angle", "expected"),
    [("1 / 2 ** 3", 0.0), ("2.0 ** -3", 0.125), ("1 / (2 ** -3)", 8.0)],
)
def test_loads_numeric_scalar_phase_powers(
    tmp_path: Path, angle: str, expected: float
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    path = tmp_path / "scalar.qasm"
    path.write_text(f"OPENQASM 3.0;\ngphase({angle});\n", encoding="utf-8")
    assert Operator(_load_qasm_circuit(str(path))).data[0, 0] == pytest.approx(
        exp(1j * expected), abs=1e-15
    )


@pytest.mark.parametrize(
    "gate", ["rx(theta ** 2) q[0];", "ctrl @ gphase(theta ** 2) q[0];"]
)
def test_scalar_phase_power_loading_leaves_other_gate_arguments_to_qiskit(
    tmp_path: Path, gate: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "gate.qasm"
    path.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
        "input float[64] theta;\nqubit[1] q;\ngphase(theta ** 2);\n"
        f"{gate}\n",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="unsupported binary operation"):
        _load_qasm_circuit(str(path))


@pytest.mark.parametrize(
    "gate", ["rx(sin(theta)) q[0];", "ctrl @ gphase(sin(theta)) q[0];"]
)
def test_scalar_phase_function_loading_leaves_other_gate_arguments_to_qiskit(
    tmp_path: Path, gate: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "gate.qasm"
    path.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
        "input float[64] theta;\nqubit[1] q;\ngphase(0.25);\n"
        f"{gate}\n",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="FunctionCall"):
        _load_qasm_circuit(str(path))


def _write_small_config(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "n_qpus": 2,
                "compute_qubits_per_qpu": 2,
                "comm_qubits_per_qpu": 1,
                "intra_topology": "clique",
                "inter_topology": "switch",
                "optimization_level": 0,
            }
        ),
        encoding="utf-8",
    )


def _write_qasm(path: Path, *, leading_text: str = "") -> None:
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 2)
    path.write_text(leading_text + qasm2.dumps(circuit), encoding="utf-8")


@pytest.mark.parametrize(
    ("source", "version"),
    [
        ("OPENQASM 2.0;\n", 2),
        ("\ufeff  // generated file\nOPENQASM 2.0;\n", 2),
        ("/* block comment */\nOPENQASM 3.0;\n", 3),
        ("/* unterminated block comment", None),
        ("qreg q[1];\n", None),
        ("// trailing line comment with no newline", None),
        ("// one\n// two\nOPENQASM 3;\n", 3),
        ("// leading comment\r\nOPENQASM\v\f3.0042\t;", 3),
        ("// leading comment\rOPENQASM 3.0;", None),
        ("OPENQASM 3.1;\n", 3),
        ("OPENQASM// version follows\n2.0 // comment\n;\n", 2),
        ("OPENQASM// version follows\r\n2// comment\r;\n", 2),
        ("OPENQASM3;", None),
        ("OPENQASM\u00a03;", None),
        ("OPENQASM 3.;", None),
        ("OPENQASM 3.\u0661;", None),
        ("OPENQASM 3 /* block comment */;", 3),
        ("OPENQASM 03.0 /* block comment ; */;", 3),
        ("OPENQASM 3.0 /* unterminated comment ;", None),
        ("OPENQASM 2.0 /* block comment */;", None),
        ("OPENQASM 3 // ;", None),
        ("OPENQASM 4.0;\n", None),
    ],
)
def test_qasm_version_detects_headers_after_leading_comments(
    source: str, version: int | None
) -> None:
    assert _qasm_version(source) == version


def test_qasm_version_scans_many_comments() -> None:
    leading = "/* generated file */\n" * 2_000
    comments = "// generated header comment\n" * 2_000
    source = f"{leading}OPENQASM{comments}3.0{comments}"
    assert _qasm_version(source + ";") == 3
    assert _qasm_version(source) is None


def test_input_qasm_loader_accepts_qasm2_with_leading_comments(tmp_path: Path) -> None:
    input_path = tmp_path / "commented.qasm"
    _write_qasm(input_path, leading_text="// created by external tool\n")

    circuit = _load_or_random_circuit(
        input_qasm=str(input_path),
        n_logical=None,
        depth=0,
        seed=0,
    )

    assert circuit.num_qubits == 3


@pytest.mark.parametrize("version", ["3.0", "3.1"])
def test_input_qasm_loader_reports_missing_qasm3_importer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    input_path = tmp_path / "input.qasm"
    input_path.write_text(f"OPENQASM {version};\nqubit[1] q;\n", encoding="utf-8")

    def _missing_importer(source: str) -> QuantumCircuit:
        raise MissingOptionalLibraryError(
            libname="qiskit_qasm3_import",
            name="loading from OpenQASM 3",
            pip_install="pip install qiskit_qasm3_import",
        )

    monkeypatch.setattr("quport.cli.qasm3.loads", _missing_importer)

    with pytest.raises(typer.BadParameter, match="qiskit_qasm3_import"):
        _load_or_random_circuit(
            input_qasm=str(input_path),
            n_logical=None,
            depth=0,
            seed=0,
        )


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        ("gphase(theta + 1e-15);", 1e-15),
        ("gphase(theta / 2 - 1e-15);", -1e-15),
        ("gphase(theta); gphase(1e-15);", 1e-15),
        ("gphase(1e-15); gphase(theta);", 1e-15),
        ("inv @ gphase(theta + 1e-15);", -1e-15),
        ("pow(3) @ gphase(theta + 1e-15);", 3e-15),
        ("gphase(theta + ((1.0e16 + 1e-15) - 1.0e16));", 0.0),
    ],
)
def test_input_qasm_loader_keeps_small_symbolic_phase_offsets(
    tmp_path: Path, phase: str, expected: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    path = tmp_path / "phase.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q; " + phase,
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(str(path))
    bound = circuit.assign_parameters({"theta": 0})
    assert Operator(bound).data[0, 0] == pytest.approx(
        1 + expected * 1j, rel=0, abs=2e-16
    )


@pytest.mark.parametrize("phase", ["gphase(-1e-17);", "inv @ gphase(1e-17);"])
def test_input_qasm_loader_keeps_negative_numeric_phase_below_modulo_precision(
    tmp_path: Path, phase: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    path = tmp_path / "tiny_phase.qasm"
    path.write_text("OPENQASM 3.0; qubit q; " + phase, encoding="utf-8")
    circuit = _load_qasm_circuit(str(path))
    assert Operator(circuit).data[0, 0] == pytest.approx(1 - 1e-17j, rel=0, abs=1e-20)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((1.0, 1e-17, -1.0), 1e-17),
        ((1e-17, 1.0, -1.0), 1e-17),
        ((-1.0, 1e-17, 1.0), 1e-17),
        ((1.0, -1e-17, -1.0), -1e-17),
        ((1.0, -0.9999999999999999), 2**-53),
        ((1.0, 5e-324, -1.0), 5e-324),
    ],
)
def test_input_qasm_loader_preserves_numeric_phase_cancellation(
    tmp_path: Path, values: tuple[float, ...], expected: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    path = tmp_path / "cancelling_phase.qasm"
    path.write_text(
        "OPENQASM 3.0; qubit q; " + " ".join(f"gphase({value});" for value in values),
        encoding="utf-8",
    )
    assert Operator(_load_qasm_circuit(str(path))).data[0, 0].imag == expected


@pytest.mark.parametrize(
    ("statements", "offset"),
    [
        ("gphase(theta); gphase(1); gphase(-0.9999999999999999);", 2**-53),
        ("gphase(1); gphase(theta); gphase(-0.9999999999999999);", 2**-53),
        ("gphase(theta + 1); gphase(-0.9999999999999999);", 2**-53),
        ("gphase(theta); gphase(0.1); gphase(0.2); gphase(-0.3);", 2**-55),
    ],
)
def test_input_qasm_loader_keeps_cancelling_offsets_beside_symbolic_phases(
    tmp_path: Path, statements: str, offset: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    path = tmp_path / "mixed_phase.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q; " + statements,
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(str(path)).assign_parameters({"theta": 0})
    assert Operator(circuit).data[0, 0].imag == offset


@pytest.mark.parametrize(
    ("phase", "theta", "expected"),
    [
        ("pow(0.5) @ gphase(3*pi/2);", 0.0, -pi / 4),
        ("pow(theta) @ gphase(3*pi/2);", 0.5, -pi / 4),
        ("pow(0.5) @ inv @ gphase(pi);", 0.0, pi / 2),
        ("pow(0.5) @ inv @ gphase(abs(-pi));", 0.0, pi / 2),
        ("pow(0.5) @ inv @ gphase(conj(abs(-pi)));", 0.0, pi / 2),
        ("inv @ pow(0.5) @ gphase(pi);", 0.0, -pi / 2),
        ("pow(1000000000000000) @ gphase(theta + 1e-15);", 0.0, 1.0),
        ("ctrl(0) @ inv @ gphase(theta);", 0.125, -0.125),
    ],
)
def test_input_qasm_loader_applies_scalar_phase_modifiers_in_order(
    tmp_path: Path, phase: str, theta: float, expected: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from cmath import exp

    from qiskit.quantum_info import Operator

    path = tmp_path / "modified_phase.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q; " + phase, encoding="utf-8"
    )
    circuit = _load_qasm_circuit(str(path)).assign_parameters({"theta": theta})
    assert Operator(circuit).data[0, 0] == pytest.approx(
        exp(expected * 1j), rel=0, abs=5e-16
    )


def test_input_qasm_handles_scalar_roots_before_native_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3

    def unsupported_scalar_root(_source: str) -> QuantumCircuit:
        raise AssertionError("native parser received a zero-wire fractional phase")

    monkeypatch.setattr(qasm3, "loads", unsupported_scalar_root)
    path = tmp_path / "root_phase.qasm"
    path.write_text(
        "OPENQASM 3.0; qubit q; pow(0.5) @ gphase(pi / 2);", encoding="utf-8"
    )

    assert _load_qasm_circuit(str(path)).global_phase == pytest.approx(pi / 4)


@pytest.mark.parametrize(
    "modifier,multiplier", [("pow(3) @ ", 3), ("inv @ pow(3) @ ", -3)]
)
@pytest.mark.parametrize("nested_gate", [False, True])
@pytest.mark.parametrize("embedded_offset", [0.0, 0.25])
def test_input_qasm_preserves_symbolic_grouping_when_applying_phase_modifiers(
    tmp_path: Path,
    modifier: str,
    multiplier: int,
    nested_gate: bool,
    embedded_offset: float,
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    a, b, c = ("f0", "f1", "f2") if nested_gate else ("a", "b", "c")
    if embedded_offset:
        b = f"({b} + {embedded_offset})"
    phases = f"{modifier}gphase({a} - ({b} + {c})); gphase(0.125);"
    if nested_gate:
        body = (
            f"gate inner(f0,f1,f2) target {{ {phases} x target; }}\n"
            "gate outer(p0,p1,p2) target { inner(p0,p1,p2) target; }\n"
            "qubit q; outer(a,b,c) q;"
        )
    else:
        body = f"qubit q; {phases} x q;"
    path = tmp_path / "grouped_phase.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc";\n'
        "input float[64] a; input float[64] b; input float[64] c;\n" + body,
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(path)
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    values = {"a": 0.0, "b": 1e16, "c": -1e16 - 2}
    expected = exp((multiplier * (2 - embedded_offset) + 0.125) * 1j)
    for candidate in (circuit, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters(values)
        assert Operator(bound).data[1, 0] == pytest.approx(expected, rel=0, abs=1e-15)


def test_input_qasm_keeps_grouped_modified_phase_after_possible_break(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    path = tmp_path / "grouped_phase_after_break.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] a; input float[64] b; input float[64] c;\n"
        "bit flag; qubit q;\n"
        "for int i in [0:0] {\n"
        "  if (flag) { break; }\n"
        "  inv @ pow(3) @ gphase(a - (b + c));\n"
        "}\n",
        encoding="utf-8",
    )
    bound = _load_qasm_circuit(path).assign_parameters(
        {"a": 0.0, "b": 1e16, "c": -1e16 - 2}
    )
    (body,) = bound.data[0].operation.blocks
    assert float(body.global_phase) == 0
    assert [item.operation.name for item in body.data] == ["if_else", "global_phase"]
    assert body.data[1].operation.params == [-6.0]


@pytest.mark.parametrize(
    ("phase", "sign"),
    [("gphase(theta + 1e16);", 1), ("gphase(-(theta + 1e16));", -1)],
)
def test_input_qasm_keeps_raw_symbolic_phase_offsets_after_possible_break(
    tmp_path: Path, phase: str, sign: int
) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    from quport.distributed import qasm3_text

    path = tmp_path / "raw_phase_offset_after_break.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; bit flag; qubit q;\n"
        f"for int i in [0:0] {{ if (flag) {{ break; }} {phase} }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    for candidate in (loaded, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters({"theta": 0.125})
        (body,) = bound.data[0].operation.blocks
        assert float(body.global_phase) == 0.0
        assert [item.operation.name for item in body.data] == [
            "if_else",
            "global_phase",
            "global_phase",
        ]
        assert [item.operation.params for item in body.data[1:]] == [
            [sign * 0.125],
            [sign * 1e16],
        ]


def test_input_qasm_requires_qubits_for_a_nonzero_phase_control(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "controlled_phase.qasm"
    path.write_text("OPENQASM 3.0; qubit q; ctrl @ gphase(pi);", encoding="utf-8")
    with pytest.raises(
        typer.BadParameter, match="a controlled phase requires qubit operands"
    ):
        _load_qasm_circuit(str(path))


@pytest.mark.parametrize("angle", [1e16, 2**51 * pi, -pi])
def test_input_qasm_fractional_power_uses_the_raw_scalar_unitary(
    tmp_path: Path, angle: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    path = tmp_path / "raw_power.qasm"
    path.write_text(
        f"OPENQASM 3.0; qubit q; pow(0.5) @ gphase({angle});", encoding="utf-8"
    )
    source = QuantumCircuit(1)
    source.append(GlobalPhaseGate(angle), [])
    expected = Operator(source).data[0, 0] ** 0.5
    loaded = _load_qasm_circuit(str(path))
    assert Operator(loaded).data[0, 0] == pytest.approx(expected, rel=0, abs=5e-16)


@pytest.mark.parametrize(
    ("exponent", "angle"),
    [
        ("0.5", "pi / 11"),
        ("0.5", "τ / (2 * 11)"),
        ("0.5", "abs(-pi / 11)"),
        ("0.5", "pi / 11 + (tau - 2*pi)"),
        ("theta", "π / 11"),
    ],
)
def test_input_qasm_keeps_an_authored_fractional_turn_on_the_power_branch_cut(
    tmp_path: Path, exponent: str, angle: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    declaration = "input float[64] theta; " if exponent == "theta" else ""
    path = tmp_path / "anchored_phase_power.qasm"
    path.write_text(
        f"OPENQASM 3.0; {declaration}qubit q; pow({exponent}) @ pow(11) @ gphase({angle});",
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")
    for candidate in (before, _load_qasm_circuit(path)):
        bound = (
            candidate.assign_parameters({"theta": 0.5}) if declaration else candidate
        )
        assert Operator(bound).data[0, 0] == pytest.approx(1j, rel=0, abs=5e-16)


@pytest.mark.parametrize("zero", ["pi - pi", "tau - 2*pi", "0*pi", "abs(pi - pi)"])
@pytest.mark.parametrize("fractional_power", [False, True])
def test_input_qasm_canceled_named_turn_preserves_raw_phase(
    tmp_path: Path, zero: str, fractional_power: bool
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    angle = 1e16
    modifier = "pow(0.5) @ " if fractional_power else ""
    trailing_phase = " gphase(0.125);" if fractional_power else ""
    expected = exp(angle * 1j)
    if fractional_power:
        expected = expected**0.5 * exp(0.125j)
    path = tmp_path / "canceled_named_turn.qasm"
    path.write_text(
        f"OPENQASM 3.0; qubit q; {modifier}gphase({angle} + ({zero}));{trailing_phase}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for candidate in (loaded, _load_qasm_circuit(path)):
        assert Operator(candidate).data[0, 0] == pytest.approx(
            expected, rel=0, abs=7e-16
        )


@pytest.mark.parametrize("formal", ["offset", "pi", "τ"])
def test_input_qasm_preserves_raw_phase_offsets_in_custom_gate_scope(
    tmp_path: Path, formal: str
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    angle = 1e16
    path = tmp_path / "shadowed_named_turn.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta;\n'
        f"gate g({formal}) q {{ gphase({formal} + {angle}); x q; }}\n"
        "qubit q; g(theta) q;",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    for candidate in (loaded, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters({"theta": 0.125})
        assert Operator(bound).data[1, 0] == pytest.approx(
            exp(0.125j) * exp(angle * 1j), rel=0, abs=7e-16
        )


@pytest.mark.parametrize("custom_gate", [False, True])
@pytest.mark.parametrize(
    ("phase", "raw_coefficient", "remainder"),
    [
        ("gphase(-(theta + 1e16));", -1, -0.125),
        ("gphase(-(-(theta + 1e16)));", 1, 0.125),
        ("gphase(-(theta + 1e16) + 1e16);", 0, -0.125),
        ("pow(3) @ gphase(-(theta + 1e16) + 0.5);", -3, 1.125),
    ],
)
def test_input_qasm_preserves_symbolic_phase_offsets_under_negation(
    tmp_path: Path,
    custom_gate: bool,
    phase: str,
    raw_coefficient: int,
    remainder: float,
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    if custom_gate:
        body = f"gate g(theta) q {{ {phase} x q; }} qubit q; g(theta) q;"
    else:
        body = f"qubit q; {phase} x q;"
    path = tmp_path / "negated_phase_offset.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta;\n' + body,
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    expected = exp((raw_coefficient * 1e16) * 1j) * exp(remainder * 1j)
    for candidate in (loaded, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters({"theta": 0.125})
        assert Operator(bound).data[1, 0] == pytest.approx(expected, rel=0, abs=7e-16)


@pytest.mark.parametrize(
    ("modifiers", "integer_power", "outer_power"),
    [
        ("pow(3) @", 3, 1),
        ("inv @ pow(5) @ pow(3) @", -15, 1),
        ("pow(0.5) @ pow(3) @", 3, 0.5),
    ],
)
def test_input_qasm_scales_raw_scalar_phases_before_rounding(
    tmp_path: Path, modifiers: str, integer_power: int, outer_power: float
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    angle = 10000000000000002.0
    path = tmp_path / "powered_phase.qasm"
    path.write_text(
        f"OPENQASM 3.0; qubit q; {modifiers} gphase({angle});", encoding="utf-8"
    )
    loaded = _load_qasm_circuit(path)
    expected = (exp(angle * 1j) ** integer_power) ** outer_power
    assert Operator(loaded).data[0, 0] == pytest.approx(expected, rel=0, abs=1e-15)


@pytest.mark.parametrize(
    ("angle", "scale", "absolute_tolerance"),
    [(0.1, 10**16, 1e-15), (7.1, 10**16, 1e-15), (5e-324, 1e308, 1e-31)],
)
def test_input_qasm_keeps_fractional_phase_precision_for_later_powers(
    tmp_path: Path, angle: float, scale: int | float, absolute_tolerance: float
) -> None:
    from cmath import exp
    from fractions import Fraction

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    path = tmp_path / "scaled_fractional_phase.qasm"
    path.write_text(
        f"OPENQASM 3.0; qubit q; pow({scale}) @ pow(0.3) @ gphase({angle});",
        encoding="utf-8",
    )

    phase = Fraction(angle)
    if angle > pi:
        # Use an independent high-precision value for the one wrapped turn.
        phase -= Fraction("6.2831853071795864769252867665590057683943387987502116419")
    total = phase * Fraction(0.3) * Fraction(scale)
    rounded = float(total)
    expected = exp(rounded * 1j) * exp(float(total - Fraction(rounded)) * 1j)
    actual = Operator(_load_qasm_circuit(path)).data[0, 0]
    assert actual == pytest.approx(expected, rel=0, abs=absolute_tolerance)


@pytest.mark.parametrize(
    ("modifiers", "angle", "principal"),
    [
        ("pow(2)", 1e308, -0.94114467805465609178),
        ("pow(2) @ pow(1e308)", 0.99, -2.42221542605136432566),
        ("pow(1e308) @ pow(0.9)", 2.1, 1.04765836851660107047),
    ],
)
def test_input_qasm_reduces_overflowing_numeric_phase_products(
    tmp_path: Path, modifiers: str, angle: float, principal: float
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    path = tmp_path / "overflowing_powered_phase.qasm"
    path.write_text(
        f"OPENQASM 3.0; qubit q; {modifiers} @ gphase({angle});",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    # Independently reduced from the exact binary64 operands at 900 digits.
    expected = exp(principal * 1j)
    for candidate in (loaded, _load_qasm_circuit(path)):
        assert Operator(candidate).data[0, 0] == pytest.approx(
            expected, rel=0, abs=7e-16
        )


@pytest.mark.parametrize(
    ("modifiers", "theta", "principal", "nested"),
    [
        ("pow(2) @ pow(1e308) @", 2.5e-309, 0.5000000000000004, False),
        ("pow(2) @ inv @ pow(1e308) @", 2.5e-309, -0.5000000000000004, True),
        ("pow(1e308) @ pow(1e308) @", 0.125, 1.7359721183278262, False),
        ("pow(0) @ pow(2) @ pow(1e308) @", 0.125, 0.0, False),
    ],
)
def test_input_qasm_defers_overflowing_symbolic_phase_scales(
    tmp_path: Path, modifiers: str, theta: float, principal: float, nested: bool
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig
    from quport.distributed import qasm3_text
    from quport.protocol import verify_distributed_program

    if nested:
        body = f"gate g(value) t {{ {modifiers} gphase(value); x t; }} qubit q; g(theta) q;"
    else:
        body = f"qubit q; {modifiers} gphase(theta); x q;"
    path = tmp_path / "deferred_phase_scale.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; ' + body,
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")

    # The product of two 1e308 powers is independently reduced at 1200 digits.
    expected = exp(principal * 1j)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    arch = MultiQPUArchitecture(config)
    for candidate in (before, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters({"theta": theta})
        assert Operator(bound).data[1, 0] == pytest.approx(expected, rel=0, abs=5e-16)
        result = compile_distributed(bound, config, seed=0)
        assert Operator(result.physical_circuit).data[1, 0] == pytest.approx(
            expected, rel=0, abs=5e-16
        )
        assert verify_distributed_program(
            result.physical_circuit, result.local_routed, result.routed_remote_ops, arch
        )


@pytest.mark.parametrize("shifted", [False, True])
def test_qasm_exports_deferred_phase_inside_wrapped_zero_wire_gate(
    tmp_path: Path, shifted: bool
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    path = tmp_path / "wrapped_deferred_phase.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; "
        "pow(2) @ inv @ pow(1e308) @ gphase(theta);",
        encoding="utf-8",
    )
    input_angle = Parameter("renamed")
    deferred = _load_qasm_circuit(path).assign_parameters(
        {"theta": input_angle + 0.125 if shifted else input_angle}
    )
    wrapper = QuantumCircuit(global_phase=Parameter("offset"))
    wrapper.append(deferred.to_gate(), [])
    source = QuantumCircuit(1)
    source.append(wrapper.to_gate(), [])

    exported = qasm3_text(source)
    assert "phase binding wrapped gate" in exported
    assert "pow(2) @ pow(-1) @ pow(1e+308) @ gphase(" in exported
    assert "phase binding deferred" in exported
    path.write_text(exported, encoding="utf-8")

    values = {"offset": 0.25, "renamed": 2.5e-309}
    expected = Operator(source.assign_parameters(values)).data
    loaded = _load_qasm_circuit(path)
    actual = Operator(loaded.assign_parameters(values)).data
    assert actual == pytest.approx(expected, rel=0, abs=5e-16)


def test_qasm_reloads_wrapped_deferred_phase_after_possible_break(
    tmp_path: Path,
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    path = tmp_path / "wrapped_deferred_phase_in_loop.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; pow(1e18) @ gphase(theta);",
        encoding="utf-8",
    )
    deferred = _load_qasm_circuit(path).to_gate()
    source = QuantumCircuit(1, 1)
    with source.for_loop(range(2)):
        with source.if_test((source.clbits[0], True)):
            source.break_loop()
        source.append(deferred, [])

    path.write_text(qasm3_text(source), encoding="utf-8")
    loaded = _load_qasm_circuit(path).assign_parameters({"theta": 1e-18})
    (body,) = loaded.data[0].operation.blocks
    assert float(body.global_phase) == 0.0
    branch, phase = body.data
    assert branch.operation.name == "if_else"
    assert branch.operation.blocks[0].data[0].operation.name == "break_loop"
    assert Operator(phase.operation).data[0, 0] == pytest.approx(
        exp(1j), rel=0, abs=5e-16
    )


def test_qasm_rejects_a_fractional_power_in_deferred_phase_binding(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "invalid_deferred_phase_binding.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q;\n"
        "// quport: phase binding deferred\n"
        "pow(0.5) @ gphase(theta);",
        encoding="utf-8",
    )
    with pytest.raises(
        typer.BadParameter,
        match="deferred phase binding requires an unbound angle and integer powers",
    ):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("statement", "angle", "head", "correction"),
    [
        ("pow(1e308) @ gphase(theta);", 2.5e-309, 0.2500000000000002, 0.0),
        ("pow(1e308) @ gphase(sin(theta));", 5e-309, 5e-309 * 1e308, 0.0),
        ("pow(1e9) @ pow(1e9) @ gphase(theta);", 1e-18, 1.0, 0.0),
        ("pow(100000000000000000001) @ gphase(theta);", 0.125, 1.25e19, 0.125),
        ("pow(2) @ gphase(theta * 1e308);", 2.5e-309, 0.5000000000000004, 0.0),
        ("pow(2) @ gphase(-(1e308 * theta));", 2.5e-309, -0.5000000000000004, 0.0),
    ],
)
def test_input_qasm_defers_large_integer_scales_for_a_single_phase_input(
    tmp_path: Path, statement: str, angle: float, head: float, correction: float
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig
    from quport.distributed import qasm3_text

    path = tmp_path / "large_finite_phase_scale.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q; " + statement,
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")

    expected = exp(head * 1j) * exp(correction * 1j)
    for candidate in (before, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters({"theta": angle})
        assert Operator(bound).data[0, 0] == pytest.approx(expected, rel=0, abs=5e-16)
        if correction:
            config = MultiQPUConfig(
                n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0
            )
            compiled = compile_distributed(bound, config, seed=0).physical_circuit
            assert Operator(compiled).data[0, 0] == pytest.approx(
                expected, rel=0, abs=5e-16
            )


@pytest.mark.parametrize("apply_sine", [False, True])
@pytest.mark.parametrize(
    ("argument", "divisor"),
    [
        ("theta / 2", 2),
        ("theta / 2.0", 2),
        ("0.5 * theta", 2),
        ("theta * 0.25", 4),
        ("theta / 1048576.0", 1048576),
        ("theta / -2.0", -2),
        ("-0.5 * theta", -2),
        ("theta * -0.25", -4),
        ("(-theta) / 2", -2),
    ],
)
def test_input_qasm_defers_an_attenuated_phase_input(
    tmp_path: Path, argument: str, divisor: int, apply_sine: bool
) -> None:
    from cmath import exp
    from math import sin

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    path = tmp_path / "scaled_input_phase_function.qasm"
    phase = f"sin({argument})" if apply_sine else argument
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q;\n"
        f"pow(1e308) @ gphase({phase});",
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")
    for candidate in (before, _load_qasm_circuit(path)):
        for theta in (-5e-309, 5e-309, 5e-324):
            attenuated = theta / divisor
            angle = sin(attenuated) if apply_sine else attenuated
            expected = exp(1j * (angle * 1e308))
            bound = candidate.assign_parameters({"theta": theta})
            actual = Operator(bound).data[0, 0]
            assert actual.real == pytest.approx(expected.real, abs=5e-16, rel=0)
            assert actual.imag == pytest.approx(expected.imag, abs=0, rel=1e-15)


@pytest.mark.parametrize("divisor", [3, 5.0, 2.5, -2.5, 1e308])
def test_input_qasm_defers_a_nondyadic_phase_quotient(
    tmp_path: Path, divisor: int | float
) -> None:
    from cmath import exp
    from fractions import Fraction

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    path = tmp_path / "phase_quotient.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q;\n"
        f"pow(1e308) @ gphase(theta / {divisor});",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path)
    path.write_text(qasm3_text(source), encoding="utf-8")
    for circuit in (source, _load_qasm_circuit(path)):
        for theta in (-5e-309, 5e-324, 5e-309, 0.1):
            angle = Fraction(theta / divisor) * int(1e308)
            head = float(angle)
            tail = float(angle - Fraction(head))
            expected = exp(1j * head) * exp(1j * tail)
            actual = Operator(circuit.assign_parameters({"theta": theta})).data[0, 0]
            assert actual == pytest.approx(expected, rel=0, abs=5e-16)


@pytest.mark.parametrize(
    ("function", "divisor", "scale"),
    [
        ("sin", 2.5, 1),
        ("arctan", -2.5, 1),
        ("cos", 2.5, 1),
        ("sin", 3, 2),
        ("sin", 2, 2),
    ],
)
def test_input_qasm_evaluates_quotients_before_the_phase_function(
    tmp_path: Path, function: str, divisor: int | float, scale: int
) -> None:
    from cmath import exp
    from fractions import Fraction
    from math import atan, cos, sin

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    path = tmp_path / "function_of_phase_quotient.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q;\n"
        f"pow({scale}) @ pow(1e308) @ gphase({function}(theta / {divisor}));",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path)
    path.write_text(qasm3_text(source), encoding="utf-8")
    compute = {"sin": sin, "arctan": atan, "cos": cos}[function]
    for circuit in (source, _load_qasm_circuit(path)):
        for theta in (-5e-309, 5e-324, 5e-309, 0.1):
            phase = Fraction(compute(theta / divisor)) * scale * int(1e308)
            head = float(phase)
            tail = float(phase - Fraction(head))
            expected = exp(1j * head) * exp(1j * tail)
            actual = Operator(circuit.assign_parameters({"theta": theta})).data[0, 0]
            assert actual == pytest.approx(expected, abs=5e-16, rel=0)


def test_input_qasm_reserves_the_legacy_deferred_marker_for_square_roots(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "square_root_quotient_marker.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q;\n"
        "// quport: phase binding deferred quotient\n"
        "pow(1e162) @ gphase(sqrt(theta / -2.5));",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="a deferred quotient requires"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("zero", [False, True])
@pytest.mark.parametrize(
    ("expression", "divisor", "square_root"),
    [
        ("theta / 2.5", 2.5, False),
        ("theta / -2.5", -2.5, False),
        ("theta / 2.0", 2, False),
        ("0.5 * theta", 2, False),
        ("sqrt(theta / 2.5)", 2.5, True),
    ],
)
def test_input_qasm_defers_quotients_with_overflowing_power_prefixes(
    tmp_path: Path, zero: bool, expression: str, divisor: int | float, square_root: bool
) -> None:
    from cmath import exp
    from fractions import Fraction
    from math import sqrt

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    path = tmp_path / "overflowing_phase_quotient.qasm"
    powers = "pow(0) @ pow(2) @ pow(1e308)" if zero else "pow(2) @ pow(1e308)"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q;\n"
        f"{powers} @ gphase({expression});",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path)
    path.write_text(qasm3_text(source), encoding="utf-8")
    scale = 0 if zero else 2 * int(1e308)
    for circuit in (source, _load_qasm_circuit(path)):
        for value in (5e-324, -5e-309, 5e-309, 0.125):
            theta = abs(value) if square_root else value
            quotient = theta / divisor
            phase = Fraction(sqrt(quotient) if square_root else quotient) * scale
            head = float(phase)
            tail = float(phase - Fraction(head))
            expected = exp(1j * head) * exp(1j * tail)
            actual = Operator(circuit.assign_parameters({"theta": theta})).data[0, 0]
            assert actual == pytest.approx(expected, abs=5e-16, rel=0)


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("apply_sine", [False, True])
def test_input_qasm_validates_deferred_quotient_during_manifest_replay(
    tmp_path: Path, scale: int, apply_sine: bool
) -> None:
    from cmath import exp
    from dataclasses import replace
    from math import sin

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
    )

    path = tmp_path / "remote_phase_quotient.qasm"
    phase = "sin(theta / 2.5)" if apply_sine else "theta / 2.5"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; '
        "bit flag; qubit[6] q; "
        f"if (flag) {{ pow({scale}) @ pow(1e308) @ gphase({phase}); cx q[0], q[3]; }}",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path)
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    (record,) = saved["control"]["deferred_phases"]
    assert record["evaluation"] == "binary64-division"
    assert record["scale"] == hex(scale * int(1e308))
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )

    exported = qasm3_text(source)
    path.write_text(exported, encoding="utf-8")
    loaded = reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )
    theta = 5e-309
    block = loaded.assign_parameters({"theta": theta}).data[0].operation.blocks[0]
    angle = sin(theta / 2.5) if apply_sine else theta / 2.5
    assert Operator(block).data[0, 0] == pytest.approx(
        exp(1j * (angle * 1e308 * scale)), rel=0, abs=5e-16
    )

    edits = [
        exported.replace(" / 2.5)", " / 3)"),
        exported.replace("phase binding deferred quotient", "phase binding deferred"),
    ]
    if apply_sine:
        edits.append(exported.replace("gphase(sin(", "gphase(cos("))
    for edited in edits:
        assert edited != exported
        path.write_text(edited, encoding="utf-8")
        with pytest.raises(
            ValueError, match="different classical control or scalar phase"
        ):
            reassemble_distributed_program(
                _load_qasm_circuit(path), program.local_circuits, [manifest], arch
            )


@pytest.mark.parametrize(
    ("argument", "divisor"),
    [
        ("theta / 2", 2),
        ("theta / 2.0", 2),
        ("0.5 * theta", 2),
        ("theta / -2.0", -2),
        ("(-theta) / 2", -2),
        ("theta / 3", 3),
        ("theta / 3.0", 3.0),
        ("theta / 2.5", 2.5),
        ("theta / -2.5", -2.5),
        ("theta / 1e308", 1e308),
    ],
)
def test_input_qasm_defers_square_root_after_rounding_its_argument(
    tmp_path: Path, argument: str, divisor: int | float
) -> None:
    from cmath import exp
    from fractions import Fraction
    from math import sqrt

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    path = tmp_path / "scaled_square_root.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q;\n"
        f"pow(1e162) @ gphase(sqrt({argument}));",
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")
    for candidate in (before, _load_qasm_circuit(path)):
        for value in (-5e-324, 5e-324, 1e-323, 1.5e-323, 0.125):
            theta = -value if divisor < 0 else value
            angle = Fraction(sqrt(theta / divisor)) * int(1e162)
            head = float(angle)
            tail = float(angle - Fraction(head))
            expected = exp(1j * head) * exp(1j * tail)
            bound = candidate.assign_parameters({"theta": theta})
            assert Operator(bound).data[0, 0] == pytest.approx(
                expected, abs=5e-16, rel=0
            )


@pytest.mark.parametrize("divisor", [2, 2.5])
def test_input_qasm_validates_deferred_square_root_during_manifest_replay(
    tmp_path: Path, divisor: int | float
) -> None:
    from cmath import exp
    from dataclasses import replace
    from fractions import Fraction
    from math import sqrt

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
    )

    path = tmp_path / "remote_scaled_square_root.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; '
        "bit flag; qubit[6] q; "
        f"if (flag) {{ pow(1e162) @ gphase(sqrt(theta / {divisor})); cx q[0], q[3]; }}",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path).assign_parameters(
        {"theta": Parameter("hi") + Parameter("lo")}
    )
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    )
    program = split_into_qpus(source, arch)
    (operation,) = program.remote_ops
    saved = json.loads(json.dumps(operation.to_dict()))
    manifest = replace(
        operation, params=tuple(saved["params"]), control=saved["control"]
    )

    exported = qasm3_text(source)
    path.write_text(exported, encoding="utf-8")
    loaded = reassemble_distributed_program(
        _load_qasm_circuit(path), program.local_circuits, [manifest], arch
    )
    bound = loaded.assign_parameters({"hi": 0.125, "lo": 0.375})
    block = bound.data[0].operation.blocks[0]
    angle = Fraction(sqrt(0.5 / divisor)) * int(1e162)
    head = float(angle)
    tail = float(angle - Fraction(head))
    expected = exp(1j * head) * exp(1j * tail)
    assert Operator(block).data[0, 0] == pytest.approx(expected, abs=5e-16, rel=0)

    for edited in (
        exported.replace("pow(1e+162)", "pow(2e+162)"),
        exported.replace(f" / {divisor})", " / 4)"),
    ):
        assert edited != exported
        path.write_text(edited, encoding="utf-8")
        with pytest.raises(
            ValueError, match="different classical control or scalar phase"
        ):
            reassemble_distributed_program(
                _load_qasm_circuit(path), program.local_circuits, [manifest], arch
            )


@pytest.mark.parametrize("after_break", [False, True])
@pytest.mark.parametrize(
    ("statement", "theta", "scaled"),
    [
        ("pow(1e308) @ gphase(theta);", 5e-309, 5e-309 * 1e308),
        ("pow(1e18) @ gphase(theta);", -5e-324, -5e-324 * 1e18),
        ("pow(2) @ gphase(1e308 * theta);", 2.5e-309, (2.5e-309 * 1e308) * 2),
    ],
)
def test_input_qasm_defers_large_integer_phase_scales_in_control_flow(
    tmp_path: Path, after_break: bool, statement: str, theta: float, scaled: float
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    body = (
        f"for int i in [0:1] {{ x q; if (flag) {{ break; }} {statement} }}"
        if after_break
        else f"if (flag) {{ {statement} x q; }}"
    )
    path = tmp_path / "local_finite_phase_scale.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta;'
        "bit flag; qubit q; " + body,
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    exported = qasm3_text(before)
    if after_break:
        assert exported.index("break;") < exported.rindex("gphase(")
    path.write_text(exported, encoding="utf-8")

    expected = exp(1j * scaled)
    for candidate in (before, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters({"theta": theta})
        block = bound.data[0].operation.blocks[0]
        actual = (
            Operator(block.data[-1].operation).data[0, 0]
            if after_break
            else Operator(block).data[1, 0]
        )
        assert actual.real == pytest.approx(expected.real, abs=5e-16, rel=0)
        assert actual.imag == pytest.approx(expected.imag, abs=0, rel=1e-15)


def test_input_qasm_compilation_keeps_tiny_negative_deferred_phase(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig
    from quport.distributed import qasm3_text

    path = tmp_path / "tiny_negative_deferred_phase.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q; pow(1e18) @ gphase(theta);",
        encoding="utf-8",
    )
    path.write_text(qasm3_text(_load_qasm_circuit(path)), encoding="utf-8")
    theta = -5e-324
    bound = _load_qasm_circuit(path).assign_parameters({"theta": theta})
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    compiled = compile_distributed(bound, config, seed=0).physical_circuit

    assert Operator(bound).data[0, 0].imag == theta * 1e18
    assert Operator(compiled).data[0, 0].imag == theta * 1e18


@pytest.mark.parametrize(
    ("phase", "scale"),
    [
        ("pow(3) @ gphase(value);", 3),
        ("pow(3) @ gphase(2 * value);", 6),
        ("pow(1e18) @ gphase(value);", 1e18),
    ],
)
def test_input_qasm_keeps_finite_symbolic_scales_in_controlled_custom_gates(
    tmp_path: Path, phase: str, scale: int | float
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    path = tmp_path / "finite_controlled_phase_scale.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta;\n'
        f"gate g(value) t {{ {phase} x t; }}\n"
        "qubit[2] q; ctrl @ g(theta) q[0], q[1];",
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")

    expected = exp((scale * 0.125) * 1j)
    for candidate in (before, _load_qasm_circuit(path)):
        actual = Operator(candidate.assign_parameters({"theta": 0.125})).data
        assert actual[0, 0] == pytest.approx(1.0, rel=0, abs=5e-16)
        assert actual[3, 1] == pytest.approx(expected, rel=0, abs=5e-16)


def test_input_qasm_diagnoses_overflow_of_a_compound_symbolic_phase(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "compound_phase_scale.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q; "
        "pow(2) @ pow(1e308) @ gphase(sin(theta));",
        encoding="utf-8",
    )
    with pytest.raises(
        typer.BadParameter, match="requires an unscaled input parameter"
    ):
        _load_qasm_circuit(path)


def test_input_qasm_scales_raw_offsets_in_symbolic_custom_gate_phases(
    tmp_path: Path,
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    angle = 10000000000000002.0
    path = tmp_path / "powered_offset.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta;\n'
        f"gate inner(f) q {{ pow(3) @ gphase(f + {angle}); x q; }}\n"
        "gate outer(p) q { inner(p) q; gphase(0.125); }\n"
        "qubit q; outer(theta) q;",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    expected = exp(angle * 1j) ** 3 * exp(1.625j)
    for candidate in (loaded, _load_qasm_circuit(path)):
        actual = Operator(candidate.assign_parameters({"theta": 0.5})).data[1, 0]
        assert actual == pytest.approx(expected, rel=0, abs=1e-15)


@pytest.mark.parametrize("angle", [10000000000000002.0, 1e308])
def test_input_qasm_keeps_raw_power_correction_after_possible_break(
    tmp_path: Path, angle: float
) -> None:
    from cmath import exp
    from math import prod

    pytest.importorskip("qiskit_qasm3_import")

    path = tmp_path / "powered_phase_after_break.qasm"
    path.write_text(
        "OPENQASM 3.0; bit flag; qubit q;\n"
        "for int i in [0:0] {\n"
        "  if (flag) { break; }\n"
        f"  pow(3) @ gphase({angle});\n"
        "}\n",
        encoding="utf-8",
    )
    (body,) = _load_qasm_circuit(path).data[0].operation.blocks
    assert float(body.global_phase) == 0
    assert body.data[0].operation.name == "if_else"
    assert all(item.operation.name == "global_phase" for item in body.data[1:])
    actual = prod(exp(complex(0, item.operation.params[0])) for item in body.data[1:])
    assert actual == pytest.approx(exp(angle * 1j) ** 3, rel=0, abs=1e-15)


@pytest.mark.parametrize("binding", ["header", "gate", "wrapped-gate"])
@pytest.mark.parametrize("offset", [0.0, 2**51 * pi])
def test_qasm_symbolic_phase_roundtrip_preserves_binding_mode(
    tmp_path: Path, binding: str, offset: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    theta = Parameter("theta")
    angle = theta + offset
    source = QuantumCircuit(1, global_phase=angle if binding == "header" else 0)
    if binding == "gate":
        source.append(GlobalPhaseGate(angle), [])
    elif binding == "wrapped-gate":
        source.append(QuantumCircuit(name="scalar", global_phase=angle).to_gate(), [])
    source.append(GlobalPhaseGate(0.125), [])

    text = qasm3_text(source)
    assert qasm3.loads(text).num_qubits == source.num_qubits
    path = tmp_path / "symbolic_phase.qasm"
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    loaded = _load_qasm_circuit(str(path))
    for value in (0.0, 0.125, -(2**51) * pi, 2**51 * pi):
        expected = Operator(source.assign_parameters({"theta": value})).data[0, 0]
        actual = Operator(loaded.assign_parameters({"theta": value})).data[0, 0]
        assert actual == pytest.approx(expected, rel=0, abs=5e-16)


def test_qasm_ignores_phase_binding_text_inside_a_block_comment(tmp_path: Path) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    path = tmp_path / "comment.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q;\n"
        "/*\n// quport: phase binding header\n*/ gphase(theta);\n",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(str(path))
    for value in (-1e-16, 2**51 * pi):
        actual = Operator(loaded.assign_parameters({"theta": value})).data[0, 0]
        tolerance = 1e-30 if abs(value) < 1 else 5e-16
        assert actual == pytest.approx(exp(1j * value), rel=0, abs=tolerance)


def test_input_qasm_loader_round_trips_small_phase_in_a_custom_gate(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    angle = Parameter("theta")
    body = QuantumCircuit(1, name="phaseful_x", global_phase=angle)
    body.append(GlobalPhaseGate(1e-15), [])
    body.x(0)
    source = QuantumCircuit(1)
    source.append(body.to_gate(), [0])
    path = tmp_path / "gate.qasm"
    path.write_text(qasm3_text(source), encoding="utf-8")

    circuit = _load_qasm_circuit(str(path))
    actual = Operator(circuit.assign_parameters({"theta": 0})).data[0, 1]
    expected = Operator(source.assign_parameters({"theta": 0})).data[0, 1]
    assert actual == pytest.approx(expected, rel=0, abs=1e-18)


@pytest.mark.parametrize("custom_gate", [False, True])
@pytest.mark.parametrize("offset", [0.0, 0.25])
def test_input_qasm_keeps_independent_symbolic_phases_through_binding(
    tmp_path: Path, custom_gate: bool, offset: float
) -> None:
    from cmath import exp

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    high, low = ("first", "second") if custom_gate else ("hi", "lo")
    phases = f"gphase({high}); gphase({low} + {offset}); gphase(-{high}); x q;"
    if custom_gate:
        body = f"gate phased(first,second) q {{ {phases} }} qubit q; phased(hi,lo) q;"
    else:
        body = f"qubit q; {phases}"
    path = tmp_path / "independent_phase_terms.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc";\n'
        "input float[64] hi; input float[64] lo;\n" + body,
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")

    expected = exp((0.125 + offset) * 1j)
    for candidate in (before, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters({"hi": 1e16, "lo": 0.125})
        assert Operator(bound).data[1, 0] == pytest.approx(expected, rel=0, abs=7e-16)


def _expected_controlled_x(controls: int, state: int) -> Gate:
    import numpy as np
    from qiskit.circuit.library import UnitaryGate

    matrix = np.eye(1 << (controls + 1))
    target_on = state | (1 << controls)
    matrix[[state, target_on]] = matrix[[target_on, state]]
    return UnitaryGate(matrix)


@pytest.mark.parametrize("controls", [1, 2, 3])
@pytest.mark.parametrize("negative", [False, True])
def test_input_qasm_controls_independent_symbolic_phases_separately(
    tmp_path: Path, controls: int, negative: bool
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    modifier = "negctrl" if negative else "ctrl"
    control_wires = list(range(1, controls + 1))
    operands = ", ".join(f"q[{wire}]" for wire in (*control_wires, 0))
    path = tmp_path / "controlled_phase_terms.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc";\n'
        "input float[64] hi; input float[64] lo;\n"
        "gate phased(first, second) target {\n"
        "  gphase(first); gphase(second + 0.25); gphase(-first); x target;\n"
        "}\n"
        f"qubit[{controls + 1}] q; {modifier}({controls}) @ phased(hi,lo) {operands};",
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")

    state = 0 if negative else (1 << controls) - 1
    expected = QuantumCircuit(controls + 1)
    expected.append(
        GlobalPhaseGate(0.375).control(controls, ctrl_state=state), control_wires
    )
    expected.append(_expected_controlled_x(controls, state), [*control_wires, 0])
    matrix = Operator(expected).data
    for candidate in (before, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters({"hi": 1e16, "lo": 0.125})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=7e-16)


@pytest.mark.parametrize(
    ("nested", "modifiers", "controls", "state", "sign"),
    [
        (False, "ctrl @ inv @", 1, 1, -1),
        (True, "ctrl @", 1, 1, 1),
        (True, "inv @ negctrl @", 1, 0, -1),
        (True, "ctrl(3) @ inv @", 3, 7, -1),
        (False, "ctrl @ negctrl @", 2, 1, 1),
        (False, "negctrl @ ctrl @", 2, 2, 1),
        (True, "ctrl @ inv @ negctrl @", 2, 1, -1),
        (True, "ctrl(2) @ negctrl @", 3, 3, 1),
    ],
)
def test_input_qasm_preserves_scalar_phases_in_gate_modifier_compositions(
    tmp_path: Path,
    nested: bool,
    modifiers: str,
    controls: int,
    state: int,
    sign: int,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    declaration = "gate leaf(a,b) t { gphase(a); gphase(b + 0.25); gphase(-a); x t; }\n"
    if nested:
        declaration += "gate outer(a,b) t { h t; leaf(a,b) t; h t; }\n"
    gate_name = "outer" if nested else "leaf"
    control_wires = list(range(1, controls + 1))
    all_wires = [*control_wires, 0]
    operands = ", ".join(f"q[{wire}]" for wire in all_wires)
    path = tmp_path / "phase_gate_modifiers.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc";\n'
        "input float[64] hi; input float[64] lo;\n"
        + declaration
        + f"qubit[{controls + 1}] q; {modifiers} {gate_name}(hi,lo) {operands};",
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")

    expected = QuantumCircuit(controls + 1)
    if nested:
        expected.h(0)
    expected.append(
        GlobalPhaseGate(sign * 0.375).control(controls, ctrl_state=state),
        control_wires,
    )
    expected.append(_expected_controlled_x(controls, state), all_wires)
    if nested:
        expected.h(0)
    matrix = Operator(expected).data
    for candidate in (before, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters({"hi": 1e16, "lo": 0.125})
        # Nested multi-control decompositions accumulate a few binary64 ulps.
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=3e-15)


@pytest.mark.parametrize(
    ("header", "nested", "target_gate", "modifiers", "controls", "state", "sign"),
    [
        ("0.25", False, False, "ctrl @", 1, 1, 1),
        ("0.25", True, True, "ctrl @ inv @", 1, 1, -1),
        ("headarg", False, True, "ctrl @", 1, 1, 1),
        ("headarg", True, True, "negctrl @ ctrl @", 2, 2, 1),
        ("-headarg", True, True, "ctrl @ inv @ negctrl @", 2, 1, -1),
        ("-headarg", False, False, "ctrl(3) @", 3, 7, 1),
    ],
)
def test_input_qasm_preserves_controlled_phases_beside_tagged_header(
    tmp_path: Path,
    header: str,
    nested: bool,
    target_gate: bool,
    modifiers: str,
    controls: int,
    state: int,
    sign: int,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    inputs = "input float[64] hi; input float[64] lo;"
    formals, actuals = "a,b", "hi,lo"
    values = {"hi": 1e16, "lo": 0.125}
    if "headarg" in header:
        inputs += " input float[64] anchor;"
        formals, actuals = "a,b,headarg", "hi,lo,anchor"
        values["anchor"] = 0.25
    declaration = (
        f"gate leaf({formals}) t {{\n"
        "// quport: phase binding header\n"
        f"gphase({header});\n"
        "gphase(a); gphase(b); gphase(-a);\n"
        + ("x t;\n" if target_gate else "")
        + "}\n"
    )
    if nested:
        declaration += f"gate outer({formals}) t {{ h t; leaf({formals}) t; h t; }}\n"
    gate_name = "outer" if nested else "leaf"
    control_wires = list(range(1, controls + 1))
    all_wires = [*control_wires, 0]
    operands = ", ".join(f"q[{wire}]" for wire in all_wires)
    path = tmp_path / "controlled_tagged_header.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc";\n'
        f"{inputs}\n{declaration}"
        f"qubit[{controls + 1}] q; {modifiers} {gate_name}({actuals}) {operands};",
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")

    expected = QuantumCircuit(controls + 1)
    if nested:
        expected.h(0)
    angle = sign * (-0.125 if header.startswith("-") else 0.375)
    expected.append(
        GlobalPhaseGate(angle).control(controls, ctrl_state=state), control_wires
    )
    if target_gate:
        expected.append(_expected_controlled_x(controls, state), all_wires)
    if nested:
        expected.h(0)
    matrix = Operator(expected).data
    for candidate in (before, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters(values)
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=2e-15)


def test_input_qasm_keeps_unmarked_symbolic_phase_outside_tagged_header(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    path = tmp_path / "symbolic_phase_beside_header.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] hi; input float[64] lo; qubit q;\n"
        "// quport: phase binding header\n"
        "gphase(hi);\n"
        "gphase(lo);\n",
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")

    values = {"hi": 1e16, "lo": 0.125}
    expected = QuantumCircuit(1, global_phase=Parameter("hi"))
    expected.append(GlobalPhaseGate(Parameter("lo")), [])
    matrix = Operator(expected.assign_parameters(values)).data
    for candidate in (before, _load_qasm_circuit(path)):
        assert {parameter.name for parameter in candidate.global_phase.parameters} == {
            "hi"
        }
        assert Operator(candidate.assign_parameters(values)).data == pytest.approx(
            matrix, rel=0, abs=7e-16
        )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("arguments", "first", "second"),
    [
        ("a,b", 0.125, 0.375),
        ("b,a", 0.375, 0.125),
        ("b+0.125,a", 0.5, 0.125),
        ("b,0.5", 0.375, 0.5),
    ],
)
def test_input_qasm_binds_same_named_scalar_gate_formals_and_inputs(
    tmp_path: Path, nested: bool, arguments: str, first: float, second: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    if nested:
        definitions = (
            "gate inner(a,b) q {\n"
            "// quport: phase binding gate\n"
            "gphase(a - 2*b); rx(b) q; }\n"
            "gate g(a,b) q { inner(a,b) q; }\n"
        )
    else:
        definitions = "gate g(a,b) q { gphase(a - 2*b); rx(b) q; }\n"
    path = tmp_path / "scoped_phase_gate.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc";\n'
        "input float[64] a; input float[64] b;\n"
        + definitions
        + f"qubit q; g({arguments}) q;",
        encoding="utf-8",
    )
    before = _load_qasm_circuit(path)
    path.write_text(qasm3_text(before), encoding="utf-8")

    expected = QuantumCircuit(1, global_phase=first - 2 * second)
    expected.rx(second, 0)
    values = {"a": 0.125, "b": 0.375}
    for candidate in (before, _load_qasm_circuit(path)):
        bound = candidate.assign_parameters(
            {parameter: values[parameter.name] for parameter in candidate.parameters}
        )
        assert Operator(bound).data == pytest.approx(
            Operator(expected).data, rel=0, abs=7e-16
        )


@pytest.mark.parametrize("binding", ["header", "gate", "wrapped gate"])
@pytest.mark.parametrize("arguments", ["a,b,c", "a,b,-1.0e16", "0.125,1.0e16,-1.0e16"])
def test_qasm_load_restores_grouped_phases_in_legacy_nested_gates(
    tmp_path: Path, binding: str, arguments: str
) -> None:
    from math import sin

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.distributed import qasm3_text

    if not hasattr(Parameter("phase_probe"), "_symbol_expr"):
        pytest.skip("the legacy parameter backend binds gate formals sequentially")

    path = tmp_path / "nested_phase.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc";\n'
        "input float[64] a; input float[64] b; input float[64] c;\n"
        "gate inner(f0,f1,f2,f3) target {\n"
        f"// quport: phase binding {binding}\n"
        "gphase(sin(f0 - (f1 + f2))); rx(f3) target;\n"
        "}\n"
        "gate outer(g0,g1,g2,g3) target { inner(g0,g1,g2,g3) target; }\n"
        f"qubit q; outer({arguments},0.37) q;\n",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(str(path))
    values = {"a": 0.125, "b": 1e16, "c": -1e16}
    actual = loaded.assign_parameters({p: values[p.name] for p in loaded.parameters})
    expected = QuantumCircuit(1, global_phase=sin(0.125))
    expected.rx(0.37, 0)
    expected_matrix = Operator(expected).data
    assert Operator(actual).data == pytest.approx(expected_matrix, abs=1e-15)
    if arguments == "a,b,-1.0e16":
        path.write_text(qasm3_text(loaded), encoding="utf-8")
        reloaded = _load_qasm_circuit(str(path))
        rebound = reloaded.assign_parameters(
            {p: values[p.name] for p in reloaded.parameters}
        )
        assert Operator(rebound).data == pytest.approx(expected_matrix, abs=1e-15)


@pytest.mark.parametrize("command", ["split", "compile-dist"])
@pytest.mark.parametrize("optimization_level", range(4))
@pytest.mark.parametrize("form", ["top-level", "custom", "loop", "empty-branch"])
def test_qasm_bundle_preserves_small_symbolic_phase_offsets(
    tmp_path: Path, command: str, optimization_level: int, form: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import ForLoopOp, IfElseOp
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    statements = {
        "top-level": "qubit q; gphase(theta + 1e-15); x q;",
        "custom": (
            "gate phaseful(p) a {gphase(p + 1e-15); x a;} "
            "gate outer(p) a { phaseful(p) a; } qubit q; outer(theta) q;"
        ),
        "loop": (
            "qubit[3] q; bit flag; for int i in [0:1] {"
            "gphase(theta + 1e-15); if (flag) { break; } cx q[0], q[2];}"
        ),
        "empty-branch": "qubit q; bit flag; if (flag) {gphase(theta + 1e-15);} x q;",
    }
    source = tmp_path / "phase.qasm"
    source.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; '
        + statements[form],
        encoding="utf-8",
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "n_qpus": 1,
                "compute_qubits_per_qpu": 3 if form == "loop" else 1,
                "comm_qubits_per_qpu": 0,
                "intra_topology": "line",
                "optimization_level": optimization_level,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "bundle"
    result = CliRunner().invoke(
        app,
        [
            command,
            "--input-qasm",
            str(source),
            "--config",
            str(config),
            "--out-dir",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    (program,) = output.glob("qpu*.qasm")
    circuit = _load_qasm_circuit(str(program)).assign_parameters({"theta": 0})
    if form in {"top-level", "custom"}:
        assert Operator(circuit).data[0, 1] == pytest.approx(
            1 + 1e-15j, rel=0, abs=1e-18
        )
        return

    block_type = ForLoopOp if form == "loop" else IfElseOp
    control = next(
        item.operation
        for item in circuit.data
        if isinstance(item.operation, block_type)
    )
    block = control.blocks[0]
    assert circuit.global_phase == 0.0
    assert not any(isinstance(item.operation, GlobalPhaseGate) for item in circuit.data)
    boundary = next(
        (
            i
            for i, item in enumerate(block.data)
            if isinstance(item.operation, IfElseOp)
        ),
        len(block.data),
    )
    offsets = [
        (i, item.operation.params[0])
        for i, item in enumerate(block.data)
        if isinstance(item.operation, GlobalPhaseGate)
    ]
    assert all(i < boundary for i, _ in offsets)
    assert float(block.global_phase) + sum(
        float(value) for _, value in offsets
    ) == pytest.approx(1e-15, rel=0, abs=1e-18)
    if form == "empty-branch":
        assert block.num_qubits == 0


def test_input_qasm_loader_keeps_an_ordinary_numeric_phase_in_its_branch(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "numeric_phase.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; bit flag; '
        "if (flag) {gphase(0.125); x q;}",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(str(path))
    block = circuit.data[0].operation.blocks[0]
    assert circuit.global_phase == 0.0
    assert block.global_phase == 0.125
    assert [item.operation.name for item in block.data] == ["x"]


@pytest.mark.parametrize("exit_statement", ["break", "continue"])
@pytest.mark.parametrize(
    ("angle", "theta", "expected"),
    [("-0.25", 0.0, -0.25), ("theta", 0.5, 0.5), ("theta + 1e-15", 0.0, 1e-15)],
)
def test_input_qasm_loader_keeps_phases_on_each_side_of_a_possible_loop_exit(
    tmp_path: Path, exit_statement: str, angle: str, theta: float, expected: float
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.library import GlobalPhaseGate

    path = tmp_path / "late_phase.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; qubit q; bit flag; '
        + f"for int i in [0:1] {{gphase(0.125); rx(i) q; if (flag) {{{exit_statement};}} "
        + f"gphase({angle});}}",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(str(path)).assign_parameters({"theta": theta})
    block = circuit.data[0].operation.blocks[0]
    assert float(circuit.global_phase) == 0.0
    assert float(block.global_phase) == 0.125
    assert [item.operation.name for item in block.data[:2]] == ["rx", "if_else"]
    branch = block.data[1].operation.blocks[0]
    assert branch.data[0].operation.name == f"{exit_statement}_loop"
    late = block.data[2:]
    assert late and all(type(item.operation) is GlobalPhaseGate for item in late)
    assert sum(float(item.operation.params[0]) for item in late) == pytest.approx(
        expected, rel=0, abs=1e-18
    )


@pytest.mark.parametrize("branch", ["x q;", "for int j in [0:1] {break;}"])
def test_input_qasm_loader_keeps_phase_at_entry_when_prior_control_does_not_exit(
    tmp_path: Path, branch: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.library import GlobalPhaseGate

    path = tmp_path / "unconditional_phase.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; qubit q; bit flag; '
        + f"for int i in [0:1] {{rx(i) q; if (flag) {{{branch}}} gphase(theta + 1e-15);}}",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(str(path))
    control = circuit.data[0].operation
    theta = next(
        parameter for parameter in circuit.parameters if parameter.name == "theta"
    )
    assert theta in control.blocks[0].global_phase.parameters
    assert all(
        not item.operation.params[0].parameters
        for item in control.blocks[0].data
        if isinstance(item.operation, GlobalPhaseGate)
        and hasattr(item.operation.params[0], "parameters")
    )
    block = circuit.assign_parameters({theta: 0}).data[0].operation.blocks[0]
    assert float(block.global_phase) + sum(
        float(item.operation.params[0])
        for item in block.data
        if isinstance(item.operation, GlobalPhaseGate)
    ) == pytest.approx(1e-15, rel=0, abs=1e-18)


def _late_phase_bundle(
    tmp_path: Path,
    command: str,
    source_text: str,
    *,
    n_qpus: int,
    optimization_level: int,
) -> tuple[Path, Path, Path]:
    source = tmp_path / "late_phase.qasm"
    source.write_text(source_text, encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "n_qpus": n_qpus,
                "compute_qubits_per_qpu": 3 if n_qpus == 1 else 1,
                "comm_qubits_per_qpu": n_qpus - 1,
                "intra_topology": "line",
                "optimization_level": optimization_level,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "bundle"
    _run(
        [
            command,
            "--input-qasm",
            str(source),
            "--config",
            str(config),
            "--strategy",
            "balanced",
            "--out-dir",
            str(output),
        ]
    )
    return source, config, output


@pytest.mark.parametrize("command", ["split", "compile-dist"])
def test_qasm_bundle_keeps_cancelling_mixed_phase_before_loop_exit(
    tmp_path: Path, command: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import ForLoopOp, IfElseOp
    from qiskit.circuit.library import GlobalPhaseGate

    _, _, output = _late_phase_bundle(
        tmp_path,
        command,
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; '
        "qubit[3] q; bit flag; for int i in [0:1] { "
        "gphase(theta + 1); gphase(-0.9999999999999999); cx q[0], q[2]; "
        "if (flag) { break; } gphase(0.25); }",
        n_qpus=1,
        optimization_level=0,
    )
    (program,) = output.glob("qpu*.qasm")
    circuit = _load_qasm_circuit(str(program)).assign_parameters({"theta": 0})
    block = next(
        instruction.operation.blocks[0]
        for instruction in circuit.data
        if isinstance(instruction.operation, ForLoopOp)
    )
    exit_index = next(
        index
        for index, instruction in enumerate(block.data)
        if isinstance(instruction.operation, IfElseOp)
    )

    def phases(instructions: list) -> float:
        return sum(
            float(instruction.operation.params[0])
            for instruction in instructions
            if isinstance(instruction.operation, GlobalPhaseGate)
        )

    assert float(block.global_phase) + phases(block.data[:exit_index]) == 2**-53
    assert phases(block.data[exit_index + 1 :]) == 0.25


@pytest.mark.parametrize("command", ["split", "compile-dist"])
@pytest.mark.parametrize("scope", ["program", "definition", "loop"])
def test_qasm_bundles_keep_cancelling_numeric_phase(
    tmp_path: Path, command: str, scope: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from fractions import Fraction

    from qiskit.circuit import ForLoopOp, IfElseOp
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    phases = "gphase(1.0); gphase(1e-17); inv @ gphase(1.0);"
    statements = {
        "program": f"qubit q; {phases} x q;",
        "definition": f"gate phased a {{ {phases} x a; }} qubit q; phased q;",
        "loop": (
            f"qubit q; bit flag; for int i in [0:1] {{ {phases} "
            "if (flag) { break; } gphase(-0.25); x q; }"
        ),
    }
    _, _, output = _late_phase_bundle(
        tmp_path,
        command,
        'OPENQASM 3.0; include "stdgates.inc"; ' + statements[scope],
        n_qpus=1,
        optimization_level=3,
    )
    (program,) = output.glob("qpu*.qasm")
    circuit = _load_qasm_circuit(str(program))
    if scope != "loop":
        (amplitude,) = [
            value for value in Operator(circuit).data[:, 0] if abs(value) > 0.5
        ]
        assert amplitude == pytest.approx(1 + 1e-17j, rel=0, abs=1e-20)
        return

    loop = next(
        item.operation for item in circuit.data if isinstance(item.operation, ForLoopOp)
    )
    block = loop.blocks[0]
    if loop.params[1] in block.parameters:
        block = block.assign_parameters({loop.params[1]: 0})
    boundary = next(
        i for i, item in enumerate(block.data) if isinstance(item.operation, IfElseOp)
    )
    entry = Fraction(float(block.global_phase))
    late = 0.0
    for index, item in enumerate(block.data):
        if isinstance(item.operation, GlobalPhaseGate):
            angle = float(item.operation.params[0])
            if index < boundary:
                entry += Fraction(angle)
            else:
                late += angle
    assert entry == Fraction(1e-17)
    assert late == -0.25


def _assert_late_loop_phase(
    circuit: QuantumCircuit, theta: float, expected: float
) -> None:
    from qiskit.circuit import ForLoopOp, IfElseOp
    from qiskit.circuit.library import GlobalPhaseGate

    binding = {
        parameter: theta
        for parameter in circuit.parameters
        if parameter.name == "theta"
    }
    bound = circuit.assign_parameters(binding)
    control = next(
        item.operation for item in bound.data if isinstance(item.operation, ForLoopOp)
    )
    block = control.blocks[0]
    exit_index = next(
        i for i, item in enumerate(block.data) if isinstance(item.operation, IfElseOp)
    )
    phases = [
        (i, float(item.operation.params[0]))
        for i, item in enumerate(block.data)
        if type(item.operation) is GlobalPhaseGate
    ]
    assert phases and all(index > exit_index for index, _ in phases)
    assert sum(value for _, value in phases) == pytest.approx(
        expected, rel=5e-15, abs=1e-18
    )


@pytest.mark.parametrize("command", ["split", "compile-dist"])
@pytest.mark.parametrize("optimization_level", range(4))
@pytest.mark.parametrize(
    ("binder", "condition", "phase", "theta", "expected"),
    [
        ("int", "break", "gphase(-0.25);", 0.0, -0.25),
        ("uint[8]", "continue", "gphase(theta);", 0.5, 0.5),
        ("int", "break", "gphase(theta + 1e-15);", 0.0, 1e-15),
        ("int", "continue", "inv @ gphase(theta + 1e-15);", 0.0, -1e-15),
        ("int", "break", "pow(2) @ gphase(theta + 1e-15);", 0.0, 2e-15),
        ("int", "break", "pow(0.5) @ gphase(3*pi/2);", 0.0, -pi / 4),
        ("int", "continue", "pow(theta) @ gphase(3*pi/2);", 0.5, -pi / 4),
    ],
)
def test_qasm_bundle_keeps_a_late_phase_after_the_loop_exit(
    tmp_path: Path,
    command: str,
    optimization_level: int,
    binder: str,
    condition: str,
    phase: str,
    theta: float,
    expected: float,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    _, _, output = _late_phase_bundle(
        tmp_path,
        command,
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; qubit[3] q; bit flag; '
        + f"for {binder} i in [0:1] {{rx(i) q[1]; if (flag) {{{condition};}} "
        + f"{phase} cx q[0], q[2];}}",
        n_qpus=1,
        optimization_level=optimization_level,
    )
    (program,) = output.glob("qpu*.qasm")
    _assert_late_loop_phase(_load_qasm_circuit(str(program)), theta, expected)


@pytest.mark.parametrize("command", ["split", "compile-dist"])
def test_qasm_bundle_reassembles_a_late_phase_in_a_remote_loop(
    tmp_path: Path, command: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from quport.architecture import MultiQPUArchitecture
    from quport.compiler import compile_distributed
    from quport.config import load_config
    from quport.distributed import RemoteOp, qasm3_text, reassemble_distributed_program
    from quport.pipeline import map_and_transpile

    source, config, output = _late_phase_bundle(
        tmp_path,
        command,
        'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; qubit[3] q; bit flag; '
        "x q[0]; for int i in [0:1] {gphase(0.125); rx(i) q[1]; if (flag) {break;} "
        "gphase(theta + 1e-15); cx q[0], q[2];} x q[2];",
        n_qpus=2,
        optimization_level=3,
    )
    cfg = load_config(str(config))
    circuit = _load_qasm_circuit(str(source))
    if command == "split":
        mapped = map_and_transpile(
            circuit, cfg, seed=0, strategy="balanced"
        ).mapped_circuit
    else:
        mapped = compile_distributed(
            circuit, cfg, seed=0, strategy="balanced"
        ).physical_circuit
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(mapped), encoding="utf-8")

    (entry,) = json.loads((output / "remote_ops.json").read_text(encoding="utf-8"))
    assert entry["name"] == "for_loop"
    assert len(entry["source_operands"]) == 3
    remote = RemoteOp(
        **{
            **entry,
            "operands": [(item["qpu"], item["phys"]) for item in entry["operands"]],
            "markers": [(item["qpu"], item["marker"]) for item in entry["markers"]],
        }
    )
    routing = json.loads((output / "layout.json").read_text(encoding="utf-8"))
    programs = {
        qpu: _load_qasm_circuit(str(next(output.glob(f"qpu_{qpu}*.qasm"))))
        for qpu in range(cfg.n_qpus)
    }
    reassembled = reassemble_distributed_program(
        _load_qasm_circuit(str(mapped_path)),
        programs,
        [remote],
        MultiQPUArchitecture(cfg),
        routing_permutation=routing["routing_permutation"],
    )
    _assert_late_loop_phase(reassembled, 0.0, 1e-15)


@pytest.mark.parametrize("alteration", ["missing", "moved", "duplicated"])
def test_transpilation_validates_that_a_scoped_phase_marker_survived(
    alteration: str,
) -> None:
    from qiskit.circuit import Barrier
    from qiskit.circuit.library import GlobalPhaseGate

    from quport.distributed import _transpile_preserving_residual_phases

    circuit = QuantumCircuit(1, 1)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.append(GlobalPhaseGate(0.125), [])
        circuit.x(0)

    def invalid_transpilation(prepared: QuantumCircuit) -> QuantumCircuit:
        branch = prepared.data[0]
        marker = branch.operation.blocks[0].data[0]
        assert isinstance(marker.operation, Barrier)
        invalid = prepared.copy_empty_like()
        if alteration == "moved":
            invalid.append(marker)
        elif alteration == "duplicated":
            invalid.append(branch)
            invalid.append(branch)
        return invalid

    with pytest.raises(ValueError, match="transpilation .*phase offset's scope"):
        _transpile_preserving_residual_phases(circuit, invalid_transpilation)


@pytest.mark.parametrize(
    ("kind", "values", "body"),
    [
        ("uint", "{4}", "x q;"),
        ("uint", "{3, 4}", "rx(i) q;"),
        ("uint", "{-1, 2}", "rx(i) q;"),
        ("uint", "[2:2:4]", "rx(i) q;"),
        ("uint", "[4:-2:0]", "rx(i) q;"),
        ("uint", "{4}", "if (i == 0) { x q; }"),
        ("int", "{2}", "rx(i) q;"),
        ("int", "{-3}", "x q;"),
    ],
    ids=[
        "unused",
        "angle",
        "negative",
        "ascending",
        "descending",
        "predicate",
        "signed-upper",
        "signed-lower",
    ],
)
def test_qasm_loader_rejects_values_outside_a_sized_loop_domain(
    tmp_path: Path, kind: str, values: str, body: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "sized-loop.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        f"for /* declaration */ {kind}[2] i in {values} {{ {body} }}",
        encoding="utf-8",
    )
    signedness = "signed" if kind == "int" else "unsigned"
    with pytest.raises(
        typer.BadParameter,
        match=f"loop value does not fit its declared {signedness} width",
    ):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("kind", "values", "expected"),
    [
        ("uint", "[3:2:4]", (3,)),
        ("uint", "[0:3]", (0, 1, 2, 3)),
        ("int", "[1:-3:-3]", (1, -2)),
        ("uint", "[6:5]", ()),
    ],
    ids=["unreached-upper-end", "unsigned-boundaries", "unreached-lower-end", "empty"],
)
def test_qasm_loader_validates_only_reached_sized_loop_values(
    tmp_path: Path, kind: str, values: str, expected: tuple[int, ...]
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from quport.distributed import qasm3_text

    path = tmp_path / "sized-loop.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        f"for {kind}[2] i in {values} {{ rx(i) q; }}",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")
    for circuit in (original, _load_qasm_circuit(path)):
        indexset, parameter, body = circuit.data[0].operation.params
        assert tuple(indexset) == expected
        assert body.data[0].operation.params == [parameter]
        for value in indexset:
            bound = body.assign_parameters({parameter: value})
            assert bound.data[0].operation.params == [value]


def _uint_loop_parts(
    loop: ForLoopOp, name: str
) -> tuple[range | tuple[int, ...], Var, QuantumCircuit]:
    values, binder, body = loop.params
    if isinstance(binder, Var):
        return values, binder, body
    (snapshot,) = (var for var in body.iter_declared_vars() if var.name == name)
    return values, snapshot, body


def test_input_qasm_loader_preserves_unsigned_loop_comparisons(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.classical import expr, types

    from quport._qasm_import import _supports_uint_loop_captures

    path = tmp_path / "loops.qasm"
    path.write_text(
        """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[1] c;
for uint[8] i in [0:2] {
  if (1 <= i) { h q[0]; }
  for uint[5] i in [2:-1:0] {
    if (i != 1) { x q[0]; }
    if (c[0]) { continue; }
  }
  for int j in {1, 3} {
    rx(j) q[1];
    while (i != 1) { x q[1]; break; }
  }
  for uint[7] j in {1, 3} {
    if (i == 1) { h q[1]; }
  }
}
for uint[7] i in {1, 3} { rx(i) q[1]; }
""",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(str(path))
    outer_loop, angle_only = (
        item.operation for item in circuit.data if isinstance(item.operation, ForLoopOp)
    )
    indices, outer, outer_body = _uint_loop_parts(outer_loop, "i")
    assert indices == range(3)
    assert outer.type == types.Uint(8)
    outer_predicate = next(
        item.operation for item in outer_body.data if item.operation.name == "if_else"
    )
    assert outer_predicate.condition == expr.less_equal(1, outer)

    inner_loop, legacy_loop, unused_loop = (
        item.operation
        for item in outer_body.data
        if isinstance(item.operation, ForLoopOp)
    )
    indices, inner, inner_body = _uint_loop_parts(inner_loop, "i")
    assert indices == range(2, -1, -1)
    assert inner.type == types.Uint(5) and inner != outer
    inner_predicate, early_exit = (
        item.operation for item in inner_body.data if item.operation.name == "if_else"
    )
    assert inner_predicate.condition == expr.not_equal(inner, 1)
    assert early_exit.blocks[0].data[0].operation.name == "continue_loop"

    indices, legacy, legacy_body = legacy_loop.params
    assert indices == (1, 3)
    assert isinstance(legacy, Parameter)
    assert legacy_body.data[0].operation.params == [legacy]
    while_loop = legacy_body.data[1].operation
    assert while_loop.condition == expr.not_equal(outer, 1)
    assert while_loop.blocks[0].data[1].operation.name == "break_loop"

    _, unused, unused_body = unused_loop.params
    assert isinstance(unused, expr.Var if _supports_uint_loop_captures() else Parameter)
    assert unused_body.data[0].operation.condition == expr.equal(outer, 1)
    assert isinstance(angle_only.params[1], Parameter)


@pytest.mark.parametrize("masked", [False, True])
def test_input_qasm_loader_preserves_nested_unsigned_loop_capture(
    tmp_path: Path, masked: bool
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.classical import expr

    from quport._qasm_import import _supports_uint_loop_captures

    path = tmp_path / "nested-unsigned.qasm"
    path.write_text(
        """OPENQASM 3.0;
include "stdgates.inc";
qubit q;
for uint[8] outer in [0:2] {
  for int intermediate in [0:1] {
    for uint[5] inner in [0:2] {
      if (outer < inner) { x q; }
    }
  }
}
""".replace("outer < inner", "(outer & 3) < inner" if masked else "outer < inner"),
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(str(path))
    _, outer, outer_body = _uint_loop_parts(circuit.data[-1].operation, "outer")
    intermediate = outer_body.data[-1].operation.blocks[0]
    inner_loop = intermediate.data[-1].operation
    indices, inner, inner_body = _uint_loop_parts(inner_loop, "inner")
    assert indices == range(3)
    if not _supports_uint_loop_captures():
        assert isinstance(inner_loop.params[1], Parameter)
        assert not tuple(inner_body.iter_input_vars())
    selector = expr.bit_and(outer, 3) if masked else outer
    assert inner_body.data[-1].operation.condition == expr.less(selector, inner)


def test_input_qasm_loader_keeps_angle_only_loop_indices_legacy(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.classical import expr, types

    from quport._qasm_import import _supports_uint_loop_variables

    path = tmp_path / "angle-only.qasm"
    path.write_text(
        """OPENQASM 3.0;
include "stdgates.inc";
qubit q;
for uint[8] i in [0:2] {
  for uint[5] i in [0:2] { rx(i) q; }
}
""",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(str(path))
    _, outer, outer_body = circuit.data[0].operation.params
    if _supports_uint_loop_variables():
        assert isinstance(outer, expr.Var) and outer.type == types.Uint(8)
        assert tuple(outer_body.iter_input_vars()) == (outer,)
    else:
        assert isinstance(outer, Parameter)
    _, inner, inner_body = outer_body.data[0].operation.params
    assert isinstance(inner, Parameter)
    assert inner_body.data[0].operation.params == [inner]


@pytest.mark.parametrize("comparison", [False, True])
def test_input_qasm_loader_round_trips_an_emitted_unsigned_loop(
    tmp_path: Path, comparison: bool
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport._qasm_import import _supports_uint_loop_variables
    from quport.distributed import qasm3_text

    if not _supports_uint_loop_variables():
        pytest.skip("this Qiskit release cannot construct a typed loop")

    circuit = QuantumCircuit(1)
    variable = expr.Var.new("q", types.Uint(8))
    with circuit.for_loop((2, 7, 4), variable):
        if comparison:
            with circuit.if_test(expr.equal(variable, 7)):
                circuit.x(0)
        else:
            circuit.x(0)
    path = tmp_path / "emitted.qasm"
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    loop = _load_qasm_circuit(str(path)).data[0].operation
    indices, reloaded, block = loop.params
    assert indices == (2, 7, 4)
    assert isinstance(reloaded, expr.Var) and reloaded.type == variable.type
    assert tuple(block.iter_input_vars()) == (reloaded,)
    if comparison:
        assert block.data[0].operation.condition == expr.equal(reloaded, 7)
    else:
        assert block.data[0].operation.name == "x"


def test_persisted_qasm_bundle_keeps_ordinary_compound_conditions(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    original = QuantumCircuit(arch.n_phys, 2)
    first, second = original.clbits
    original.measure(1, first)
    original.measure(2, second)
    with original.if_test(expr.logic_and(first, expr.logic_not(second))):
        original.cx(0, 3)
    with original.while_loop(expr.logic_or(first, second)):
        original.x(3)
        original.break_loop()
    with original.if_test((first, 1)):
        original.x(1)

    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(original), encoding="utf-8")
    mapped = _load_qasm_circuit(str(mapped_path))
    first, second = mapped.clbits
    assert mapped.data[2].operation.condition == expr.logic_and(
        first, expr.logic_not(second)
    )
    assert mapped.data[3].operation.condition == expr.logic_or(first, second)
    assert mapped.data[4].operation.condition == (first, 1)

    program = split_into_qpus(original, arch)
    saved = write_distributed_program(program, tmp_path / "qpus")
    (record,) = json.loads(saved["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(saved[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(merged) == qasm3_text(mapped)


@pytest.mark.parametrize("statement", ["if_test", "while_loop"])
@pytest.mark.parametrize(
    "form",
    [
        "bit",
        "register",
        "truth",
        "widened-truth",
        "uint-comparison",
        "register-order",
        "register-inequality",
        "bit-equality",
        "register-mask",
        "bitwise-bits",
        "register-complement",
        "register-shifts",
        "shifted-typed-literal",
        "register-arithmetic",
        "mask-truth",
    ],
)
def test_input_qasm_loader_preserves_ordinary_classical_conditions(
    tmp_path: Path, statement: str, form: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.distributed import qasm3_text

    def condition(circuit: QuantumCircuit) -> expr.Expr:
        bit, register = circuit.clbits[0], circuit.cregs[0]
        if form == "bit":
            return expr.cast(bit, types.Bool())
        if form == "register":
            return expr.cast(register, types.Bool())
        if form == "truth":
            return expr.Cast(expr.lift(register), types.Bool(), implicit=True)
        if form == "widened-truth":
            widened = expr.cast(register, types.Uint(5))
            return expr.Cast(widened, types.Bool(), implicit=True)
        if form == "register-order":
            return expr.less(register, 1)
        if form == "register-inequality":
            return expr.not_equal(register, 2)
        if form == "bit-equality":
            return expr.equal(bit, circuit.clbits[1])
        if form == "register-mask":
            return expr.equal(expr.bit_and(register, 1), 1)
        if form == "bitwise-bits":
            return expr.bit_xor(bit, expr.bit_not(circuit.clbits[1]))
        if form == "register-complement":
            return expr.equal(expr.bit_not(expr.bit_or(1, register)), 2)
        if form == "register-shifts":
            return expr.less(expr.shift_right(expr.shift_left(register, 1), 1), 2)
        if form == "shifted-typed-literal":
            return expr.equal(expr.shift_left(expr.cast(1, types.Uint(3)), register), 4)
        if form == "register-arithmetic":
            summed = expr.add(register, 1)
            scaled = expr.mul(expr.sub(summed, 1), 2)
            return expr.equal(expr.div(scaled, 2), 1)
        if form == "mask-truth":
            return expr.Cast(expr.bit_and(register, 1), types.Bool(), implicit=True)
        return expr.equal(expr.cast(bit, types.Uint(3)), 1)

    original = QuantumCircuit(1, 2)
    with getattr(original, statement)(condition(original)):
        original.x(0)
        if statement == "while_loop":
            original.break_loop()
    path = tmp_path / "condition.qasm"
    path.write_text(qasm3_text(original), encoding="utf-8")

    loaded = _load_qasm_circuit(str(path))
    (instruction,) = loaded.data
    assert instruction.operation.condition == condition(loaded)
    assert qasm3_text(loaded) == path.read_text(encoding="utf-8")


@pytest.mark.parametrize("operand", ["c & -1", "1 << c"])
def test_qasm_condition_rejects_unproven_unsigned_operands(
    tmp_path: Path, operand: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "condition.qasm"
    path.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
        f"bit[2] c;\nqubit q;\nif (({operand}) == 1) {{ x q; }}\n",
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="unsupported binary operation"):
        _load_qasm_circuit(str(path))


@pytest.mark.parametrize(
    ("predicate", "exported"),
    [
        ('bool(~"1111") && c[0]', "bool(~uint[4](15)) && c[0]"),
        ('bool(~"00_01") && c[0]', "bool(~uint[4](1)) && c[0]"),
        ('bool("0001" << 2) || c[0]', "bool(uint[4](1) << 2) || c[0]"),
        ('bool("0100" >> 2) || c[0]', "bool(uint[4](4) >> 2) || c[0]"),
        ('"00_01"[-4] && c[0]', "uint[4](1)[0] && c[0]"),
    ],
    ids=["all-ones", "leading-zeroes", "left-shift", "right-shift", "negative-index"],
)
def test_qasm_condition_preserves_bitstring_literal_width(
    tmp_path: Path, predicate: str, exported: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from quport.distributed import qasm3_text

    path = tmp_path / "condition.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; bit[2] c; qubit q; '
        f"if ({predicate}) {{ x q; }}",
        encoding="utf-8",
    )

    loaded = _load_qasm_circuit(path)
    (branch,) = loaded.data
    assert branch.operation.blocks[0].data[0].operation.name == "x"
    source = qasm3_text(loaded)
    assert f"if ({exported}) {{" in source
    path.write_text(source, encoding="utf-8")
    round_tripped = _load_qasm_circuit(path)
    assert round_tripped.data[0].operation.condition == branch.operation.condition
    assert qasm3_text(round_tripped) == source


@pytest.mark.parametrize(
    "predicate",
    ['"0001"[4]', '"0001"[-5]', 'bool("0001" << -1)', 'bool("0001" & "01")'],
)
def test_qasm_condition_rejects_invalid_bitstring_operations(
    tmp_path: Path, predicate: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    path = tmp_path / "condition.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; bit[2] c; qubit q; '
        f"if ({predicate} && c[0]) {{ x q; }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    "form",
    [
        "bit",
        "register",
        "cast",
        "mask",
        "wide-register",
        "wide-cast",
        "grouped-default",
    ],
)
def test_persisted_qasm_bundle_preserves_emitted_switch_scopes(
    tmp_path: Path, form: str
) -> None:
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr, types

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    wide = form.startswith("wide-")
    if wide:
        original = QuantumCircuit(
            QuantumRegister(arch.n_phys, "q"), ClassicalRegister(33, "switch_dummy")
        )
    else:
        original = QuantumCircuit(arch.n_phys, 2)
    first, second = original.clbits[:2]
    register = original.cregs[0]
    original.measure(0, first)
    original.measure(2, second)
    target = {
        "bit": first,
        "register": register,
        "cast": expr.cast(first, types.Uint(3)),
        "mask": expr.bit_and(register, 1),
        "wide-register": register,
        "wide-cast": expr.cast(register, types.Uint(33)),
        "grouped-default": register,
    }[form]
    if wide:
        original.measure(2, original.clbits[32])
    labels = (0, 1, 1 << 32) if wide else (0, 1)
    with original.switch(target) as case:
        with case(*labels):
            original.cx(0, 3)
        defaults = (2, case.DEFAULT) if form == "grouped-default" else (case.DEFAULT,)
        with case(*defaults):
            nested_target = expr.cast(second, types.Uint(32)) if wide else second
            with original.switch(nested_target) as inner:
                with inner(0):
                    original.h(3)
                inner_defaults = (
                    (1, inner.DEFAULT)
                    if form == "grouped-default"
                    else (inner.DEFAULT,)
                )
                with inner(*inner_defaults):
                    with original.if_test(expr.cast(register, types.Bool())):
                        original.x(3)
    with original.switch(register) as local_case:
        with local_case(0):
            original.z(0)

    source = qasm3_text(original)
    if wide:
        assert re.findall(r"(?m)^uint\[(\d+)\] switch_dummy_\d+;", source) == [
            "33",
            "32",
            "33",
        ]
        assert "case 0, 1, 4294967296 {" in source
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")
    mapped = _load_qasm_circuit(str(mapped_path))
    assert qasm3_text(mapped) == source

    program = split_into_qpus(original, arch)
    saved = write_distributed_program(program, tmp_path / "qpus")
    (record,) = json.loads(saved["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(saved[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(merged) == source

    if form == "grouped-default":
        # The archived JSON retains labels that Qiskit drops when it emits
        # their shared default branch.
        assert record["control"]["cases"] == [[0, 1], [2, None]]
        (nested,) = [
            item["control"]
            for item in record["control"]["nested"]
            if item["control"].get("operation") == "switch_case"
        ]
        assert nested["cases"] == [[0], [1, None]]
        for cases in (
            [[0, 2], [1, None]],
            [[0, 1], [1, None]],
            [[0, 1], [4, None]],
            [[0, 1], [True, None]],
            [[0, 1], [None, 2]],
            [[0, 1], [2]],
        ):
            modified = deepcopy(record["control"])
            modified["cases"] = cases
            with pytest.raises(ValueError, match="different classical control"):
                reassemble_distributed_program(
                    mapped, local, [replace(manifest, control=modified)], arch
                )


@pytest.mark.parametrize("form", ["if", "switch", "indexed-equal", "direct-equal"])
def test_persisted_qasm_bundle_preserves_constant_register_index_access(
    tmp_path: Path, form: str
) -> None:
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import ClassicalRegister
    from qiskit.circuit import Clbit
    from qiskit.circuit.classical import expr

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    original = QuantumCircuit(arch.n_phys)
    selected, unrelated, extra = Clbit(), Clbit(), Clbit()
    original.add_bits([selected, unrelated, extra])
    flags = ClassicalRegister(bits=[unrelated, selected], name="flags")
    original.add_register(flags, ClassicalRegister(bits=[extra], name="extra"))

    indexed = expr.index(flags, 1)
    original.measure(2, selected)
    with original.if_test(indexed):
        original.x(0)
    original.measure(1, unrelated)
    with original.if_test((unrelated, 1)):
        original.h(3)
    if form == "switch":
        with original.switch(indexed) as case:
            with case(1):
                original.cx(0, 3)
    else:
        condition = {
            "if": indexed,
            "indexed-equal": expr.equal(indexed, True),
            "direct-equal": expr.equal(selected, True),
        }[form]
        with original.if_test(condition):
            original.cx(0, 3)

    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(original), encoding="utf-8")
    mapped = _load_qasm_circuit(str(mapped_path))
    program = split_into_qpus(original, arch)
    saved = write_distributed_program(program, tmp_path / "qpus")
    (record,) = json.loads(saved["remote_ops"].read_text(encoding="utf-8"))
    (live,) = program.remote_ops
    manifest = replace(live, params=tuple(record["params"]), control=record["control"])
    assert record["control"]["classical_accesses"] == [1]
    local = {
        qpu: _load_qasm_circuit(str(saved[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }

    for source, remote in ((original, live), (mapped, manifest)):
        merged = reassemble_distributed_program(source, local, [remote], arch)
        assert len(merged.data) == 5
        positions = {
            tuple(merged.find_bit(qubit).index for qubit in instruction.qubits): index
            for index, instruction in enumerate(merged.data)
        }
        assert positions[(2,)] < positions[(0,)] < positions[(0, 3)]
        assert positions[(1,)] < positions[(3,)] < positions[(0, 3)]

    if form != "direct-equal":
        legacy_control = deepcopy(record["control"])
        legacy_control["classical_accesses"] = [0, 1]
        legacy_manifest = replace(manifest, control=legacy_control)
        legacy = reassemble_distributed_program(mapped, local, [legacy_manifest], arch)
        assert qasm3_text(legacy) == qasm3_text(merged)

    if form == "if":
        for register, index, accesses in (
            ([0, 1], 0, [0, 1]),
            ([0, 1], True, [0, 1]),
            ([2, 1], 1, [1, 2]),
            ([1, 0], 0, [0, 1]),
            ([0, 1], 1, [0, 1, 2]),
        ):
            modified = deepcopy(record["control"])
            modified["condition"]["target"]["indices"] = register
            modified["condition"]["index"]["value"] = index
            modified["classical_accesses"] = accesses
            with pytest.raises(ValueError, match="different classical control"):
                reassemble_distributed_program(
                    mapped, local, [replace(manifest, control=modified)], arch
                )


@pytest.mark.parametrize(
    ("offset", "selected"),
    [
        ("uint[2](1)", 1),
        ("uint[2](uint[4](1))", 1),
        ("uint[2](true)", 1),
        ("uint[2](false)", 0),
        ("uint[2](bool(2))", 1),
        ("uint[2](2) ^ uint[2](3)", 1),
        ("uint[2](9)", 1),
        ("uint[2](1) | uint[2](0)", 1),
        ("uint[2](3) & uint[2](1)", 1),
        ("uint[2](true & true)", 1),
        ("~uint[2](2)", 1),
        ("~uint[3](7)", 0),
        ("uint[2](~false)", 1),
        ("uint[2](!false)", 1),
        ("uint[2](2) >> 1", 1),
        ("(uint[2](1) << 1) >> 1", 1),
        ("uint[2](3) << 1", 2),
        ("uint[2](3) << 2", 0),
        ("uint[2](3) >> 1000000000", 0),
        ("uint[2](1) + uint[2](0)", 1),
        ("uint[2](3) + uint[2](2)", 1),
        ("uint[2](2) - uint[2](1)", 1),
        ("uint[2](0) - uint[2](1)", 3),
        ("uint[2](3) * uint[2](3)", 1),
        ("uint[2](3) / uint[2](2)", 1),
        ("uint[2](uint[2](3) > uint[2](2))", 1),
        ("uint[2](uint[2](1) == uint[2](1))", 1),
        ("uint[2](uint[2](1) == uint[3](1))", 1),
        ("uint[2](uint[2](3) < uint[2](2))", 0),
        ("uint[2](false != true)", 1),
        ("uint[2](true && true)", 1),
        ("uint[2](true || false)", 1),
    ],
)
def test_persisted_qasm_constant_cast_index_keeps_only_its_bit_dependency(
    tmp_path: Path, offset: str, selected: int
) -> None:
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    path = tmp_path / "cast-index.qasm"
    unrelated = 1 if selected == 0 else 0
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; bit[4] c; '
        f"c[{selected}] = measure q[1]; if (c[{offset}]) {{ cx q[0], q[3]; }} "
        f"c[{unrelated}] = measure q[2];",
        encoding="utf-8",
    )
    source = _load_qasm_circuit(path)
    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(source, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"]["classical_accesses"] == [selected]
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = _load_qasm_circuit(files["qpu_1"])
    assert [item.operation.name for item in local.data] == ["barrier", "measure"]
    # A local routing pass may move the disjoint measurement before the marker.
    local.data = list(reversed(local.data))
    files["qpu_1"].write_text(qasm3_text(local), encoding="utf-8")
    reloaded = {qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in (0, 1)}
    path.write_text(qasm3_text(source), encoding="utf-8")
    mapped = _load_qasm_circuit(path)

    merged = reassemble_distributed_program(mapped, reloaded, [manifest], arch)
    assert [item.operation.name for item in merged.data] == [
        "measure",
        "measure",
        "if_else",
    ]
    assert {merged.find_bit(item.clbits[0]).index for item in merged.data[:2]} == {
        selected,
        unrelated,
    }

    legacy = deepcopy(record["control"])
    legacy["classical_accesses"] = [0, 1, 2, 3]
    operand = legacy["condition"]["index"].get("operand")
    if operand is not None and operand["kind"] == "value" and operand["type"] == "Bool":
        operand["value"] = int(operand["value"])
    accepted = reassemble_distributed_program(
        mapped, reloaded, [replace(manifest, control=legacy)], arch
    )
    assert qasm3_text(accepted) == qasm3_text(merged)

    for invalid_type in (True, False):
        edited = deepcopy(legacy)
        literal = edited["condition"]["index"]
        if selected == 0 and literal.get("operator") in ("SHIFT_LEFT", "SHIFT_RIGHT"):
            literal = literal["right"]
        while literal["kind"] != "value":
            literal = (
                literal["left"] if literal["kind"] == "binary" else literal["operand"]
            )
        if invalid_type:
            literal["value"] = 2 if literal["type"] == "Bool" else True
        else:
            literal["value"] = int(not literal["value"])
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                mapped, reloaded, [replace(manifest, control=edited)], arch
            )

    index_kind = legacy["condition"]["index"]["kind"]
    if index_kind in ("binary", "unary"):
        edited = deepcopy(legacy)
        operand_key = "left" if index_kind == "binary" else "operand"
        edited["condition"]["index"][operand_key]["width"] += 1
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                mapped, reloaded, [replace(manifest, control=edited)], arch
            )
    if legacy["condition"]["index"].get("operator") == "DIV":
        edited = deepcopy(legacy)
        edited["condition"]["index"]["right"]["operand"]["value"] = 0
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                mapped, reloaded, [replace(manifest, control=edited)], arch
            )
    if operand is not None and operand.get("operator") in ("EQUAL", "GREATER", "LESS"):
        edited = deepcopy(legacy)
        edited["condition"]["index"]["operand"]["left"]["width"] += 1
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                mapped, reloaded, [replace(manifest, control=edited)], arch
            )


@pytest.mark.parametrize(
    "form",
    [
        "if",
        "while",
        "switch",
        "comparison",
        "logical",
        "cast-array",
        "register-index",
        "negated-index",
        "shifted-index",
        "arithmetic-index",
        "comparison-index",
        "logical-index",
    ],
)
def test_persisted_qasm_bundle_preserves_runtime_classical_index(
    tmp_path: Path, form: str
) -> None:
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr, types

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    original = QuantumCircuit(
        QuantumRegister(arch.n_phys, "q"),
        ClassicalRegister(2, "flags"),
        ClassicalRegister(1, "selector"),
    )
    flags, selector = original.cregs
    original.measure(0, flags[0])
    original.measure(1, flags[1])
    original.measure(2, selector[0])

    def predicate(circuit: QuantumCircuit) -> expr.Expr:
        register, position = circuit.cregs
        target = (
            expr.cast(register, types.Uint(2)) if form == "cast-array" else register
        )
        offset = (
            position
            if form == "register-index"
            else expr.cast(position[0], types.Uint(1))
        )
        if form == "negated-index":
            offset = expr.bit_not(offset)
        elif form == "shifted-index":
            offset = expr.shift_left(expr.cast(1, types.Uint(1)), offset)
        elif form == "arithmetic-index":
            offset = expr.add(offset, expr.cast(1, types.Uint(1)))
        elif form == "comparison-index":
            offset = expr.cast(
                expr.equal(offset, expr.cast(1, types.Uint(1))), types.Uint(1)
            )
        elif form == "logical-index":
            offset = expr.cast(expr.logic_or(True, position[0]), types.Uint(1))
        indexed = expr.index(target, offset)
        if form == "comparison":
            return expr.equal(indexed, True)
        if form == "logical":
            return expr.logic_and(indexed, position[0])
        return indexed

    if form == "switch":
        with original.switch(predicate(original)) as case:
            with case(1):
                original.cx(0, 3)
    elif form == "while":
        with original.while_loop(predicate(original)):
            original.cx(0, 3)
            original.break_loop()
    else:
        with original.if_test(predicate(original)):
            original.cx(0, 3)

    source = qasm3_text(original)
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")
    mapped = _load_qasm_circuit(str(mapped_path))
    operation = mapped.data[-1].operation
    selector_field = "target" if form == "switch" else "condition"
    assert getattr(operation, selector_field) == predicate(mapped)
    assert qasm3_text(mapped) == source

    program = split_into_qpus(original, arch)
    saved = write_distributed_program(program, tmp_path / "qpus")
    (record,) = json.loads(saved["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"]["classical_accesses"] == [0, 1, 2]
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(saved[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(merged) == source

    if form == "if":
        modified = deepcopy(record["control"])
        modified["condition"]["index"]["operand"]["index"] = 0
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                mapped, local, [replace(manifest, control=modified)], arch
            )


@pytest.mark.parametrize("form", ["if", "while", "switch"])
@pytest.mark.parametrize("target", ["cast", "addition"])
def test_persisted_qasm_bundle_preserves_literal_index_of_a_typed_expression(
    tmp_path: Path, form: str, target: str
) -> None:
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    original = QuantumCircuit(arch.n_phys, 2)
    original.measure(0, 0)
    original.measure(1, 1)

    def selector(circuit: QuantumCircuit) -> expr.Expr:
        (bits,) = circuit.cregs
        value = (
            expr.cast(bits, types.Uint(2)) if target == "cast" else expr.add(bits, 1)
        )
        return expr.index(value, 1)

    if form == "switch":
        with original.switch(selector(original)) as case:
            with case(1):
                original.cx(0, 3)
    elif form == "while":
        with original.while_loop(selector(original)):
            original.cx(0, 3)
            original.break_loop()
    else:
        with original.if_test(selector(original)):
            original.cx(0, 3)

    mapped_path = tmp_path / "mapped.qasm"
    source = qasm3_text(original)
    mapped_path.write_text(source, encoding="utf-8")
    mapped = _load_qasm_circuit(str(mapped_path))
    field = "target" if form == "switch" else "condition"
    assert getattr(mapped.data[-1].operation, field) == selector(mapped)

    program = split_into_qpus(original, arch)
    saved = write_distributed_program(program, tmp_path / "qpus")
    (record,) = json.loads(saved["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"]["classical_accesses"] == [0, 1]
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(saved[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(merged) == source
    if target == "addition" and form == "if":
        modified = deepcopy(record["control"])
        modified["condition"]["index"]["value"] = 0
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                mapped, local, [replace(manifest, control=modified)], arch
            )


@pytest.mark.parametrize("dynamic", [False, True])
def test_qasm_loader_preserves_loop_index_reads(tmp_path: Path, dynamic: bool) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    width = 1 if dynamic else 2
    condition = "flags[offset]" if dynamic else "offset[1]"
    path = tmp_path / "indexed-loop.qasm"
    path.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit q;\nbit[2] flags;\n'
        f"for uint[{width}] offset in {{0, 1}} {{ if ({condition}) {{ x q; }} }}\n",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(str(path))
    values, offset, body = _uint_loop_parts(loaded.data[-1].operation, "offset")
    assert values == (0, 1) and offset.type == types.Uint(width)
    expected = expr.index(loaded.cregs[0], offset) if dynamic else expr.index(offset, 1)
    assert body.data[-1].operation.condition == expected


def test_qasm_loader_preserves_an_unhandled_index_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3

    path = tmp_path / "indexed-qubit.qasm"
    path.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\n'
        "for uint[1] offset in {0, 1} { x q[offset]; }\n",
        encoding="utf-8",
    )

    original = TypeError("index must be int, slice or list")

    def raise_index_error(*args: object) -> QuantumCircuit:
        raise original

    monkeypatch.setattr(qasm3, "loads", raise_index_error)
    with pytest.raises(typer.BadParameter, match=str(original)) as failure:
        _load_qasm_circuit(str(path))
    assert failure.value.__cause__ is original


@pytest.mark.parametrize("form", ["direct", "indexed", "captured", "wide"])
@pytest.mark.parametrize("temporary", [False, True])
def test_qasm_bundle_preserves_unsigned_loop_selectors(
    tmp_path: Path, form: str, temporary: bool
) -> None:
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport._qasm_import import _supports_uint_loop_variables
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    wide = form == "wide"
    indexed = form in ("indexed", "captured")
    width = 33 if wide else 1
    temporary_type = "uint[33]" if wide else "int"
    selector = "flags[offset]" if indexed else "offset"
    if wide:
        selector = f"uint[33]({selector})"
    case_value = 1 << 32 if wide else 0
    temporary_declaration = f"{temporary_type} switch_dummy;\n" if temporary else ""
    assignment = f"switch_dummy = {selector};\n" if temporary else ""
    switch_target = "switch_dummy" if temporary else selector
    switch = (
        f"{assignment}switch ({switch_target}) {{"
        f"case {case_value} {{ cx q[0], q[3]; }} default {{ x q[0]; }} }}"
    )
    if form == "captured":
        switch = f"for int rotation_index in {{0, 1}} {{ rx(rotation_index) q[1]; {switch} }}"
    source = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\nbit[2] flags;\n'
        f"{temporary_declaration}"
        "flags[0] = measure q[1];\nflags[1] = measure q[2];\n"
        f"for uint[{width}] offset in {{0, 1}} {{ {switch} }}\n"
    )
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")

    def check_selector(circuit: QuantumCircuit) -> str | None:
        values, offset, body = _uint_loop_parts(circuit.data[-1].operation, "offset")
        assert values == (0, 1) and offset.type == types.Uint(width)
        angle_index = None
        if form == "captured":
            legacy = body.data[-1].operation
            angle_index = legacy.params[1].name
            body = legacy.blocks[0]
            assert body.data[0].operation.params == [legacy.params[1]]
        operation = body.data[-1].operation
        expected = expr.index(circuit.cregs[0], offset) if indexed else offset
        if wide and not temporary:
            expected = expr.cast(expected, types.Uint(width))
        assert operation.target == expected
        assert [labels for labels, _ in operation.cases_specifier()][0] == (case_value,)
        assert [branch.data[0].operation.name for branch in operation.blocks] == [
            "cx",
            "x",
        ]
        return angle_index

    mapped = _load_qasm_circuit(str(mapped_path))
    old_name = check_selector(mapped)
    dumped = qasm3_text(mapped)
    mapped_path.write_text(dumped, encoding="utf-8")
    reloaded = _load_qasm_circuit(str(mapped_path))
    new_name = check_selector(reloaded)

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    if not _supports_uint_loop_variables():
        with pytest.raises(ValueError, match="classical variables or stretches"):
            split_into_qpus(reloaded, arch)
        return

    reloaded_source = qasm3_text(reloaded)
    if old_name is not None and new_name is not None:
        assert (
            re.sub(rf"\b{re.escape(new_name)}\b", old_name, reloaded_source) == dumped
        )
    else:
        assert reloaded_source == dumped
    program = split_into_qpus(mapped, arch)
    saved = write_distributed_program(program, tmp_path / "qpus")
    (record,) = json.loads(saved["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(saved[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(merged) == reloaded_source


@pytest.mark.parametrize("width", [1, 33])
def test_qasm_loader_preserves_a_direct_register_switch(
    tmp_path: Path, width: int
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.controlflow import CASE_DEFAULT

    path = tmp_path / "register-switch.qasm"
    label = (1 << width) - 1
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        f"bit[{width}] c; switch (c) {{ case {label} {{ x q; }} default {{ h q; }} }}",
        encoding="utf-8",
    )

    loaded = _load_qasm_circuit(path)
    switch = loaded.data[0].operation
    assert switch.target == loaded.cregs[0]
    assert [labels for labels, _ in switch.cases_specifier()] == [
        (label,),
        (CASE_DEFAULT,),
    ]
    assert [block.data[0].operation.name for block in switch.blocks] == ["x", "h"]


@pytest.mark.parametrize(("width", "arithmetic"), [(4, False), (4, True), (33, False)])
def test_qasm_loader_preserves_same_width_signed_switch_cases(
    tmp_path: Path, width: int, arithmetic: bool
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types
    from qiskit.circuit.controlflow import CASE_DEFAULT

    from quport.distributed import qasm3_text

    sign_bit = 1 << (width - 1)
    operand = f"uint[{width}](c) + 1" if arithmetic else "c"
    path = tmp_path / "signed-switch.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        f"bit[{width}] c; switch (int[{width}]({operand})) {{ "
        f"case {-sign_bit}, -1 {{ x q; }} "
        f"case 0, {sign_bit - 1} {{ h q; }} default {{ z q; }} }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    switch = loaded.data[0].operation
    target = loaded.cregs[0]
    if arithmetic:
        target = expr.add(expr.cast(target, types.Uint(width)), 1)
    assert switch.target == target
    assert [labels for labels, _ in switch.cases_specifier()] == [
        (sign_bit, 2 * sign_bit - 1),
        (0, sign_bit - 1),
        (CASE_DEFAULT,),
    ]
    assert [block.data[0].operation.name for block in switch.blocks] == ["x", "h", "z"]

    dumped = qasm3_text(loaded)
    path.write_text(dumped, encoding="utf-8")
    assert qasm3_text(_load_qasm_circuit(path)) == dumped


@pytest.mark.parametrize(
    ("selector", "cases", "labels", "constant_target"),
    [
        ("uint[4](c)", "uint[4](2), uint[4](int[4](-1))", (2, 15), None),
        ("int[4](c)", "int[4](-8), int[4](uint[4](15))", (8, 15), None),
        ("int[4](int[5](-1))", "int[4](uint[4](15))", (15,), 15),
        ("int[4](1 + 2)", "uint[3](1 + 2)", (3,), 3),
        ("uint[4](int[4](-1))", "15", (15,), 15),
    ],
    ids=[
        "unsigned",
        "signed",
        "negative-selector",
        "positive-selector",
        "unsigned-selector",
    ],
)
def test_qasm_loader_preserves_sized_constant_switch_casts(
    tmp_path: Path,
    selector: str,
    cases: str,
    labels: tuple[int, ...],
    constant_target: int | None,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types
    from qiskit.circuit.controlflow import CASE_DEFAULT

    from quport.distributed import qasm3_text

    path = tmp_path / "constant-switch.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] c; '
        f"switch ({selector}) {{ case {cases} {{ x q; }} default {{ h q; }} }}",
        encoding="utf-8",
    )

    loaded = _load_qasm_circuit(path)
    switch = loaded.data[0].operation
    if constant_target is not None:
        assert switch.target == expr.Value(constant_target, types.Uint(4))
    elif selector.startswith("int"):
        assert switch.target == loaded.cregs[0]
    else:
        assert switch.target == expr.cast(loaded.cregs[0], types.Uint(4))
    assert [group for group, _ in switch.cases_specifier()] == [
        labels,
        (CASE_DEFAULT,),
    ]
    assert [block.data[0].operation.name for block in switch.blocks] == ["x", "h"]

    source = qasm3_text(loaded)
    path.write_text(source, encoding="utf-8")
    assert qasm3_text(_load_qasm_circuit(path)) == source


@pytest.mark.parametrize(
    "label",
    ["uint[4](-1)", "uint[4](int[5](-1))", "int[4](8)", "int[4](c)", "uint[0](0)"],
)
def test_qasm_loader_rejects_unproven_constant_switch_casts(
    tmp_path: Path, label: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "constant-switch.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] c; '
        f"switch (uint[4](c)) {{ case {label} {{ x q; }} }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("sliced", [False, True], ids=["whole", "slice"])
def test_qasm_loader_keeps_a_signed_switch_loop_index_in_scope(
    tmp_path: Path, sliced: bool
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.distributed import qasm3_text

    selector = "int[2](i[2:3])" if sliced else "int[4](i)"
    first_label = -2 if sliced else -8
    path = tmp_path / "signed-index-switch.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        "for uint[4] i in {0, 7, 8, 15} { "
        f"switch ({selector}) {{ case {first_label}, -1 {{ x q; }} }} }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    source = qasm3_text(loaded)
    path.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    for circuit in (loaded, reloaded):
        values, index, body = _uint_loop_parts(circuit.data[-1].operation, "i")
        assert values == (0, 7, 8, 15) and index.type == types.Uint(4)
        switch = body.data[-1].operation
        if sliced:
            width = types.Uint(2)
            low = expr.cast(expr.index(index, 2), width)
            high = expr.cast(expr.index(index, 3), width)
            assert switch.target == expr.bit_or(low, expr.shift_left(high, 1))
            assert [labels for labels, _ in switch.cases_specifier()] == [(2, 3)]
        else:
            assert switch.target == index
            assert [labels for labels, _ in switch.cases_specifier()] == [(8, 15)]
    if isinstance(loaded.data[-1].operation.params[1], Var):
        assert qasm3_text(reloaded) == source


@pytest.mark.parametrize(("width", "label"), [(4, -9), (4, 8), (3, -1)])
def test_qasm_loader_rejects_unproven_signed_switch_encodings(
    tmp_path: Path, width: int, label: int
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "signed-switch.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] c; '
        f"switch (int[{width}](c)) {{ case {label} {{ x q; }} }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("predicate", "lowered", "accesses"),
    [
        ("int[4](c) < 0", "(c ^ 8) < 8", (0, 1, 2, 3)),
        ("int[4](c) > int[4](d)", "(c ^ 8) > (d ^ 8)", tuple(range(8))),
        ("-2 < int[4](c)", "6 < (c ^ 8)", (0, 1, 2, 3)),
        ("int[4](c) == -1", "c == 15", (0, 1, 2, 3)),
        (
            "c[1] && int[2](c[3:-1:2]) >= int[2](-1)",
            "c[1] && ((uint[2](c[3]) | uint[2](c[2]) << 1) ^ 2) >= 1",
            (1, 2, 3),
        ),
        (
            "int[4](c) < int[3](d[2:-1:0])",
            "(c ^ 8) < (uint[4](uint[3](d[0]) << 2 | (uint[3](d[2]) | uint[3](d[1]) << 1))"
            " - (uint[4]((uint[3](d[0]) << 2 | (uint[3](d[2]) | uint[3](d[1]) << 1))[2]) << 3) ^ 8)",
            tuple(range(7)),
        ),
    ],
    ids=["sign", "registers", "literal-first", "equality", "compound-slice", "widened"],
)
def test_persisted_qasm_controls_keep_signed_comparisons(
    tmp_path: Path, predicate: str, lowered: str, accesses: tuple[int, ...]
) -> None:
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    path = tmp_path / "signed-predicate.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; bit[4] c; bit[4] d; '
        f"if ({predicate}) {{ cx q[0], q[3]; }}",
        encoding="utf-8",
    )
    mapped = _load_qasm_circuit(path)
    source = qasm3_text(mapped)
    assert f"if ({lowered}) {{" in source

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"]["classical_accesses"] == list(accesses)
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(reloaded) == qasm3_text(merged) == source


@pytest.mark.parametrize(
    "predicate",
    [
        "int[3](c) < 0",
        "int[4](c) < 8",
        "int[4](c) < uint[4](d)",
        "int[4](c) < int[4](d[2:-1:0])",
        "int[2](c[2]) < 0",
        "int[1](bool(c[2])) < 0",
    ],
)
def test_qasm_loader_rejects_unproven_signed_comparisons(
    tmp_path: Path, predicate: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "signed-predicate.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] c; bit[4] d; '
        f"if ({predicate}) {{ x q; }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("form", "selector", "indices", "operand"),
    [
        ("unsigned", "uint[2](c[1:2])", (1, 2), "register"),
        ("unsigned", "uint[4](c[3:-1:0])", (3, 2, 1, 0), "register"),
        ("unsigned", "uint[2](c[{3,1}])", (3, 1), "register"),
        ("signed", "int[2](c[3:-2:1])", (3, 1), "register"),
        ("comparison", "uint[2](c[-2:-1]) == 2", (2, 3), "register"),
        ("comparison", "c[/* selection */ {3,1}] == 2", (3, 1), "register"),
        ("bitstring-comparison", 'c[2:-1:0] == "001"', (2, 1, 0), "register"),
        ("bitstring-comparison", 'c[{3,1}] == "01"', (3, 1), "register"),
        ("boolean", "bool(c[1:2])", (1, 2), "register"),
        ("unsigned", "uint[2](c[-3:-1][{2,0}])", (3, 1), "register"),
        ("unsigned", "uint[2](uint[4](c)[1:2])", (1, 2), "typed-value"),
        ("signed", "int[2]((uint[4](c) + 1)[3:-2:1])", (3, 1), "typed-arithmetic"),
        ("boolean", "bool(uint[5](uint[4](c))[{-1,-2}])", (4, 3), "typed-widened"),
    ],
)
def test_persisted_qasm_controls_keep_inline_bit_view_casts(
    tmp_path: Path, form: str, selector: str, indices: tuple[int, ...], operand: str
) -> None:
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    if form in ("unsigned", "signed"):
        label = -2 if form == "signed" else 2
        statement = f"switch ({selector}) {{ case {label} {{ cx q[0], q[3]; }} }}"
    else:
        statement = f"if ({selector}) {{ cx q[0], q[3]; }}"
    path = tmp_path / "inline-view.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; bit[4] c; ' + statement,
        encoding="utf-8",
    )
    mapped = _load_qasm_circuit(path)
    (register,) = mapped.cregs
    width = types.Uint(len(indices))
    uint = expr.cast(register, types.Uint(4))
    source_value = {
        "typed-value": uint,
        "typed-arithmetic": expr.add(uint, 1),
        "typed-widened": expr.cast(uint, types.Uint(5)),
    }.get(operand)
    bits = (
        register[index] if source_value is None else expr.index(source_value, index)
        for index in indices
    )
    low, *high = (expr.cast(bit, width) for bit in bits)
    first_pair = expr.bit_or(low, expr.shift_left(high[0], 1))
    expected = first_pair
    if len(indices) == 3:
        expected = expr.bit_or(expr.shift_left(high[1], 2), first_pair)
    elif len(indices) == 4:
        expected = expr.bit_or(
            first_pair,
            expr.bit_or(expr.shift_left(high[1], 2), expr.shift_left(high[2], 3)),
        )
    control = mapped.data[0].operation
    if form in ("unsigned", "signed"):
        assert control.target == expected
        assert [labels for labels, _ in control.cases_specifier()] == [(2,)]
    elif form == "comparison":
        assert control.condition == expr.equal(expected, 2)
    elif form == "bitstring-comparison":
        assert control.condition == expr.equal(expected, expr.cast(1, width))
    else:
        assert control.condition == expr.cast(expected, types.Bool())

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    accesses = sorted(indices) if source_value is None else list(range(len(register)))
    assert record["control"]["classical_accesses"] == accesses
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    source = qasm3_text(mapped)
    path.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(merged) == source


@pytest.mark.parametrize(
    ("form", "predicate", "lowered", "accesses"),
    [
        ("if", "(c[0:0] == 1) && c[2]", "uint[1](c[0]) == 1 && c[2]", [0, 2]),
        (
            "while",
            "!(c[3:-1:2] != 2)",
            "!((uint[2](c[3]) | uint[2](c[2]) << 1) != 2)",
            [2, 3],
        ),
        (
            "switch",
            "uint[1](bool(2 == c[0:1]))",
            "uint[1](bool(2 == (uint[2](c[0]) | uint[2](c[1]) << 1)))",
            [0, 1],
        ),
        (
            "switch",
            "c[{3,1}]",
            "switch_dummy = uint[2](c[3]) | uint[2](c[1]) << 1;",
            [1, 3],
        ),
        (
            "switch",
            "c[3:-2:0]",
            "switch_dummy = uint[2](c[3]) | uint[2](c[1]) << 1;",
            [1, 3],
        ),
        ("if", "c[3:-2:0]", "if (uint[2](c[3]) | uint[2](c[1]) << 1)", [1, 3]),
        (
            "if",
            "c[3:-2:0] < 3",
            "if ((uint[2](c[3]) | uint[2](c[1]) << 1) < 3)",
            [1, 3],
        ),
        (
            "if",
            "c[{3,3}] == 3",
            "if ((uint[2](c[3]) | uint[2](c[3]) << 1) == 3)",
            [3],
        ),
        (
            "while",
            "(c[{3,1}] != 1) && c[0]",
            "while ((uint[2](c[3]) | uint[2](c[1]) << 1) != 1 && c[0])",
            [0, 1, 3],
        ),
        (
            "while",
            "bool(int[2](c[3:-2:0]))",
            "while (bool(uint[2](c[3]) | uint[2](c[1]) << 1))",
            [1, 3],
        ),
        (
            "switch",
            "uint[2](int[2](c[3:-2:0]))",
            "switch_dummy = uint[2](uint[2](c[3]) | uint[2](c[1]) << 1);",
            [1, 3],
        ),
        ("if", "bool(int[4](0))", "if (bool(0))", []),
        ("if", "bool(int[4](-1))", "if (bool(15))", []),
        ("if", "bool(int[1](c[2]))", "if (bool(uint[1](c[2])))", [2]),
        ("signed-switch", "int[1](c[2])", "switch_dummy = uint[1](c[2]);", [2]),
        (
            "if",
            "int[1](uint[4](c)[3]) == -1",
            "if (uint[1](uint[4](c)[3]) == 1)",
            [0, 1, 2, 3],
        ),
        ("if", "int[1](c[3:-1:0][1])[-1]", "if (uint[1](c[2])[0])", [2]),
        (
            "if",
            "c[int[1](c[0])]",
            "if (c[uint[2](uint[1](c[0])) + uint[2](uint[1](c[0])[0]) * uint[2](2)])",
            [0, 1, 2, 3],
        ),
        ("if", "~uint[4](int[4](0)) == 15", "if (~uint[4](0) == 15)", []),
        ("if", "int[4](c)[-1]", "if (c[3])", [3]),
        ("if", "int[4](c)[uint[2](1)]", "if (c[1])", [1]),
        (
            "while",
            "int[4](c)[3:-1:2] == 1",
            "while ((uint[2](c[3]) | uint[2](c[2]) << 1) == 1)",
            [2, 3],
        ),
        ("switch", "int[2](c[3:-2:0])[1]", "switch_dummy = c[1];", [1]),
        ("switch", "int[3](-1)[-1]", "switch_dummy = uint[3](7)[2];", []),
        (
            "if",
            "int[2](c[3:-2:0])[uint[1](c[0])]",
            "if ((uint[2](c[3]) | uint[2](c[1]) << 1)[uint[1](c[0])])",
            [0, 1, 3],
        ),
        ("if", "c[3:-1:0][3]", "if (c[0])", [0]),
        ("if", "c[3:-1:0][3] == true", "if (c[0])", [0]),
        ("if", "true != c[3:-1:0][3]", "if (!c[0])", [0]),
        ("while", "c[-2:-1][-1] && c[0]", "while (c[3] && c[0])", [0, 3]),
        ("switch", "c[3:-1:0][int[2](-1)]", "switch_dummy = c[0];", [0]),
        ("if", "uint[4](c)[3:-1:0][2:3][0]", "if (uint[4](c)[1])", [0, 1, 2, 3]),
        (
            "if",
            "c[3:-2:0][uint[1](c[0])]",
            "if ((uint[2](c[3]) | uint[2](c[1]) << 1)[uint[1](c[0])])",
            [0, 1, 3],
        ),
    ],
)
def test_persisted_qasm_controls_keep_nested_bit_views(
    tmp_path: Path, form: str, predicate: str, lowered: str, accesses: list[int]
) -> None:
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    gate = "cx q[0], q[3];"
    case_label = {"switch": 1, "signed-switch": -1}.get(form)
    statement = (
        f"switch ({predicate}) {{ case {case_label} {{ {gate} }} }}"
        if case_label is not None
        else f"{form} ({predicate}) {{ {gate} }}"
    )
    path = tmp_path / "nested-bit-view.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; bit[4] c; ' + statement,
        encoding="utf-8",
    )
    mapped = _load_qasm_circuit(path)
    source = qasm3_text(mapped)
    assert lowered in source

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"].get("classical_accesses", []) == accesses
    if form == "signed-switch":
        assert record["control"]["cases"] == [[1]]
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    path.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(reloaded) == qasm3_text(merged) == source


@pytest.mark.parametrize(
    "predicate",
    [
        "c[1:4] == 0",
        "c[2:1] == 0",
        "c[2:2] == 2",
        "c[3:-1:0][4]",
        "c[3:-1:0][-5]",
        "c[3:-1:0][uint[3](4)]",
        "c[2:1][0]",
        "c[9:-1:0][0]",
        "c[{3,4}] == 1",
        "c[2:1]",
        "bool(int[3](c))",
        "uint[3](int[4](c)) == 2",
        "int[4](c)[-5]",
        "int[3](c)[-1]",
        "int[3](c[3:-2:0])[0]",
    ],
)
def test_qasm_loader_rejects_invalid_nested_bit_views(
    tmp_path: Path, predicate: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    path = tmp_path / "invalid-bit-view.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] c; '
        f"if (c[0] && ({predicate})) {{ x q; }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("predicate", "message"),
    [
        ("c[0:7] == 0", "outside its register"),
        ("c[1:0] == 0", "must be nonempty"),
        ("c[{3,1}] == 7", "does not fit the unsigned operand width"),
    ],
)
def test_qasm_loader_rejects_invalid_direct_bit_views(
    tmp_path: Path, predicate: str, message: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    path = tmp_path / "invalid-direct-bit-view.qasm"
    path.write_text(
        f"OPENQASM 3.1; qubit q; bit[4] c; if ({predicate}) {{ reset q; }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match=message):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    "selector",
    [
        "uint[3](c[1:2])",
        "uint[2](c[2:9])",
        "uint[2](c[-9:1])",
        "uint[2](c[{1,9}])",
        "int[3](c[1:2])",
        "uint[2](q[1:2])",
        "uint[3](uint[4](c)[1:2])",
        "uint[2](uint[4](c)[2:9])",
        "uint[2](uint[4](c)[{0,4}])",
    ],
)
def test_qasm_loader_rejects_unproven_casts_of_inline_bit_views(
    tmp_path: Path, selector: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    path = tmp_path / "invalid-inline-view.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; bit[4] c; '
        f"switch ({selector}) {{ case 1 {{ x q[0]; }} }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("argument", ["-1", "1 - 2"])
@pytest.mark.parametrize("form", ["if", "switch"])
def test_qasm_loader_preserves_truth_of_negative_integer_constants(
    tmp_path: Path, form: str, argument: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.distributed import qasm3_text

    cast = f"bool({argument})"
    statement = (
        f"if ({cast}) {{ x q; }}"
        if form == "if"
        else f"switch (uint[1]({cast})) {{ case 1 {{ x q; }} }}"
    )
    path = tmp_path / "signed-truth.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; ' + statement,
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    operation = loaded.data[0].operation
    if form == "if":
        assert operation.condition == expr.lift(True)
    else:
        assert operation.target == expr.cast(True, types.Uint(1))

    dumped = qasm3_text(loaded)
    path.write_text(dumped, encoding="utf-8")
    assert qasm3_text(_load_qasm_circuit(path)) == dumped


@pytest.mark.parametrize("form", ["if", "while", "switch"])
@pytest.mark.parametrize(
    ("width", "arithmetic", "offset", "position"),
    [
        (4, False, "-1", 3),
        (4, False, "-4", 0),
        (4, True, "1 - 3", 2),
        (5, False, "-1", 4),
    ],
)
def test_qasm_loader_resolves_negative_indices_on_unsigned_expressions(
    tmp_path: Path, form: str, width: int, arithmetic: bool, offset: str, position: int
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.distributed import qasm3_text

    target = "uint[4](c)"
    if width != 4:
        target = f"uint[{width}]({target})"
    if arithmetic:
        target = f"({target} + 1)"
    read = f"{target}[{offset}]"
    statement = {
        "if": f"if ({read}) {{ x q; }}",
        "while": f"while ({read}) {{ x q; break; }}",
        "switch": f"switch (uint[1]({read})) {{ case 1 {{ x q; }} }}",
    }[form]
    path = tmp_path / "relative-index.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; bit[4] c; ' + statement,
        encoding="utf-8",
    )

    loaded = _load_qasm_circuit(path)
    value = expr.cast(loaded.cregs[0], types.Uint(4))
    if width != 4:
        value = expr.cast(value, types.Uint(width))
    if arithmetic:
        value = expr.add(value, 1)
    indexed = expr.index(value, position)
    operation = loaded.data[0].operation
    if form == "switch":
        assert operation.target == expr.cast(indexed, types.Uint(1))
    else:
        assert operation.condition == indexed

    source = qasm3_text(loaded)
    assert f")[{position}]" in source
    path.write_text(source, encoding="utf-8")
    assert qasm3_text(_load_qasm_circuit(path)) == source


@pytest.mark.parametrize("offset", [-5, 4])
def test_qasm_loader_rejects_indices_outside_the_unsigned_expression(
    tmp_path: Path, offset: int
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "invalid-index.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; bit[4] c; '
        f"switch (uint[1](uint[4](c)[{offset}])) {{ case 1 {{ x q; }} }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("size", "source_index", "exported_index", "accesses"),
    [
        (5, "c[int[3](-1)]", "c[4]", (4,)),
        (5, "uint[5](c)[int[3](uint[3](7))]", "uint[5](c)[4]", tuple(range(5))),
        (
            4,
            "c[int[3](i)]",
            "c[uint[3](i) + uint[3](i[2]) * uint[3](4)]",
            tuple(range(7)),
        ),
        (
            5,
            "c[int[3](i)]",
            "c[uint[3](i) + uint[3](i[2]) * uint[3](5)]",
            tuple(range(8)),
        ),
        (8, "c[int[3](i)]", "c[uint[3](i)]", tuple(range(11))),
        (
            9,
            "uint[9](c)[int[3](i)]",
            "uint[9](c)[uint[4](uint[3](i)) + uint[4](i[2]) * uint[4](1)]",
            tuple(range(12)),
        ),
    ],
    ids=["literal-bit", "literal-word", "power-of-two", "odd-size", "encoded", "wide"],
)
def test_persisted_qasm_controls_keep_bounded_signed_indices(
    tmp_path: Path,
    size: int,
    source_index: str,
    exported_index: str,
    accesses: tuple[int, ...],
) -> None:
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    path = tmp_path / "signed-index.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; '
        f"bit[{size}] c; bit[3] i; if ({source_index}) {{ cx q[0], q[3]; }}",
        encoding="utf-8",
    )
    mapped = _load_qasm_circuit(path)
    source = qasm3_text(mapped)
    assert f"if ({exported_index}) {{" in source

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"]["classical_accesses"] == list(accesses)
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    path.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(reloaded) == qasm3_text(merged) == source


@pytest.mark.parametrize(
    ("size", "source_index"),
    [
        (4, "c[uint[3](4)]"),
        (4, "uint[4](c)[uint[3](4)]"),
        (4, "c[int[4](-5)]"),
        (4, "c[int[4](4)]"),
        (3, "c[int[3](i)]"),
    ],
)
def test_qasm_loader_rejects_unproven_typed_bit_indices(
    tmp_path: Path, size: int, source_index: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "invalid-index.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        f"bit[{size}] c; bit[3] i; if ({source_index}) {{ x q; }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("form", ["if", "while", "switch"])
@pytest.mark.parametrize("value", [False, True])
def test_persisted_qasm_bundle_preserves_boolean_literal_selectors(
    tmp_path: Path, form: str, value: bool
) -> None:
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    original = QuantumCircuit(arch.n_phys)
    selector = expr.lift(value)
    if form == "switch":
        with original.switch(selector) as case:
            with case(1):
                original.cx(0, 3)
            with case(case.DEFAULT):
                original.x(0)
    elif form == "while":
        with original.while_loop(selector):
            original.cx(0, 3)
            original.break_loop()
    else:
        with original.if_test(selector):
            original.cx(0, 3)

    source = qasm3_text(original)
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")
    mapped = _load_qasm_circuit(str(mapped_path))
    field = "target" if form == "switch" else "condition"
    assert getattr(mapped.data[0].operation, field) == selector
    assert qasm3_text(mapped) == source

    program = split_into_qpus(original, arch)
    saved = write_distributed_program(program, tmp_path / "qpus")
    (record,) = json.loads(saved["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"][field]["value"] is value
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(saved[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(merged) == source

    integer_spelling = deepcopy(record["control"])
    integer_spelling[field]["value"] = int(value)
    legacy = replace(manifest, control=integer_spelling)
    merged = reassemble_distributed_program(mapped, local, [legacy], arch)
    assert qasm3_text(merged) == source

    for invalid in (not value, 2):
        modified = deepcopy(record["control"])
        modified[field]["value"] = invalid
        with pytest.raises(ValueError, match="different classical control"):
            reassemble_distributed_program(
                mapped, local, [replace(manifest, control=modified)], arch
            )


@pytest.mark.parametrize(
    ("width", "value"), [(1, 0), (5, 2), (31, 1 << 30), (40, (1 << 39) + 1)]
)
def test_persisted_qasm_bundle_preserves_uint_literal_switch_width(
    tmp_path: Path, width: int, value: int
) -> None:
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    original = QuantumCircuit(arch.n_phys)
    target = expr.Value(value, types.Uint(width))
    with original.switch(target) as case:
        with case(value):
            original.cx(0, 3)
        with case(case.DEFAULT):
            original.x(0)

    source = qasm3_text(original)
    assert f"uint[{width}] switch_dummy;" in source
    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(source, encoding="utf-8")
    mapped = _load_qasm_circuit(str(mapped_path))
    assert mapped.data[0].operation.target == target
    assert qasm3_text(mapped) == source

    program = split_into_qpus(original, arch)
    saved = write_distributed_program(program, tmp_path / "qpus")
    (record,) = json.loads(saved["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(saved[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(merged) == source

    modified = deepcopy(record["control"])
    modified["target"]["value"] = value ^ 1
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            mapped, local, [replace(manifest, control=modified)], arch
        )


def test_qasm_loader_preserves_a_legacy_unsigned_switch_literal(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    path = tmp_path / "legacy-switch.qasm"
    path.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
        "int switch_dummy;\nqubit[1] q;\nswitch_dummy = 2;\n"
        "switch (switch_dummy) { case 2 { x q[0]; } case 255 { h q[0]; } }\n",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(str(path))
    (instruction,) = loaded.data
    assert instruction.operation.target == expr.Value(2, types.Uint(31))
    assert [labels for labels, _ in instruction.operation.cases_specifier()] == [
        (2,),
        (255,),
    ]


def test_qasm_loader_preserves_boolean_literals_in_a_typed_loop(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr

    path = tmp_path / "literal-loop.qasm"
    path.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit q;\nint switch_dummy;\n'
        "for uint[1] offset in {0, 1} { if (offset == 0) {\n"
        "if (false) { x q; }\n"
        "switch_dummy = true;\n"
        "switch (switch_dummy) { case 1 { h q; } } } }\n",
        encoding="utf-8",
    )
    mapped = _load_qasm_circuit(str(path))
    values, index, body = _uint_loop_parts(mapped.data[-1].operation, "offset")
    assert values == (0, 1)
    condition = body.data[-1].operation
    assert condition.condition == expr.equal(index, 0)
    branch = condition.blocks[0]
    assert branch.data[0].operation.condition == expr.lift(False)
    assert branch.data[1].operation.target == expr.lift(True)


@pytest.mark.parametrize("form", ["if", "while", "switch"])
def test_persisted_qasm_bundle_preserves_bitwise_negation(
    tmp_path: Path, form: str
) -> None:
    from copy import deepcopy
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr

    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    original = QuantumCircuit(arch.n_phys, 2)
    first, second = original.clbits
    original.measure(0, first)
    original.measure(2, second)
    if form == "switch":
        with original.switch(expr.bit_not(original.cregs[0])) as case:
            with case(1):
                original.cx(0, 3)
    elif form == "while":
        with original.while_loop(expr.bit_not(first)):
            original.cx(0, 3)
            original.break_loop()
    else:
        with original.if_test(expr.bit_not(first)):
            original.cx(0, 3)

    mapped_path = tmp_path / "mapped.qasm"
    mapped_path.write_text(qasm3_text(original), encoding="utf-8")
    mapped = _load_qasm_circuit(str(mapped_path))
    program = split_into_qpus(original, arch)
    saved = write_distributed_program(program, tmp_path / "qpus")
    (record,) = json.loads(saved["remote_ops"].read_text(encoding="utf-8"))
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    local = {
        qpu: _load_qasm_circuit(str(saved[f"qpu_{qpu}"]))
        for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(mapped, local, [manifest], arch)
    assert qasm3_text(merged) == qasm3_text(mapped)

    field = "target" if form == "switch" else "condition"
    assert record["control"][field]["operator"] == "BIT_NOT"
    modified = deepcopy(record["control"])
    modified[field]["operator"] = "LOGIC_NOT"
    if form != "switch":
        equivalent = reassemble_distributed_program(
            mapped, local, [replace(manifest, control=modified)], arch
        )
        assert qasm3_text(equivalent) == qasm3_text(mapped)
        modified[field]["operand"]["index"] = 1
    with pytest.raises(ValueError, match="different classical control"):
        reassemble_distributed_program(
            mapped, local, [replace(manifest, control=modified)], arch
        )


def test_qasm_loader_checks_nested_unsigned_loop_switch_captures(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.classical import expr

    from quport._qasm_import import _supports_uint_loop_captures

    path = tmp_path / "captured-switch.qasm"
    path.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit q;\nint switch_dummy;\n'
        "for uint[1] outer in {0, 1} { for uint[1] inner in {0, 1} {\n"
        "switch_dummy = outer ^ inner;\n"
        "switch (switch_dummy) { case 0 { x q; } } } }\n",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(str(path))
    _, outer, outer_body = _uint_loop_parts(loaded.data[-1].operation, "outer")
    inner_loop = outer_body.data[-1].operation
    indices, inner, inner_body = _uint_loop_parts(inner_loop, "inner")
    assert indices == (0, 1)
    if not _supports_uint_loop_captures():
        assert isinstance(inner_loop.params[1], Parameter)
        assert not tuple(inner_body.iter_input_vars())
    assert inner_body.data[-1].operation.target == expr.bit_xor(outer, inner)


@pytest.mark.parametrize(
    "change", ["extra-use", "intervening-gate", "late-declaration", "fixed-width"]
)
def test_qasm_loader_does_not_fold_an_unproven_switch_temporary(
    tmp_path: Path, change: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    declaration = "int switch_dummy;"
    switch = "switch (switch_dummy) { case 0 { x q[0]; } }"
    program = f"{declaration}\nswitch_dummy = c;\n{switch}\n"
    if change == "extra-use":
        program += "if (switch_dummy == 0) { h q[0]; }\n"
    elif change == "intervening-gate":
        program = program.replace(switch, "h q[0];\n" + switch)
    elif change == "late-declaration":
        program = program.removeprefix(declaration + "\n") + declaration
    else:
        program = program.replace("int switch_dummy", "int[1] switch_dummy")
    path = tmp_path / "switch.qasm"
    path.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nbit[2] c;\nqubit[1] q;\n' + program,
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(str(path))


@pytest.mark.parametrize(
    ("declaration", "assignment", "preserved_widths"),
    [
        ("int", "uint[33](c)", None),
        ("uint[32]", "uint[33](c)", None),
        ("uint[33]", "uint[32](c)", (33, 32)),
        ("uint[32]", "uint[32](c)", None),
        ("uint[33]", "c", (33, None)),
        ("uint[5]", "uint[5](c)", (5, 5)),
        ("uint[5]", "uint[4](2)", (5, 4)),
        ("uint[5]", "uint[5](32)", None),
        ("int", "2147483648", None),
    ],
)
def test_qasm_loader_does_not_discard_an_unproven_switch_conversion(
    declaration: str, assignment: str, preserved_widths: tuple[int, int | None] | None
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport._qasm_import import load_compatible_qasm3
    from quport.distributed import qasm3_text

    source = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nbit[33] c;\nqubit q;\n'
        f"{declaration} switch_dummy;\nswitch_dummy = {assignment};\n"
        "switch (switch_dummy) { case 0 { x q; } }\n"
    )

    converted = load_compatible_qasm3(source, required_comparisons=True)
    if preserved_widths is None:
        assert converted is None
        return
    assert converted is not None
    replayed = load_compatible_qasm3(qasm3_text(converted), required_comparisons=True)
    assert replayed is not None
    destination_width, source_width = preserved_widths

    for circuit in (converted, replayed):
        (variable,) = circuit.iter_declared_vars()
        store, switch = (item.operation for item in circuit.data)
        assert variable.name == "switch_dummy" and variable.type == types.Uint(
            destination_width
        )
        assert store.name == "store" and store.lvalue == variable == switch.target
        source_operand = 2 if assignment == "uint[4](2)" else circuit.cregs[0]
        expected = (
            expr.lift(source_operand)
            if source_width is None
            else expr.cast(source_operand, types.Uint(source_width))
        )
        if expected.type != variable.type:
            expected = expr.cast(expected, variable.type)
        assert store.rvalue == expected
        ((labels, branch),) = switch.cases_specifier()
        assert labels == (0,) and branch.data[0].operation.name == "x"


def test_input_qasm_loader_round_trips_compound_unsigned_loop_conditions(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport._qasm_import import _supports_uint_loop_variables
    from quport.distributed import qasm3_text

    def if_condition(index: expr.Var, bit: object) -> expr.Expr:
        return expr.logic_and(
            expr.greater_equal(index, 1),
            expr.logic_or(expr.logic_not(expr.equal(index, 4)), expr.equal(bit, True)),
        )

    def while_condition(index: expr.Var, bit: object) -> expr.Expr:
        return expr.logic_not(expr.logic_or(expr.greater(index, 2), bit))

    path = tmp_path / "compound-unsigned.qasm"
    if _supports_uint_loop_variables():
        original = QuantumCircuit(1, 1)
        index = expr.Var.new("i", types.Uint(8))
        with original.for_loop(range(5), index):
            with original.if_test(if_condition(index, original.clbits[0])):
                original.x(0)
            with original.while_loop(while_condition(index, original.clbits[0])):
                original.h(0)
                original.break_loop()
        path.write_text(qasm3_text(original), encoding="utf-8")
    else:
        path.write_text(
            'OPENQASM 3.0; include "stdgates.inc"; qubit q; bit[1] c; '
            "for uint[8] i in [0:4] { if (i >= 1 && (!(i == 4) || c[0] == true)) { x q; } "
            "while (!(i > 2 || c[0])) { h q; break; } }",
            encoding="utf-8",
        )

    loaded = _load_qasm_circuit(str(path))
    values, bound, body = _uint_loop_parts(loaded.data[-1].operation, "i")
    assert values == range(5)
    assert bound.type == types.Uint(8)
    assert body.data[-2].operation.condition == if_condition(bound, loaded.clbits[0])
    assert body.data[-1].operation.condition == while_condition(bound, loaded.clbits[0])
    assert body.data[-1].operation.blocks[0].data[1].operation.name == "break_loop"


@pytest.mark.parametrize(
    "form",
    [
        "widen",
        "narrow",
        "truth",
        "negation",
        "bool",
        "bool-and",
        "bool-equal",
        "bool-equal-bit",
        "bool-wrap",
    ],
)
def test_input_qasm_loader_round_trips_unsigned_loop_casts_and_truth_tests(
    tmp_path: Path, form: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr, types

    from quport._qasm_import import _supports_uint_loop_variables
    from quport.distributed import qasm3_text

    def condition(index: expr.Var, circuit: QuantumCircuit) -> expr.Expr:
        if form == "widen":
            return expr.less(expr.cast(index, types.Uint(9)), 256)
        if form == "narrow":
            return expr.greater(6, expr.cast(index, types.Uint(3)))
        if form == "truth":
            return expr.Cast(index, types.Bool(), implicit=True)
        if form == "bool":
            return expr.cast(index, types.Bool())
        if form == "bool-and":
            return expr.logic_and(expr.cast(index, types.Bool()), True)
        if form == "bool-equal":
            return expr.equal(expr.cast(index, types.Bool()), True)
        if form == "bool-equal-bit":
            return expr.equal(expr.cast(index, types.Bool()), circuit.clbits[0])
        if form == "bool-wrap":
            return expr.cast(expr.less(index, 2), types.Bool())
        return expr.logic_not(index)

    path = tmp_path / "unsigned-cast.qasm"
    if _supports_uint_loop_variables():
        original = QuantumCircuit(1, 1)
        index = expr.Var.new("i", types.Uint(8))
        with original.for_loop(range(13), index):
            with original.if_test(condition(index, original)):
                original.x(0)
        path.write_text(qasm3_text(original), encoding="utf-8")
    else:
        predicate = {
            "widen": "uint[9](i) < 256",
            "narrow": "6 > uint[3](i)",
            "truth": "i",
            "negation": "!i",
            "bool": "bool(i)",
            "bool-and": "bool(i) && true",
            "bool-equal": "bool(i) == true",
            "bool-equal-bit": "bool(i) == c[0]",
            "bool-wrap": "bool(i < 2)",
        }[form]
        path.write_text(
            'OPENQASM 3.0; include "stdgates.inc"; qubit q; bit[1] c; '
            f"for uint[8] i in [0:12] {{ if ({predicate}) {{ x q; }} }}",
            encoding="utf-8",
        )

    loaded = _load_qasm_circuit(str(path))
    values, bound, body = _uint_loop_parts(loaded.data[-1].operation, "i")
    assert values == range(13)
    assert bound.type == types.Uint(8)
    assert body.data[-1].operation.condition == condition(bound, loaded)


def test_input_qasm_loader_keeps_legacy_condition_for_shadowed_loop_index(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr

    path = tmp_path / "shadowed-index.qasm"
    path.write_text(
        """OPENQASM 3.0;
include "stdgates.inc";
qubit[1] q;
bit[2] c;
for uint[8] i in [0:2] {
  if (i <= 1 && c[0]) { h q[0]; }
  if (c[0]) {
    let i = c[0:1];
    if (i == 1) { x q[0]; }
  }
}
""",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(str(path))
    _, index, body = _uint_loop_parts(circuit.data[-1].operation, "i")
    assert body.data[-2].operation.condition == expr.logic_and(
        expr.less_equal(index, 1), circuit.clbits[0]
    )
    alias_test = body.data[-1].operation.blocks[0].data[0].operation
    register, value = alias_test.condition
    assert list(register) == circuit.clbits
    assert value == 1


@pytest.mark.parametrize("scope", ["if", "while", "box", "switch"])
def test_qasm_loader_keeps_loop_angles_outside_a_shadowing_alias(
    tmp_path: Path, scope: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter
    from qiskit.circuit.classical import expr

    shadow = "let i = c[0:1]; if (i != 1) { cx q[0], q[3]; }"
    block = {
        "if": f"if (c[0]) {{ {shadow} }} else {{ rx(i) q[0]; }}",
        "while": f"while (c[0]) {{ {shadow} break; }}",
        "box": f"box {{ {shadow} }}",
        "switch": (
            "switch_dummy = c[0]; switch (switch_dummy) { "
            f"case 0 {{ {shadow} }} default {{ rx(i) q[0]; }} }}"
        ),
    }[scope]
    declarations = "int switch_dummy;\n" if scope == "switch" else ""
    path = tmp_path / "shadowed-angle.qasm"
    path.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\nbit[3] c;\n'
        f"{declarations}for uint[8] i in [0:2] {{ {block} rz(i) q[0]; }}\n",
        encoding="utf-8",
    )

    circuit = _load_qasm_circuit(path)
    indices, loop_index, body = circuit.data[0].operation.params
    assert indices == range(3)
    assert isinstance(loop_index, Parameter)
    scoped, rotation = body.data
    assert rotation.operation.name == "rz"
    assert rotation.operation.params == [loop_index]
    branch = scoped.operation.blocks[0].data[0].operation
    comparison = branch.condition
    assert isinstance(comparison, expr.Binary)
    alias = comparison.left.var
    assert list(alias) == circuit.clbits[:2]
    assert comparison == expr.not_equal(alias, 1)
    if scope in ("if", "switch"):
        (sibling,) = scoped.operation.blocks[1].data
        assert sibling.operation.name == "rx"
        assert sibling.operation.params == [loop_index]


@pytest.mark.parametrize("form", ["if", "switch", "indexed", "signed-indexed"])
@pytest.mark.parametrize(
    ("selection", "indices"),
    [
        ("c[-2:-1]", (2, 3)),
        ("c[3:-1:0]", (3, 2, 1, 0)),
        ("c[3:-2:0]", (3, 1)),
        ("c[-2:-1] ++ c[0:0]", (2, 3, 0)),
    ],
)
def test_qasm_loader_keeps_inclusive_classical_alias_endpoints(
    tmp_path: Path, form: str, selection: str, indices: tuple[int, ...]
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit.classical import expr

    from quport.distributed import qasm3_text

    statement = {
        "if": "if (view == 1) { x q; }",
        "switch": "switch (view) { case 1 { x q; } }",
        "indexed": "if (view[-2:-1][-1]) { x q; }",
        "signed-indexed": f"if (int[{len(indices)}](view)[-1]) {{ x q; }}",
    }[form]
    path = tmp_path / "relative-alias.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; bit[4] c; qubit q; '
        f"let view = {selection}; {statement}",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(path)
    exported = qasm3_text(circuit)
    path.write_text(exported, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    for current in (circuit, reloaded):
        base, view = current.cregs
        assert list(view) == [base[index] for index in indices]
        operation = current.data[0].operation
        if form == "if":
            assert operation.condition == (view, 1)
        elif form == "switch":
            assert operation.target == view
        else:
            bit = base[indices[-1]]
            assert operation.condition in (expr.lift(bit), (bit, True))
    assert qasm3_text(reloaded) == exported


def test_qasm_loader_resolves_descending_qubit_alias_uses(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    from quport.distributed import qasm3_text

    path = tmp_path / "relative-qubit-alias.qasm"
    source = (
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; '
        "let view = q[3:-2:0]; cx view[0], view[1];"
    )
    path.write_text(source, encoding="utf-8")
    circuit = _load_qasm_circuit(path)
    (base,) = circuit.qregs
    assert circuit.data[0].qubits == (base[3], base[1])
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    (base,) = reloaded.qregs
    assert reloaded.data[0].qubits == (base[3], base[1])

    path.write_text(source.replace("view[1]", "view[2]"), encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="index out of range") as error:
        _load_qasm_circuit(path)
    assert isinstance(error.value.__cause__, IndexError)


@pytest.mark.parametrize(
    ("declaration", "operand", "local", "wire"),
    [
        ("qubit[2] data;", "data[1]", "data", 1),
        ("qubit data;", "data", "_qubit0", 0),
    ],
)
def test_qasm_export_preserves_quantum_wires_before_a_local_declaration(
    tmp_path: Path, declaration: str, operand: str, local: str, wire: int
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from quport.distributed import qasm3_text

    path = tmp_path / "shadowed_wire.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; '
        f"{declaration} bit flag; if (flag) {{ x {operand}; uint[2] {local} = 1; }}",
        encoding="utf-8",
    )

    source = qasm3_text(_load_qasm_circuit(path))
    path.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)

    (branch,) = reloaded.data
    (body,) = branch.operation.blocks
    gate, store = body.data
    assert gate.operation.name == "x"
    assert branch.qubits[body.find_bit(gate.qubits[0]).index] == reloaded.qubits[wire]
    assert store.operation.lvalue.standalone and store.operation.rvalue.value == 1
    assert qasm3_text(reloaded) == source


def test_qasm_export_preserves_gate_inputs_before_a_local_declaration(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from quport.distributed import qasm3_text

    path = tmp_path / "shadowed_input.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; input float[64] angle_input; '
        "qubit data; bit flag; if (flag) { rz(angle_input) data; "
        "uint[2] angle_input = 1; }",
        encoding="utf-8",
    )

    source = qasm3_text(_load_qasm_circuit(path))
    path.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)

    (angle,) = reloaded.parameters
    (branch,) = reloaded.data
    (body,) = branch.operation.blocks
    gate, store = body.data
    assert angle.name == "angle_input"
    assert gate.operation.name == "rz" and gate.operation.params == [angle]
    assert store.operation.lvalue.standalone and store.operation.rvalue.value == 1
    assert qasm3_text(reloaded) == source


def test_compile_dist_publishes_overlapping_classical_aliases(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    input_path = tmp_path / "classical-aliases.qasm"
    input_path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; '
        "bit spare; bit[3] flags; let selected = flags[{2}]; "
        "let view = flags[{2, 0}]; selected[0] = measure q[1]; "
        "if (view == 1) { cx q[0], q[2]; x q[3]; }",
        encoding="utf-8",
    )
    config = tmp_path / "cfg.json"
    config.write_text(
        json.dumps(
            {
                "n_qpus": 2,
                "compute_qubits_per_qpu": 1,
                "comm_qubits_per_qpu": 1,
                "optimization_level": 0,
            }
        ),
        encoding="utf-8",
    )
    bundle = tmp_path / "bundle"
    _run(
        [
            "compile-dist",
            "--input-qasm",
            str(input_path),
            "--config",
            str(config),
            "--strategy",
            "balanced",
            "--out-dir",
            str(bundle),
        ]
    )

    (record,) = json.loads((bundle / "remote_ops.json").read_text(encoding="utf-8"))
    assert record["name"] == "if_else"
    assert record["control"]["classical_accesses"] == [1, 3]
    measured = []
    for qpu in (0, 1):
        circuit = _load_qasm_circuit(bundle / f"qpu_{qpu}_routed.qasm")
        assert circuit.num_clbits == 4
        assert [register.name for register in circuit.cregs] == [
            "flags",
            "selected",
            "view",
        ]
        assert [
            [circuit.find_bit(bit).index for bit in register]
            for register in circuit.cregs
        ] == [[1, 2, 3], [3], [3, 1]]
        measured.extend(
            circuit.find_bit(item.clbits[0]).index
            for item in circuit.data
            if item.operation.name == "measure"
        )
    assert measured == [3]


@pytest.mark.parametrize(
    ("declaration", "selection", "control", "index", "lowered"),
    [
        ("bit c;", "c", "if", 0, "if (_bit0)"),
        ("bit[4] c;", "c[3:-1:0][1]", "switch", 2, "switch_dummy = c[2];"),
        ("bit[4] c;", "c[int[4](-2):int[4](-1)][0]", "if", 2, "if (c[2])"),
        ("bit[4] c;", "c[int[2](-1)]", "if", 3, "if (c[3])"),
        ("bit[4] c;", "c[uint[2](1)]", "if", 1, "if (c[1])"),
    ],
)
def test_persisted_qasm_resolves_scalar_classical_aliases(
    tmp_path: Path,
    declaration: str,
    selection: str,
    control: str,
    index: int,
    lowered: str,
) -> None:
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    statement = (
        "switch (observed) { case 1 { cx q[0], q[3]; } }"
        if control == "switch"
        else "if (observed) { cx q[0], q[3]; }"
    )
    path = tmp_path / "scalar-alias.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; '
        f"{declaration} let selected = {selection}; let observed = selected; "
        f"observed = measure q[1]; {statement}",
        encoding="utf-8",
    )
    mapped = _load_qasm_circuit(path)
    assert mapped.data[0].clbits == (mapped.clbits[index],)
    source = qasm3_text(mapped)
    assert lowered in source

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"]["classical_accesses"] == [index]
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    path.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(reloaded) == qasm3_text(merged) == source


def test_qasm_loader_preserves_the_loop_binding_outside_a_scalar_alias(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.circuit import Parameter

    path = tmp_path / "scalar-alias-shadow.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[2] c; '
        "for uint[8] i in [0:2] { if (c[0]) { let i = c[1]; if (i) { x q; } } "
        "else { rz(i) q; } rx(i) q; }",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(path)
    _, loop_index, body = circuit.data[0].operation.params
    assert isinstance(loop_index, Parameter)
    branch, sibling = body.data[0].operation.blocks
    assert branch.data[0].operation.condition == (circuit.clbits[1], True)
    assert sibling.data[0].operation.params == [loop_index]
    assert body.data[1].operation.params == [loop_index]


@pytest.mark.parametrize("selection", ["c[4]", "c[0:4][0]", "c[uint[2](c[0])]"])
def test_qasm_loader_rejects_unproven_scalar_alias_indices(
    tmp_path: Path, selection: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    path = tmp_path / "invalid-scalar-alias.qasm"
    path.write_text(
        f"OPENQASM 3.1; qubit q; bit[4] c; let selected = {selection}; "
        "selected = measure q;",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("target", "operand", "bits"),
    [
        ("2:-1:0", "2:-1:0", ((2, 2), (1, 1), (0, 0))),
        ("0:2", "2 /* ] */ : -1 : 0", ((2, 0), (1, 1), (0, 2))),
        ("-2:-1", "-2:-1", ((1, 1), (2, 2))),
        ("-2:-1", "0:1", ((0, 1), (1, 2))),
        ("1:2", "0:1", ((0, 1), (1, 2))),
        ("2:1", "2:1", ()),
        ("int[2](-1)", "1", ((1, 2),)),
    ],
    ids=["reverse", "mixed", "relative", "relative-target", "forward", "empty", "cast"],
)
def test_qasm_loader_preserves_direct_measurement_ranges(
    tmp_path: Path, target: str, operand: str, bits: tuple[tuple[int, int], ...]
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from quport.distributed import qasm3_text

    path = tmp_path / "direct-range.qasm"
    path.write_text(
        f"OPENQASM 3.1; qubit[3] q; bit[3] c; c[{target}] = measure q[{operand}];",
        encoding="utf-8",
    )
    expected = QuantumCircuit(3, 3)
    for qubit, clbit in bits:
        expected.measure(qubit, clbit)

    loaded = _load_qasm_circuit(path)
    assert list(loaded.data) == list(expected.data)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    assert list(_load_qasm_circuit(path).data) == list(expected.data)


@pytest.mark.parametrize(
    ("measurement", "predicate", "pairs"),
    [
        ("c[int[2](-1)] = measure q[1];", "c[3]", [(1, 3)]),
        ("c[2] = measure q[1];", "int[1](c[2]) < 0", [(1, 2)]),
        ("measure q[1] -> c[uint[2](2)];", "c[2]", [(1, 2)]),
        ("c[3:-1:0][uint[2](1)] = measure q[1];", "c[2]", [(1, 2)]),
        (
            "c[int[4](-2):int[4](-1)] = measure q[0:1];",
            "c[int[4](-2):int[4](-1)] == 1",
            [(0, 2), (1, 3)],
        ),
        (
            "c[{int[4](-2),uint[2](1)}] = measure q[0:1];",
            "c[{int[4](-2),uint[2](1)}] != 1",
            [(0, 2), (1, 1)],
        ),
    ],
)
def test_persisted_qasm_keeps_typed_measurement_and_predicate_indices(
    tmp_path: Path, measurement: str, predicate: str, pairs: list[tuple[int, int]]
) -> None:
    from dataclasses import replace

    pytest.importorskip("qiskit_qasm3_import")
    from quport.architecture import MultiQPUArchitecture
    from quport.config import MultiQPUConfig
    from quport.distributed import (
        qasm3_text,
        reassemble_distributed_program,
        split_into_qpus,
        write_distributed_program,
    )

    path = tmp_path / "typed-measurement.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; bit[4] c; '
        f"{measurement} if ({predicate}) {{ cx q[0], q[3]; }}",
        encoding="utf-8",
    )
    mapped = _load_qasm_circuit(path)
    assert [
        (mapped.find_bit(item.qubits[0]).index, mapped.find_bit(item.clbits[0]).index)
        for item in mapped.data
        if item.operation.name == "measure"
    ] == pairs

    arch = MultiQPUArchitecture(
        MultiQPUConfig(n_qpus=2, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)
    )
    program = split_into_qpus(mapped, arch)
    files = write_distributed_program(program, tmp_path / "bundle")
    (record,) = json.loads(files["remote_ops"].read_text(encoding="utf-8"))
    assert record["control"]["classical_accesses"] == sorted(bit for _, bit in pairs)
    manifest = replace(
        program.remote_ops[0], params=tuple(record["params"]), control=record["control"]
    )
    source = qasm3_text(mapped)
    path.write_text(source, encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    local = {
        qpu: _load_qasm_circuit(files[f"qpu_{qpu}"]) for qpu in program.local_circuits
    }
    merged = reassemble_distributed_program(reloaded, local, [manifest], arch)
    assert qasm3_text(reloaded) == qasm3_text(merged) == source


@pytest.mark.parametrize(
    ("target", "operand"),
    [
        ("int[2](3)", "0"),
        ("uint[4](5)", "0"),
        ("int[4](-5):int[4](-1)", "0:3"),
        ("uint[2](c[0])", "0"),
        ("uint[3](0) - uint[3](1)", "0"),
    ],
)
def test_qasm_loader_rejects_unproven_typed_measurement_targets(
    tmp_path: Path, target: str, operand: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")

    path = tmp_path / "invalid-typed-measurement.qasm"
    path.write_text(
        f"OPENQASM 3.1; qubit[4] q; bit[4] c; c[{target}] = measure q[{operand}];",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("operation", "operand", "indices"),
    [
        ("x", "2:-1:0", (2, 1, 0)),
        ("x", "-2:-1", (1, 2)),
        ("x", "0:1", (0, 1)),
        ("reset", "2:-1:0", (2, 1, 0)),
        ("reset", "-2:-1", (1, 2)),
        ("barrier", "2:-1:0", (2, 1, 0)),
    ],
)
def test_qasm_loader_preserves_direct_quantum_operand_ranges(
    tmp_path: Path, operation: str, operand: str, indices: tuple[int, ...]
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from quport.distributed import qasm3_text

    path = tmp_path / "direct-range.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[3] q; '
        f"{operation} q[{operand}];",
        encoding="utf-8",
    )
    expected = QuantumCircuit(3)
    getattr(expected, operation)(list(indices))

    loaded = _load_qasm_circuit(path)
    assert list(loaded.data) == list(expected.data)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    assert list(_load_qasm_circuit(path).data) == list(expected.data)


def test_qasm_loader_rejects_mismatched_direct_measurement_ranges(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "direct-range.qasm"
    path.write_text(
        "OPENQASM 3.1; qubit[3] q; bit[3] c; c[0:1] = measure q[2:-1:0];",
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="register size error"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("prefix", "value", "diagnostic"),
    [
        ("int[8] unrelated;", 1, "declarations of type 'int' are not supported"),
        ("", 256, "conditions must be"),
    ],
)
def test_unsigned_loop_fallback_preserves_other_import_errors(
    tmp_path: Path, prefix: str, value: int, diagnostic: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    path = tmp_path / "unsupported.qasm"
    path.write_text(
        f"""OPENQASM 3.0;
include "stdgates.inc";
qubit[1] q;
{prefix}
for uint[8] i in [0:1] {{ if (i == {value}) {{ x q[0]; }} }}
""",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match=diagnostic):
        _load_qasm_circuit(str(path))


def test_input_qasm_loader_reports_unreadable_file() -> None:
    with pytest.raises(typer.BadParameter, match="Unable to read --input-qasm"):
        _load_or_random_circuit(
            input_qasm="/definitely/missing/input.qasm",
            n_logical=None,
            depth=0,
            seed=0,
        )


def test_map_accepts_input_qasm_without_n_logical(tmp_path: Path) -> None:
    runner = CliRunner()
    config_path = tmp_path / "config.json"
    input_path = tmp_path / "input.qasm"
    output_path = tmp_path / "mapped.qasm"
    _write_small_config(config_path)
    _write_qasm(input_path)

    result = runner.invoke(
        app,
        [
            "map",
            "--input-qasm",
            str(input_path),
            "--config",
            str(config_path),
            "--strategy",
            "balanced",
            "--out",
            str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert output_path.exists()
    assert "SWAPs" in result.output


def test_compile_dist_accepts_input_qasm_without_n_logical(tmp_path: Path) -> None:
    runner = CliRunner()
    config_path = tmp_path / "config.json"
    input_path = tmp_path / "input.qasm"
    out_dir = tmp_path / "compile"
    _write_small_config(config_path)
    _write_qasm(input_path)

    result = runner.invoke(
        app,
        [
            "compile-dist",
            "--input-qasm",
            str(input_path),
            "--config",
            str(config_path),
            "--strategy",
            "balanced",
            "--out-dir",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (out_dir / "remote_ops.json").exists()
    schedule_path = out_dir / "schedule.json"
    assert schedule_path.exists()
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    assert set(schedule) == {
        "makespan",
        "layers",
        "remote_ops",
        "remote_rounds",
        "peak_link_util",
        "peak_qpu_ports_used",
    }
    trace_path = out_dir / "schedule_trace.json"
    assert trace_path.exists()
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace["summary"] == schedule
    assert all(
        "start_time" in layer and "end_time" in layer for layer in trace["layers"]
    )
    assert all(
        "start_time" in round_ and "end_time" in round_
        for layer in trace["layers"]
        for round_ in layer["remote_rounds"]
    )


def test_circuit_commands_require_n_logical_without_input_qasm() -> None:
    runner = CliRunner()

    result = runner.invoke(app, ["map", "--depth", "0"])

    assert result.exit_code != 0
    assert "--n-logical is required" in result.output


def test_topology_info_command_outputs_metrics() -> None:
    runner = CliRunner()

    result = runner.invoke(app, ["topology-info"])

    assert result.exit_code == 0
    assert "Inter-QPU Topology Metrics" in result.stdout
    assert "average_shortest_path" in result.stdout


def _run(args: list[str]) -> "object":
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, f"{args} failed: {result.output}\n{result.exception}"
    return result


def test_gen_config_writes_a_loadable_config(tmp_path: Path) -> None:
    from quport.config import MultiQPUConfig, load_config

    out = tmp_path / "cfg.json"
    _run(["gen-config", "--out", str(out)])

    assert load_config(str(out)) == MultiQPUConfig()


def test_gen_config_updates_a_writable_file_without_adjacent_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    from quport.config import MultiQPUConfig, load_config

    out = tmp_path / "config.json"
    _write_small_config(out)
    before = out.stat()
    make_temp = tempfile.TemporaryDirectory

    def deny_adjacent_staging(*args: object, **kwargs: object) -> object:
        if kwargs.get("dir") == tmp_path:
            raise PermissionError("cannot create entries in the output directory")
        return make_temp(*args, **kwargs)

    monkeypatch.setattr(
        "quport._artifacts.tempfile.TemporaryDirectory", deny_adjacent_staging
    )

    _run(["gen-config", "--out", str(out)])

    assert os.path.samestat(before, out.stat())
    assert load_config(out) == MultiQPUConfig()
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX sticky directories")
@pytest.mark.parametrize("replaced", [False, True], ids=["same-file", "changed-file"])
def test_gen_config_falls_back_when_sticky_directory_blocks_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replaced: bool
) -> None:
    from quport.config import MultiQPUConfig, load_config

    directory = tmp_path / "sticky"
    directory.mkdir()
    directory.chmod(0o1777)
    out = directory / "config.json"
    _write_small_config(out)
    original = out.read_bytes()
    before = out.stat()
    previous = directory / "previous.json"
    user = max(directory.stat().st_uid, before.st_uid) + 1

    def deny_replace(source: Path, target: Path) -> Path:
        assert target == out
        if replaced:
            target.rename(previous)
            target.write_bytes(b"second writer's output")
        raise PermissionError("sticky directory blocks replacement")

    monkeypatch.setattr(os, "geteuid", lambda: user)
    monkeypatch.setattr(Path, "replace", deny_replace)
    result = CliRunner().invoke(app, ["gen-config", "--out", str(out)])

    if replaced:
        assert result.exit_code == 1, result.output
        assert "output file changed" in result.output
        assert previous.read_bytes() == original
        assert out.read_bytes() == b"second writer's output"
    else:
        assert result.exit_code == 0, result.output
        assert os.path.samestat(before, out.stat())
        assert load_config(out) == MultiQPUConfig()
        assert list(directory.iterdir()) == [out]


@pytest.mark.parametrize("change", ["created", "replaced", "linked"])
def test_staged_output_preserves_a_destination_changed_during_rendering(
    tmp_path: Path, change: str
) -> None:
    from quport._artifacts import stage_output

    path = tmp_path / "result.txt"
    if change != "created":
        path.write_text("previous", encoding="utf-8")
    alias = tmp_path / "alias.txt"

    with pytest.raises(OSError, match="output file changed"):
        with stage_output(path) as staged:
            staged.write_text("prepared output", encoding="utf-8")
            if change == "linked":
                alias.hardlink_to(path)
            else:
                if change == "replaced":
                    path.rename(alias)
                path.write_text("other writer", encoding="utf-8")

    expected = "previous" if change == "linked" else "other writer"
    assert path.read_text(encoding="utf-8") == expected
    assert not list(tmp_path.glob(".quport-file-*"))

    with stage_output(path) as staged:
        staged.write_text("retried output", encoding="utf-8")
    assert path.read_text(encoding="utf-8") == "retried output"
    if change == "linked":
        assert path.samefile(alias)


@pytest.mark.parametrize("linked", [False, True], ids=["regular", "hardlink"])
@pytest.mark.parametrize("render_fails", [False, True], ids=["publish", "render-error"])
def test_staged_output_does_not_use_or_remove_a_replacement_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: bool, render_fails: bool
) -> None:
    import tempfile

    from quport._artifacts import stage_output

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    path = tmp_path / "result.txt"
    path.write_bytes(b"previous")
    if linked:
        try:
            (tmp_path / "alias.txt").hardlink_to(path)
        except OSError as exc:
            pytest.skip(f"this filesystem does not support hard links: {exc}")
    moved = tmp_path / "moved"
    message = "rendering failed" if render_fails else "output staging directory changed"

    with pytest.raises(OSError, match=message):
        with stage_output(path, stage_linked_files=True) as staged:
            staged.write_bytes(b"prepared")
            staged.parent.rename(moved)
            staged.parent.mkdir()
            staged.write_bytes(b"other writer")
            if render_fails:
                raise OSError("rendering failed")

    assert path.read_bytes() == b"previous"
    assert staged.read_bytes() == b"other writer"
    assert (moved / staged.name).read_bytes() == b"prepared"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX change times")
@pytest.mark.parametrize("link_kind", ["regular", "symlink", "hardlink"])
def test_bench_preserves_a_timestamped_csv_edit_during_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_kind: str
) -> None:
    from csv import DictWriter

    output = tmp_path / "benchmark.csv"
    previous = output if link_kind == "regular" else tmp_path / "previous.csv"
    previous.write_bytes(b"previous CSV\n")
    if link_kind == "symlink":
        output.symlink_to(previous.name)
    elif link_kind == "hardlink":
        output.hardlink_to(previous)
    before = previous.stat()
    writerows = DictWriter.writerows

    def edit_previous(self: DictWriter, rows: object) -> None:
        writerows(self, rows)
        previous.write_bytes(b"adjusted CSV\n")
        os.utime(previous, ns=(before.st_atime_ns, before.st_mtime_ns))

    monkeypatch.setattr(DictWriter, "writerows", edit_previous)
    failed = CliRunner().invoke(
        app, ["bench", "--n-logical", "0", "--trials", "0", "--out", str(output)]
    )

    assert failed.exit_code == 1, failed.output
    assert "output file changed" in " ".join(failed.output.split())
    assert output.samefile(previous)
    assert previous.read_bytes() == b"adjusted CSV\n"
    assert previous.stat().st_mtime_ns == before.st_mtime_ns
    assert not list(tmp_path.glob(".quport-*"))


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink", "dangling-symlink"])
def test_bench_preserves_a_linked_csv_when_rendering_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_kind: str
) -> None:
    from csv import DictWriter

    previous = tmp_path / "previous.csv"
    dangling = link_kind == "dangling-symlink"
    if not dangling:
        previous.write_bytes(b"previous CSV\n")
    output = tmp_path / "benchmark.csv"
    try:
        if link_kind == "hardlink":
            output.hardlink_to(previous)
        else:
            output.symlink_to(previous.name)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support {link_kind}: {exc}")

    def fail_after_header(self: DictWriter, rows: object) -> None:
        raise OSError("CSV render failed")

    args = ["bench", "--n-logical", "0", "--trials", "0", "--out", str(output)]
    with monkeypatch.context() as patches:
        patches.setattr(DictWriter, "writerows", fail_after_header)
        failed = CliRunner().invoke(app, args)

    assert failed.exit_code == 1, failed.output
    assert "CSV render failed" in failed.output
    if dangling:
        assert output.is_symlink()
        assert not previous.exists()
    else:
        assert output.samefile(previous)
        assert previous.read_bytes() == b"previous CSV\n"

    _run(args)
    assert output.samefile(previous)
    assert previous.read_text(encoding="utf-8").startswith("trial,seed,")


@pytest.mark.parametrize(
    "write_kind",
    [
        "symlink",
        "hardlink",
        pytest.param(
            "sticky",
            marks=pytest.mark.skipif(os.name != "posix", reason="POSIX sticky bit"),
        ),
    ],
)
def test_bench_reports_an_alias_changed_during_an_in_place_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_kind: str
) -> None:
    import shutil

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    directory = tmp_path / "current"
    name = "benchmark.csv"
    destination = first / name
    previous = destination if write_kind == "sticky" else tmp_path / "previous.csv"
    previous.write_bytes(b"previous CSV\n")
    try:
        directory.symlink_to(first, target_is_directory=True)
        if write_kind == "symlink":
            destination.symlink_to(previous)
        elif write_kind == "hardlink":
            destination.hardlink_to(previous)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support the links: {exc}")

    unrelated = second / name
    unrelated.write_bytes(b"unrelated CSV\n")
    identity = previous.stat()
    copy = shutil.copyfileobj
    redirected = False

    if write_kind == "sticky":
        first.chmod(0o1777)
        user = max(first.stat().st_uid, identity.st_uid) + 1

        def deny_replace(source: Path, target: Path) -> Path:
            assert target == destination
            raise PermissionError("sticky directory blocks replacement")

        monkeypatch.setattr(os, "geteuid", lambda: user)
        monkeypatch.setattr(Path, "replace", deny_replace)

    def retarget_after_copy(source, target, length=0):
        nonlocal redirected
        copy(source, target, length)
        if not redirected and os.path.samestat(identity, os.fstat(target.fileno())):
            directory.unlink()
            directory.symlink_to(second, target_is_directory=True)
            redirected = True

    monkeypatch.setattr(shutil, "copyfileobj", retarget_after_copy)
    output = directory / name
    result = CliRunner().invoke(
        app, ["bench", "--n-logical", "0", "--trials", "0", "--out", str(output)]
    )

    assert result.exit_code == 1, result.output
    assert "output file changed while writing it" in result.output
    assert redirected and output.samefile(unrelated)
    assert unrelated.read_bytes() == b"unrelated CSV\n"
    assert destination.samefile(previous)
    assert os.path.samestat(identity, destination.stat())
    assert previous.read_bytes() == b"previous CSV\n"


def test_bench_refuses_a_dangling_symlink_retargeted_during_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from csv import DictWriter

    previous = tmp_path / "previous.csv"
    new = tmp_path / "new.csv"
    intermediate = tmp_path / "intermediate.csv"
    output = tmp_path / "benchmark.csv"
    try:
        intermediate.symlink_to(previous.name)
        output.symlink_to(intermediate.name)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support symlinks: {exc}")

    def redirect_after_header(self: DictWriter, rows: object) -> None:
        intermediate.unlink()
        intermediate.symlink_to(new.name)

    monkeypatch.setattr(DictWriter, "writerows", redirect_after_header)
    result = CliRunner().invoke(
        app, ["bench", "--n-logical", "0", "--trials", "0", "--out", str(output)]
    )

    assert result.exit_code == 1, result.output
    assert "output file changed while preparing it" in result.output
    assert output.resolve() == new
    assert not previous.exists()
    assert not new.exists()


@pytest.mark.parametrize("when", ["render", "backup"])
def test_bench_reports_an_output_link_cycle_during_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    import shutil
    from csv import DictWriter

    previous = tmp_path / "previous.csv"
    previous.write_bytes(b"previous CSV\n")
    intermediate = tmp_path / "intermediate.csv"
    output = tmp_path / "benchmark.csv"
    try:
        intermediate.symlink_to(previous.name)
        output.symlink_to(intermediate.name)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support symlinks: {exc}")

    redirected = False

    def redirect_to_cycle() -> None:
        nonlocal redirected
        intermediate.unlink()
        intermediate.symlink_to(intermediate.name)
        redirected = True

    if when == "render":
        writerows = DictWriter.writerows

        def redirect_after_render(self: DictWriter, rows):
            result = writerows(self, rows)
            redirect_to_cycle()
            return result

        monkeypatch.setattr(DictWriter, "writerows", redirect_after_render)
    else:
        copy = shutil.copyfileobj
        identity = previous.stat()

        def redirect_after_backup(source, target, length=0):
            result = copy(source, target, length)
            if not redirected and os.path.samestat(identity, os.fstat(source.fileno())):
                redirect_to_cycle()
            return result

        monkeypatch.setattr(shutil, "copyfileobj", redirect_after_backup)

    result = CliRunner().invoke(
        app, ["bench", "--n-logical", "0", "--trials", "0", "--out", str(output)]
    )

    assert redirected
    assert isinstance(result.exception, SystemExit), (result.exception, result.output)
    assert result.exit_code == 1, result.output
    assert "Error:" in result.output
    assert previous.read_bytes() == b"previous CSV\n"
    assert set(tmp_path.iterdir()) == {previous, intermediate, output}


@pytest.mark.parametrize("initial_kind", ["absent", "regular", "dangling-symlink"])
def test_bench_reports_an_alias_retargeted_during_atomic_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, initial_kind: str
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    directory = tmp_path / "current"
    name = "benchmark.csv"
    entry = first / name
    target = first / "new.csv" if initial_kind == "dangling-symlink" else entry
    try:
        directory.symlink_to(first, target_is_directory=True)
        if initial_kind == "dangling-symlink":
            entry.symlink_to(target.name)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support the links: {exc}")

    unrelated = second / name
    if initial_kind == "regular":
        target.write_bytes(b"previous CSV\n")
    unrelated.write_bytes(b"unrelated CSV\n")
    original_replace = Path.replace

    def redirect_before_replace(source: Path, destination: Path) -> Path:
        if destination == target:
            directory.unlink()
            directory.symlink_to(second, target_is_directory=True)
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", redirect_before_replace)
    output = directory / name
    result = CliRunner().invoke(
        app, ["bench", "--n-logical", "0", "--trials", "0", "--out", str(output)]
    )

    assert result.exit_code == 1, result.output
    object_name = "file" if initial_kind == "dangling-symlink" else "directory"
    assert f"output {object_name} changed" in result.output
    assert output.samefile(unrelated)
    assert unrelated.read_bytes() == b"unrelated CSV\n"
    assert target.read_text(encoding="utf-8").startswith("trial,seed,")
    assert set(first.iterdir()) == {entry, target}


def test_written_paths_are_reported_on_a_single_line(tmp_path: Path) -> None:
    """Rich wraps at 80 columns when stdout is not a terminal, which used to
    split long output paths across lines and break copy/paste.

    Deep temporary directories cross that width on macOS and Windows CI but not
    on Linux, so build a path that is long on every platform instead of
    trusting `tmp_path` to be long enough.
    """
    nested = tmp_path / ("long_output_directory_" * 3)
    nested.mkdir()
    out = nested / "cfg.json"
    assert len(str(out)) > 80  # guards the premise, not the behaviour

    result = _run(["gen-config", "--out", str(out)])

    assert f"Wrote config to {out}" in result.output  # type: ignore[attr-defined]


def test_bench_writes_one_csv_row_per_trial_and_strategy(tmp_path: Path) -> None:
    import csv

    config = tmp_path / "cfg.json"
    _write_small_config(config)
    out = tmp_path / "results.csv"

    _run(
        [
            "bench",
            "--n-logical",
            "4",
            "--depth",
            "2",
            "--trials",
            "2",
            "--strategies",
            "balanced,cluster",
            "--config",
            str(config),
            "--out",
            str(out),
        ]
    )

    with out.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert {row["strategy"] for row in rows} == {"balanced", "cluster"}
    assert {row["seed"] for row in rows} == {"0.0", "1.0"}
    for row in rows:
        assert float(row["cost_total"]) >= 0.0


def test_schedule_reports_makespan(tmp_path: Path) -> None:
    config = tmp_path / "cfg.json"
    _write_small_config(config)

    result = _run(
        ["schedule", "--n-logical", "4", "--depth", "2", "--config", str(config)]
    )

    assert "Makespan:" in result.output  # type: ignore[attr-defined]
    assert "RemoteOps:" in result.output  # type: ignore[attr-defined]


def test_split_writes_one_qasm_per_qpu_plus_remote_ops(tmp_path: Path) -> None:
    config = tmp_path / "cfg.json"
    _write_small_config(config)
    out_dir = tmp_path / "split_out"

    _run(
        [
            "split",
            "--n-logical",
            "4",
            "--depth",
            "2",
            "--config",
            str(config),
            "--out-dir",
            str(out_dir),
        ]
    )

    assert {path.name for path in out_dir.iterdir()} == {
        "qpu_0.qasm",
        "qpu_1.qasm",
        "remote_ops.json",
        "layout.json",
    }
    assert isinstance(json.loads((out_dir / "remote_ops.json").read_text()), list)


def test_compile_dist_writes_routed_programs_and_schedule_manifests(
    tmp_path: Path,
) -> None:
    config = tmp_path / "cfg.json"
    _write_small_config(config)
    out_dir = tmp_path / "compile_out"

    _run(
        [
            "compile-dist",
            "--n-logical",
            "4",
            "--depth",
            "2",
            "--config",
            str(config),
            "--out-dir",
            str(out_dir),
        ]
    )

    assert {path.name for path in out_dir.iterdir()} == {
        "qpu_0_routed.qasm",
        "qpu_1_routed.qasm",
        "remote_ops.json",
        "layout.json",
        "schedule.json",
        "schedule_trace.json",
        "entanglement_plan.json",
    }

    summary = json.loads((out_dir / "schedule.json").read_text(encoding="utf-8"))
    trace = json.loads((out_dir / "schedule_trace.json").read_text(encoding="utf-8"))
    assert trace["summary"] == summary
    assert len(trace["layers"]) == summary["layers"]
    assert summary["remote_ops"] == sum(
        layer["remote_ops"] for layer in trace["layers"]
    )

    remote_ops = json.loads((out_dir / "remote_ops.json").read_text(encoding="utf-8"))
    for op in remote_ops:
        assert op["qpu0_marker"] is not None
        assert op["qpu1_marker"] is not None

    entanglement = json.loads(
        (out_dir / "entanglement_plan.json").read_text(encoding="utf-8")
    )
    aggregation = entanglement["aggregation"]
    assert aggregation["epr_pairs"] == sum(
        block["epr_pairs"] for block in aggregation["blocks"]
    )
    assert aggregation["epr_pairs"] <= aggregation["baseline_epr_pairs"]
    assert entanglement["schedule"]["epr_pairs"] == aggregation["epr_pairs"]


@pytest.mark.parametrize(
    ("command", "filename"),
    [("split", "qpu_{}.qasm"), ("compile-dist", "qpu_{}_routed.qasm")],
)
def test_cli_bundle_keeps_mapped_names_for_local_only_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, filename: str
) -> None:
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture
    from quport.config import load_config
    from quport.distributed import reassemble_distributed_program

    pytest.importorskip("qiskit_qasm3_import")
    config = tmp_path / "cfg.json"
    _write_small_config(config)
    mapped_path = tmp_path / "mapped.qasm"
    bundle = tmp_path / "bundle"
    # The input names already collide with an OpenQASM gate name and its
    # first generated alias, so construct the circuit before QASM export.
    circuit = QuantumCircuit(2)
    circuit.rx(Parameter("rx"), 0)
    circuit.rz(Parameter("rx_0"), 1)
    monkeypatch.setattr("quport.cli._load_or_random_circuit", lambda **_: circuit)
    settings = ["--config", str(config), "--strategy", "balanced"]
    _run(["map", *settings, "--out", str(mapped_path)])
    _run([command, *settings, "--out-dir", str(bundle)])

    mapped = _load_qasm_circuit(str(mapped_path))
    local = {
        qpu: _load_qasm_circuit(str(bundle / filename.format(qpu))) for qpu in (0, 1)
    }
    assert len(mapped.parameters) == 2
    assert all(len(program.parameters) == 1 for program in local.values())
    assert {
        parameter.name for program in local.values() for parameter in program.parameters
    } == {parameter.name for parameter in mapped.parameters}
    assert json.loads((bundle / "remote_ops.json").read_text(encoding="utf-8")) == []

    layout = json.loads((bundle / "layout.json").read_text(encoding="utf-8"))
    arch = MultiQPUArchitecture(load_config(config))
    merged = reassemble_distributed_program(
        mapped, local, (), arch, routing_permutation=layout["routing_permutation"]
    )
    binding = dict(zip(mapped.parameters, (0.21, 0.73), strict=True))
    assert Operator(merged.assign_parameters(binding)).equiv(
        mapped.assign_parameters(binding)
    )


def test_compile_dist_bundle_replays_a_surviving_alias_against_live_mapped_circuit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qiskit import qasm3
    from qiskit.circuit import Parameter

    from quport.architecture import MultiQPUArchitecture
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig, dump_config
    from quport.distributed import reassemble_distributed_program
    from quport.protocol import verify_distributed_program

    pytest.importorskip("qiskit_qasm3_import")
    config = tmp_path / "cfg.json"
    cfg = MultiQPUConfig(
        n_qpus=2, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0, optimization_level=2
    )
    dump_config(cfg, config)
    circuit = QuantumCircuit(2, 1)
    first, kept, removed = (Parameter(name) for name in ("rx", "rx_0", "rx_0_1"))
    circuit.rx(first, 0)
    circuit.rx(kept, 1)
    circuit.rz(removed, 1)
    circuit.measure(1, 0)
    result = compile_distributed(circuit, cfg, seed=0, strategy="balanced")
    assert set(result.physical_circuit.parameters) == {first, kept, removed}
    assert set(result.program.local_circuits[1].parameters) == {kept, removed}
    assert list(result.local_routed[1].parameters) == [kept]

    monkeypatch.setattr("quport.cli._load_or_random_circuit", lambda **_: circuit)
    bundle = tmp_path / "bundle"
    _run(
        [
            "compile-dist",
            "--config",
            str(config),
            "--strategy",
            "balanced",
            "--out-dir",
            str(bundle),
        ]
    )
    paths = {qpu: bundle / f"qpu_{qpu}_routed.qasm" for qpu in (0, 1)}
    assert json.loads((bundle / "remote_ops.json").read_text(encoding="utf-8")) == []
    arch = MultiQPUArchitecture(cfg)
    standalone_qasm = {
        qpu: qasm3.loads(path.read_text(encoding="utf-8"))
        for qpu, path in paths.items()
    }
    with pytest.raises(
        ValueError, match="cannot uniquely identify local OpenQASM inputs"
    ):
        reassemble_distributed_program(
            result.physical_circuit, standalone_qasm, (), arch
        )

    loaded = {qpu: _load_qasm_circuit(str(path)) for qpu, path in paths.items()}
    merged = reassemble_distributed_program(result.physical_circuit, loaded, (), arch)
    assert set(merged.parameters) == {first, kept}
    inputs = {first: 0.21, kept: 0.73, removed: 0.39}
    names = result.program.qasm_input_names
    assert names is not None
    named_inputs = {names[parameter]: value for parameter, value in inputs.items()}
    bound = {
        qpu: program.assign_parameters(
            {
                parameter: named_inputs[parameter.name]
                for parameter in program.parameters
            }
        )
        for qpu, program in loaded.items()
    }
    assert verify_distributed_program(
        result.physical_circuit.assign_parameters(inputs), bound, (), arch
    )


def test_sweep_writes_summary_csv(tmp_path: Path) -> None:
    import csv

    out = tmp_path / "sweep.csv"

    _run(
        [
            "sweep",
            "--n-logical",
            "3",
            "--depth",
            "1",
            "--trials",
            "1",
            "--strategies",
            "balanced",
            "--out",
            str(out),
        ]
    )

    with out.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    assert {row["intra"] for row in rows} <= {"clique", "line", "ring"}
    assert {row["inter"] for row in rows} <= {"switch", "ring", "degree_d", "clos"}
    assert all(float(row["ports"]) in (1.0, 2.0) for row in rows)


@pytest.mark.parametrize("source", ["OPENQASM 1.0;", "OPENQASM 4.0;", "OPENQASM 23;"])
def test_qasm_version_returns_none_for_unsupported_versions(source: str) -> None:
    """Only OpenQASM 2 and 3 are recognised; anything else falls back to sniffing."""
    assert _qasm_version(source) is None


def test_bench_accepts_strategies_with_surrounding_whitespace(tmp_path: Path) -> None:
    """`--strategies` is a human-typed list, so spaces after commas must work."""
    import csv

    config = tmp_path / "cfg.json"
    _write_small_config(config)
    out = tmp_path / "results.csv"

    _run(
        [
            "bench",
            "--n-logical",
            "4",
            "--depth",
            "2",
            "--trials",
            "1",
            "--strategies",
            " balanced , cluster ",
            "--config",
            str(config),
            "--out",
            str(out),
        ]
    )

    with out.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["strategy"] for row in rows} == {"balanced", "cluster"}


def test_gen_config_default_output_needs_no_optional_extras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`quport gen-config` with no arguments must work on a base install.

    YAML support is an optional extra, so the default output cannot be a YAML
    path or the first documented command fails for anyone who installed the
    package without extras.
    """
    from quport.config import MultiQPUConfig, load_config

    monkeypatch.chdir(tmp_path)
    _run(["gen-config"])

    written = tmp_path / "quport_config.json"
    assert written.is_file()
    assert load_config(str(written)) == MultiQPUConfig()


def test_gen_config_reports_missing_yaml_extra_as_a_cli_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing optional dependency is a usage error, not a traceback."""
    import quport.config

    monkeypatch.setattr(
        quport.config, "optional_module_available", lambda module_name: False
    )
    result = CliRunner().invoke(
        app, ["gen-config", "--out", str(tmp_path / "cfg.yaml")]
    )

    assert result.exit_code != 0
    assert "quport[yaml]" in result.output
    assert not isinstance(result.exception, RuntimeError)


def test_commands_report_missing_yaml_extra_when_loading_a_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quport.config

    config = tmp_path / "cfg.yaml"
    config.write_text("n_qpus: 2\n", encoding="utf-8")
    monkeypatch.setattr(
        quport.config, "optional_module_available", lambda module_name: False
    )

    result = CliRunner().invoke(app, ["topology-info", "--config", str(config)])

    assert result.exit_code != 0
    assert "quport[yaml]" in result.output
    assert not isinstance(result.exception, RuntimeError)


def test_sweep_writes_a_plot_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `--plot` branch of `sweep` was never executed, even with viz installed.

    A blank figure is still a valid PNG, so checking the file alone would pass
    even if no series were drawn. Record the scatter calls instead.
    """
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.axes import Axes

    from quport.pipeline import benchmark_method_labels

    series: list[str] = []
    real_scatter = Axes.scatter

    def recording_scatter(axes: Axes, *args: object, **kwargs: object) -> object:
        series.append(str(kwargs.get("label")))
        return real_scatter(axes, *args, **kwargs)

    monkeypatch.setattr(Axes, "scatter", recording_scatter)

    out_csv = tmp_path / "sweep.csv"
    out_png = tmp_path / "sweep.png"

    result = CliRunner().invoke(
        app,
        [
            "sweep",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--trials",
            "1",
            "--strategies",
            "baseline,tpccap",
            "--out",
            str(out_csv),
            "--plot",
            str(out_png),
        ],
    )

    assert result.exit_code == 0, result.output
    assert out_csv.is_file()
    assert out_png.is_file()
    assert out_png.read_bytes().startswith(b"\x89PNG")
    assert str(out_png) in result.output

    # one labelled series per strategy, named -- not left as a bare method id
    assert sorted(series) == ["baseline", "tpccap"]
    assert set(series) <= set(benchmark_method_labels().values())


def test_sweep_creates_the_directory_its_plot_path_names(tmp_path: Path) -> None:
    """`--plot` gets the same treatment as every other output path.

    The plot is written last, after the whole sweep has run, so a missing
    directory used to throw that work away with a FileNotFoundError.
    """
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    import matplotlib

    matplotlib.use("Agg")

    out_png = tmp_path / "plots" / "nested" / "sweep.png"

    result = CliRunner().invoke(
        app,
        [
            "sweep",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--trials",
            "1",
            "--strategies",
            "tpccap",
            "--out",
            str(tmp_path / "sweep.csv"),
            "--plot",
            str(out_png),
        ],
    )

    assert result.exit_code == 0, result.output
    assert out_png.read_bytes().startswith(b"\x89PNG")


def test_sweep_reports_missing_viz_extra_as_a_cli_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing plotting extra is a usage error, not a traceback."""
    import quport.cli

    monkeypatch.setattr(
        quport.cli, "optional_module_available", lambda module_name: False
    )

    result = CliRunner().invoke(
        app,
        [
            "sweep",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--trials",
            "1",
            "--out",
            str(tmp_path / "sweep.csv"),
            "--plot",
            str(tmp_path / "sweep.png"),
        ],
    )

    assert result.exit_code != 0
    assert "[viz]" in result.output
    assert not isinstance(result.exception, ImportError)
    assert not (tmp_path / "sweep.csv").exists()
    assert not (tmp_path / "sweep.png").exists()


def test_sweep_preserves_csv_when_plot_format_is_unsupported(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    csv = tmp_path / "sweep.csv"
    csv.write_text("previous summary", encoding="utf-8")
    figures = plt.get_fignums()

    result = CliRunner().invoke(
        app,
        [
            "sweep",
            "--n-logical",
            "2",
            "--trials",
            "0",
            "--out",
            str(csv),
            "--plot",
            str(tmp_path / "sweep.unsupported"),
        ],
    )

    assert result.exit_code == 2, result.output
    assert csv.read_text(encoding="utf-8") == "previous summary"
    assert plt.get_fignums() == figures


def test_sweep_rejects_a_circuit_too_wide_for_every_setting(tmp_path: Path) -> None:
    csv = tmp_path / "sweep.csv"
    csv.write_text("previous sweep", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["sweep", "--n-logical", "101", "--trials", "1", "--out", str(csv)],
        env={"COLUMNS": "240", "NO_COLOR": "1"},
    )

    assert result.exit_code == 2, result.output
    assert "100 physical qubits" in result.output
    assert csv.read_text(encoding="utf-8") == "previous sweep"


@pytest.mark.parametrize(
    "csv_name",
    [
        "summary.csv.gz",
        pytest.param(
            "https://summary.csv",
            marks=pytest.mark.skipif(os.name != "posix", reason="requires POSIX paths"),
        ),
    ],
)
def test_sweep_plots_from_its_plain_local_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, csv_name: str
) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    import matplotlib

    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)

    def unexpected_network_access(*args: object, **kwargs: object) -> None:
        pytest.fail("a local sweep file should not be interpreted as a URL")

    monkeypatch.setattr("pandas.io.common.urlopen", unexpected_network_access)
    _run(
        [
            "sweep",
            "--n-logical",
            "1",
            "--trials",
            "0",
            "--out",
            csv_name,
            "--plot",
            "sweep.png",
        ]
    )

    assert Path(csv_name).read_text(encoding="utf-8").startswith("intra,inter,ports")
    assert Path("sweep.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_sweep_draws_its_plot_when_another_figure_becomes_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.figure import Figure

    unrelated: list[Figure] = []
    save = Figure.savefig

    def sweep_with_another_figure(*, out_csv: str, **_options: object) -> None:
        Path(out_csv).write_text("method,ports,cost_mean\n0,2,3\n", encoding="utf-8")
        unrelated.append(plt.figure())

    def check_plot(figure: Figure, path: Path, **options: object) -> None:
        (axes,) = figure.axes
        assert axes.get_xlabel() == "comm ports per QPU"
        assert axes.get_ylabel() == "mean estimated cost"
        assert axes.collections[0].get_offsets().tolist() == [[2, 3]]
        assert unrelated and not unrelated[0].axes
        save(figure, path, **options)

    monkeypatch.setattr("quport.cli.sweep_topologies", sweep_with_another_figure)
    monkeypatch.setattr(Figure, "savefig", check_plot)
    try:
        _run(
            [
                "sweep",
                "--n-logical",
                "1",
                "--out",
                str(tmp_path / "summary.csv"),
                "--plot",
                str(tmp_path / "sweep.png"),
            ]
        )
    finally:
        for figure in unrelated:
            plt.close(figure)


@pytest.mark.parametrize("link_kind", [None, "symlink", "hardlink"])
def test_sweep_preserves_previous_plot_if_saving_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_kind: str | None
) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    plot = tmp_path / "previous.png"
    target = tmp_path / "target.png" if link_kind else plot
    original = b"previous plot"
    target.write_bytes(original)
    if link_kind == "symlink":
        plot.symlink_to(target)
    elif link_kind == "hardlink":
        plot.hardlink_to(target)
    save = Figure.savefig

    def interrupted_save(figure: Figure, path: Path, **options: object) -> None:
        assert path.name == plot.name
        save(figure, path, **options)
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        failure = RuntimeError if link_kind is None else OSError
        raise failure("plot save interrupted")

    monkeypatch.setattr(Figure, "savefig", interrupted_save)

    csv = tmp_path / "sweep.csv"
    args = [
        "sweep",
        "--n-logical",
        "2",
        "--trials",
        "0",
        "--out",
        str(csv),
        "--plot",
        str(plot),
    ]
    result = CliRunner().invoke(app, args)

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit)
    assert "plot save interrupted" in " ".join(result.output.split())
    assert plot.read_bytes() == target.read_bytes() == original
    assert set(tmp_path.iterdir()) == {csv, plot, target}
    if link_kind:
        monkeypatch.setattr(Figure, "savefig", save)
        _run(args)
        assert plot.samefile(target)
        assert target.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("command", ["bench", "sweep"])
@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_single_linked_output_is_restored_after_copy_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, link_kind: str
) -> None:
    import shutil

    target = tmp_path / "previous"
    target.write_bytes(b"prior result")
    csv = tmp_path / "sweep.csv"
    if command == "bench":
        output = tmp_path / "benchmark.csv"
        args = ["bench", "--n-logical", "0", "--trials", "0", "--out", str(output)]
    else:
        matplotlib = pytest.importorskip("matplotlib")
        pytest.importorskip("pandas")
        matplotlib.use("Agg")
        output = tmp_path / "plot.png"
        args = [
            "sweep",
            "--n-logical",
            "2",
            "--trials",
            "0",
            "--out",
            str(csv),
            "--plot",
            str(output),
        ]
    try:
        if link_kind == "symlink":
            output.symlink_to(target.name)
        else:
            output.hardlink_to(target)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support {link_kind}: {exc}")

    identity = target.stat()
    copy = shutil.copyfileobj
    interrupted = False

    def partial_copy(source, output, length=0):
        nonlocal interrupted
        if not interrupted and os.path.samestat(identity, os.fstat(output.fileno())):
            interrupted = True
            output.write(source.read(4))
            output.flush()
            raise OSError("output copy failed partway")
        return copy(source, output, length)

    monkeypatch.setattr(shutil, "copyfileobj", partial_copy)
    result = CliRunner().invoke(app, args)

    assert interrupted
    assert result.exit_code == 1, result.output
    assert target.read_bytes() == b"prior result"
    assert output.samefile(target)
    assert "output copy failed partway" in " ".join(result.output.split())
    assert set(tmp_path.iterdir()) == (
        {output, target, csv} if command == "sweep" else {output, target}
    )
    if command == "sweep":
        assert csv.read_bytes().startswith(b"intra,inter,")


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_sweep_checks_plot_alias_when_it_is_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_kind: str
) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    matplotlib.use("Agg")

    from quport import cli

    csv = tmp_path / "sweep.csv"
    previous = tmp_path / "previous.png"
    plot = tmp_path / "plot.png"
    previous.write_bytes(b"previous plot")
    link = plot.symlink_to if link_kind == "symlink" else plot.hardlink_to
    try:
        link(previous)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support {link_kind}: {exc}")

    original_stage = cli.stage_output
    expected = None

    def retarget_before_staging(path: Path, **options):
        nonlocal expected
        if path == plot:
            expected = csv.read_bytes()
            plot.unlink()
            link(csv)
        return original_stage(path, **options)

    monkeypatch.setattr(cli, "stage_output", retarget_before_staging)
    result = CliRunner().invoke(
        app,
        [
            "sweep",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--trials",
            "1",
            "--strategies",
            "baseline",
            "--out",
            str(csv),
            "--plot",
            str(plot),
        ],
    )

    assert expected is not None
    assert csv.read_bytes() == expected
    assert result.exit_code == 1, result.output
    assert "just written" in " ".join(result.output.split())
    assert plot.samefile(csv)
    assert previous.read_bytes() == b"previous plot"


def test_module_entry_point_runs_the_cli() -> None:
    """`python -m quport` is a shipped entry point that nothing exercised.

    A subprocess does not inherit the `src`-first `sys.path` that conftest sets
    up, so point it at the working tree explicitly. Otherwise this silently
    tests whatever copy of quport happens to be installed.
    """
    import os
    import subprocess
    import sys

    src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        src + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src
    )

    result = subprocess.run(
        [sys.executable, "-m", "quport", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert "QuPort" in result.stdout
    assert "sweep" in result.stdout


def _write_malformed_qasm(path: Path) -> None:
    path.write_text("this is not a QASM program at all\n", encoding="utf-8")


def test_input_qasm_loader_reports_a_bad_qasm2_body(tmp_path: Path) -> None:
    """A declared OpenQASM 2 header with an unparsable body names the version."""
    input_path = tmp_path / "broken2.qasm"
    input_path.write_text("OPENQASM 2.0;\nnot_a_gate q[0];\n", encoding="utf-8")

    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 2"):
        _load_or_random_circuit(
            input_qasm=str(input_path),
            n_logical=None,
            depth=1,
            seed=0,
        )


def test_input_qasm_loader_reports_a_bad_qasm3_body(tmp_path: Path) -> None:
    """A declared OpenQASM 3 header with an unparsable body names the version.

    The parse failure must not be mistaken for the missing-importer case, which
    is reported with an install hint instead.
    """
    input_path = tmp_path / "broken3.qasm"
    input_path.write_text("OPENQASM 3.0;\nnot_a_gate q[0];\n", encoding="utf-8")

    def _fails(*_args: object, **_kwargs: object) -> QuantumCircuit:
        raise ValueError("bad qasm3 body")

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("quport.cli.qasm3.loads", _fails)
        with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
            _load_or_random_circuit(
                input_qasm=str(input_path),
                n_logical=None,
                depth=1,
                seed=0,
            )


def test_commented_qasm3_header_reports_the_declared_parser_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "commented_header.qasm"
    input_path.write_text("OPENQASM 3.0 /* version */; invalid body;", encoding="utf-8")

    def invalid_qasm3(_source: str) -> QuantumCircuit:
        raise ValueError("invalid program body")

    monkeypatch.setattr("quport.cli.qasm3.loads", invalid_qasm3)
    with pytest.raises(typer.BadParameter, match="^Unable to parse OpenQASM 3"):
        _load_qasm_circuit(str(input_path))


def test_headerless_input_falls_back_from_qasm3_to_qasm2(tmp_path: Path) -> None:
    """Without a version header, a QASM 3 failure must still try QASM 2."""
    input_path = tmp_path / "headerless.qasm"
    _write_qasm(input_path)
    body = input_path.read_text(encoding="utf-8")
    input_path.write_text(
        "\n".join(line for line in body.splitlines() if not line.startswith("OPENQASM"))
        + "\n",
        encoding="utf-8",
    )
    assert _qasm_version(input_path.read_text(encoding="utf-8")) is None

    def _fails(*_args: object, **_kwargs: object) -> QuantumCircuit:
        raise ValueError("no qasm3 here")

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("quport.cli.qasm3.loads", _fails)
        circuit = _load_or_random_circuit(
            input_qasm=str(input_path),
            n_logical=None,
            depth=1,
            seed=0,
        )

    assert circuit.num_qubits > 0


def test_headerless_input_falls_back_when_the_qasm3_importer_is_missing(
    tmp_path: Path,
) -> None:
    """The missing-importer branch of the headerless ladder also retries QASM 2."""
    input_path = tmp_path / "headerless.qasm"
    _write_qasm(input_path)
    body = input_path.read_text(encoding="utf-8")
    input_path.write_text(
        "\n".join(line for line in body.splitlines() if not line.startswith("OPENQASM"))
        + "\n",
        encoding="utf-8",
    )

    def _missing_importer(*_args: object, **_kwargs: object) -> QuantumCircuit:
        raise MissingOptionalLibraryError(
            libname="qiskit_qasm3_import",
            name="OpenQASM 3 importer",
            pip_install="pip install qiskit_qasm3_import",
        )

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("quport.cli.qasm3.loads", _missing_importer)
        circuit = _load_or_random_circuit(
            input_qasm=str(input_path),
            n_logical=None,
            depth=1,
            seed=0,
        )

    assert circuit.num_qubits > 0


@pytest.mark.parametrize("qasm3_error", ["missing_importer", "parse_error"])
def test_headerless_input_reports_both_parser_failures(
    tmp_path: Path, qasm3_error: str
) -> None:
    """When neither parser can read a headerless file, say so for both."""
    input_path = tmp_path / "garbage.qasm"
    _write_malformed_qasm(input_path)

    def _missing_importer(*_args: object, **_kwargs: object) -> QuantumCircuit:
        raise MissingOptionalLibraryError(
            libname="qiskit_qasm3_import",
            name="OpenQASM 3 importer",
            pip_install="pip install qiskit_qasm3_import",
        )

    def _parse_error(*_args: object, **_kwargs: object) -> QuantumCircuit:
        raise ValueError("no qasm3 here")

    expected = (
        "could not be parsed as OpenQASM 2"
        if qasm3_error == "missing_importer"
        else "Parsing failed as OpenQASM 3"
    )
    failure = _missing_importer if qasm3_error == "missing_importer" else _parse_error

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("quport.cli.qasm3.loads", failure)
        with pytest.raises(typer.BadParameter, match=expected):
            _load_or_random_circuit(
                input_qasm=str(input_path),
                n_logical=None,
                depth=1,
                seed=0,
            )


def test_compile_dist_bundle_is_consumable_from_the_qasm_alone(tmp_path: Path) -> None:
    """The shipped manifest and QASM files must agree qubit for qubit.

    A consumer only has the emitted text: barriers carry no labels there, so the
    manifest's marker index is the only thing that says which barrier belongs to
    which remote operation. A ``line`` intra-topology makes the hazard real --
    routing permutes qubits inside a QPU -- so trusting pre-routing indices
    would fail here.

    A marker lists the operation's operand first and the qubit ordering it
    against the QPU's previous marker after it, so the operand is the barrier's
    leading argument.
    """
    import re

    config = tmp_path / "cfg.json"
    config.write_text(
        json.dumps(
            {
                "n_qpus": 2,
                "compute_qubits_per_qpu": 4,
                "comm_qubits_per_qpu": 1,
                "intra_topology": "line",
                "optimization_level": 1,
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "bundle"

    _run(
        [
            "compile-dist",
            "--n-logical",
            "9",
            "--depth",
            "14",
            "--seed",
            "4",
            "--config",
            str(config),
            "--out-dir",
            str(out_dir),
        ]
    )

    remote_ops = json.loads((out_dir / "remote_ops.json").read_text(encoding="utf-8"))
    assert remote_ops, "the fixture must produce remote operations"

    barriers = {
        qpu: [
            int(arguments.split(",")[0].strip().removeprefix("$"))
            for arguments in re.findall(
                r"barrier ([^;]+);",
                (out_dir / f"qpu_{qpu}_routed.qasm").read_text(encoding="utf-8"),
            )
        ]
        for qpu in (0, 1)
    }

    for op in remote_ops:
        assert barriers[op["qpu0"]][op["qpu0_marker"]] == op["q0_phys"]
        assert barriers[op["qpu1"]][op["qpu1_marker"]] == op["q1_phys"]

    # A marker that also carries an ordering qubit lists two arguments, so a
    # consumer has to read the leading one rather than assume a lone qubit.
    # This is what makes the pairing above a real parse rather than a
    # coincidence of one-argument barriers.
    assert any(
        "," in arguments
        for qpu in (0, 1)
        for arguments in re.findall(
            r"barrier ([^;]+);",
            (out_dir / f"qpu_{qpu}_routed.qasm").read_text(encoding="utf-8"),
        )
    )

    # Those ordering qubits are there to keep each QPU's markers in the
    # manifest's own order through routing, which is what lets a consumer pair
    # them by index at all.
    for qpu in (0, 1):
        indices = [op[f"qpu{qpu}_marker"] for op in remote_ops]
        assert indices == sorted(indices)


def _write_three_qpu_config(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "n_qpus": 3,
                "compute_qubits_per_qpu": 3,
                "comm_qubits_per_qpu": 2,
                "intra_topology": "clique",
                "inter_topology": "ring",
                "optimization_level": 0,
            }
        ),
        encoding="utf-8",
    )


def test_optimal_reports_a_gap_for_both_objectives(tmp_path: Path) -> None:
    config = tmp_path / "cfg.json"
    _write_three_qpu_config(config)
    out = tmp_path / "gap.json"

    result = _run(
        [
            "optimal",
            "--n-logical",
            "9",
            "--depth",
            "10",
            "--seed",
            "0",
            "--config",
            str(config),
            "--out",
            str(out),
        ]
    )

    assert "Optimality gap" in result.output  # type: ignore[attr-defined]
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["strategy"] == "ebit"
    assert payload["n_qpus"] == 3
    for objective in ("cut", "ebits"):
        entry = payload[objective]
        assert entry["proved_optimal"] is True
        # A heuristic below the optimum would have raised inside partition_gap.
        assert entry["heuristic"] >= entry["optimal"]
        assert entry["absolute"] == entry["heuristic"] - entry["optimal"]


def test_optimal_flags_an_exhausted_node_budget(tmp_path: Path) -> None:
    """An unproved bound must not be presented as a measured gap."""
    config = tmp_path / "cfg.json"
    _write_three_qpu_config(config)

    result = _run(
        [
            "optimal",
            "--n-logical",
            "9",
            "--depth",
            "10",
            "--config",
            str(config),
            "--max-nodes",
            "3",
        ]
    )

    output = result.output  # type: ignore[attr-defined]
    assert "Node budget exhausted" in output
    assert ">= " in output


def test_optimal_scores_the_requested_strategy(tmp_path: Path) -> None:
    config = tmp_path / "cfg.json"
    _write_three_qpu_config(config)
    ebit_out = tmp_path / "ebit.json"
    sa_out = tmp_path / "sa.json"

    for strategy, out in (("ebit", ebit_out), ("tpccap_sa", sa_out)):
        _run(
            [
                "optimal",
                "--n-logical",
                "9",
                "--depth",
                "10",
                "--seed",
                "0",
                "--config",
                str(config),
                "--strategy",
                strategy,
                "--out",
                str(out),
            ]
        )

    ebit = json.loads(ebit_out.read_text(encoding="utf-8"))
    sa = json.loads(sa_out.read_text(encoding="utf-8"))

    assert ebit["strategy"] == "ebit"
    assert sa["strategy"] == "tpccap_sa"
    # The e-bit strategy is the one aiming at this objective; if it stopped
    # winning here the penalty weights have drifted out of scale again.
    assert ebit["ebits"]["heuristic"] < sa["ebits"]["heuristic"]


def test_migrate_reports_a_saving_and_writes_a_plan(tmp_path: Path) -> None:
    config = tmp_path / "cfg.json"
    _write_three_qpu_config(config)
    out = tmp_path / "plan.json"

    result = _run(
        [
            "migrate",
            "--n-logical",
            "9",
            "--depth",
            "16",
            "--seed",
            "0",
            "--config",
            str(config),
            "--windows",
            "3",
            "--out",
            str(out),
        ]
    )

    assert "Time-varying placement" in result.output  # type: ignore[attr-defined]
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["temporal_ebits"] <= payload["best_static_ebits"]
    assert payload["best_static_ebits"] <= payload["seed_ebits"]
    assert payload["reduction_vs_seed"] >= 0.0
    assert payload["reduction_by_migration"] >= 0.0
    assert (
        payload["packet_ebits"]
        + payload["unpackable_ebits"]
        + payload["migration_ebits"]
        == payload["temporal_ebits"]
    )

    plan = payload["plan"]
    assert len(plan["assignments"]) == len(plan["windows"])
    assert plan["windows"][0]["start"] == 0
    for before, after in zip(plan["windows"], plan["windows"][1:]):
        assert before["stop"] == after["start"]
    assert len(plan["migrations"]) * payload["migration_cost"] == (
        payload["migration_ebits"]
    )


def test_migrate_with_one_window_cannot_migrate(tmp_path: Path) -> None:
    """One window is the static model: the search may still re-place, never move.

    It is not a no-op -- the neighbourhood includes whole-circuit moves, so a
    single window still improves the static placement. What it cannot do is
    migrate, which is exactly why it is the control the report compares against.
    """
    config = tmp_path / "cfg.json"
    _write_three_qpu_config(config)
    out = tmp_path / "plan.json"

    _run(
        [
            "migrate",
            "--n-logical",
            "9",
            "--depth",
            "12",
            "--config",
            str(config),
            "--windows",
            "1",
            "--out",
            str(out),
        ]
    )

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["moves"] == 0
    assert payload["migration_ebits"] == 0
    assert payload["plan"]["migrations"] == []
    assert len(payload["plan"]["windows"]) == 1
    assert payload["temporal_ebits"] == payload["best_static_ebits"]
    assert payload["temporal_ebits"] <= payload["seed_ebits"]


def test_migrate_honours_an_expensive_teleport(tmp_path: Path) -> None:
    """Price migration high enough and no qubit is worth moving."""
    config = tmp_path / "cfg.json"
    _write_three_qpu_config(config)
    cheap = tmp_path / "cheap.json"
    dear = tmp_path / "dear.json"

    for cost, out in (("1", cheap), ("1000", dear)):
        _run(
            [
                "migrate",
                "--n-logical",
                "9",
                "--depth",
                "16",
                "--seed",
                "0",
                "--config",
                str(config),
                "--windows",
                "3",
                "--migration-cost",
                cost,
                "--out",
                str(out),
            ]
        )

    cheap_payload = json.loads(cheap.read_text(encoding="utf-8"))
    dear_payload = json.loads(dear.read_text(encoding="utf-8"))

    assert dear_payload["moves"] == 0
    assert dear_payload["migration_ebits"] == 0
    # Without migration the best it can do is the static control.
    assert dear_payload["temporal_ebits"] == dear_payload["best_static_ebits"]
    # Cheap teleports do get used, and beat the control.
    assert cheap_payload["moves"] > 0
    assert cheap_payload["temporal_ebits"] < cheap_payload["best_static_ebits"]


def test_input_qasm_loader_accepts_a_byte_order_mark(tmp_path: Path) -> None:
    """A file written by a Windows editor starts with a BOM.

    The loader decodes with ``utf-8-sig`` so the version header is still found,
    but the OpenQASM 2 parser rejects the mark as a non-ASCII byte. Parsing the
    text that was already decoded, rather than re-reading the path, is what
    makes that tolerance real.
    """
    input_path = tmp_path / "bom.qasm"
    _write_qasm(input_path, leading_text="﻿")

    circuit = _load_or_random_circuit(
        input_qasm=str(input_path),
        n_logical=None,
        depth=0,
        seed=0,
    )

    assert circuit.num_qubits == 3


def test_input_qasm_loader_accepts_a_byte_order_mark_on_qasm3(tmp_path: Path) -> None:
    """The parser must be handed source with no byte-order mark.

    Reading the file back through the real importer would only test this where
    ``qiskit_qasm3_import`` happens to be installed, and it is not required by
    any extra. Standing in for the parser checks what this loader is
    responsible for -- what it decodes and passes on -- everywhere instead.
    """
    from qiskit import qasm3

    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 2)
    input_path = tmp_path / "bom3.qasm"
    input_path.write_text("﻿" + qasm3.dumps(circuit), encoding="utf-8")

    seen: list[str] = []

    def _record(source: str) -> QuantumCircuit:
        seen.append(source)
        return circuit

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("quport.cli.qasm3.loads", _record)
        loaded = _load_or_random_circuit(
            input_qasm=str(input_path),
            n_logical=None,
            depth=0,
            seed=0,
        )

    assert seen and not seen[0].startswith("﻿")
    assert seen[0].lstrip().startswith("OPENQASM 3")
    assert loaded.num_qubits == 3


def test_input_qasm_loader_resolves_includes_next_to_the_program(
    tmp_path: Path,
) -> None:
    """`qasm2.load` searches the input file's own directory; parsing the decoded
    text must keep doing so, or a program including a sibling stops loading."""
    (tmp_path / "mylib.inc").write_text("gate mygate a { x a; }\n", encoding="utf-8")
    input_path = tmp_path / "program.qasm"
    input_path.write_text(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\ninclude "mylib.inc";\n'
        "qreg q[2];\nmygate q[0];\ncx q[0], q[1];\n",
        encoding="utf-8",
    )

    circuit = _load_or_random_circuit(
        input_qasm=str(input_path),
        n_logical=None,
        depth=0,
        seed=0,
    )

    assert circuit.num_qubits == 2
    assert "mygate" in circuit.count_ops()


@pytest.mark.parametrize(
    ("args", "name"),
    [
        (["gen-config"], "cfg.json"),
        (["bench", "--n-logical", "4", "--depth", "2", "--trials", "1"], "bench.csv"),
        (["sweep", "--n-logical", "4", "--depth", "2", "--trials", "1"], "sweep.csv"),
        (["map", "--n-logical", "4", "--depth", "2"], "mapped.qasm"),
        (["optimal", "--n-logical", "4", "--depth", "2"], "gap.json"),
        (["migrate", "--n-logical", "4", "--depth", "2"], "migration.json"),
        (["ebits", "--n-logical", "4", "--depth", "2"], "ebits.json"),
    ],
)
def test_single_file_outputs_create_the_directory_they_name(
    tmp_path: Path, args: list[str], name: str
) -> None:
    """The work is already done by the time a command writes its result.

    A missing parent directory used to surface as a FileNotFoundError traceback
    after the run finished, discarding a sweep that can take minutes. The
    ``--out-dir`` commands and the manifest writer have always created theirs.
    """
    out = tmp_path / "fresh" / "nested" / name
    assert not out.parent.exists()

    _run([*args, "--out", str(out)])

    assert out.is_file() and out.stat().st_size > 0


def test_emit_qasm_creates_the_directory_it_names(tmp_path: Path) -> None:
    """``--emit-qasm`` writes the executable telegate circuit, on the same path."""
    out = tmp_path / "fresh" / "telegate.qasm"
    assert not out.parent.exists()

    _run(
        ["ebits", "--n-logical", "4", "--depth", "2", "--emit-qasm", str(out)],
    )

    assert out.is_file() and out.stat().st_size > 0


@pytest.mark.parametrize("comm_ports", [0, 1])
def test_ebits_only_reports_an_unschedulable_plan(
    tmp_path: Path, comm_ports: int
) -> None:
    from itertools import combinations

    width = 2 * (1 + comm_ports)
    source = tmp_path / "input.qasm"
    source.write_text(
        f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[{width}];\n'
        + "".join(f"cx q[{a}],q[{b}];\n" for a, b in combinations(range(width), 2)),
        encoding="utf-8",
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "n_qpus": 2,
                "compute_qubits_per_qpu": 1,
                "comm_qubits_per_qpu": comm_ports,
                "inter_topology": "degree_d",
                "inter_degree": 0,
            }
        ),
        encoding="utf-8",
    )
    plan = tmp_path / "plan.json"
    program = tmp_path / "program.qasm"
    args = [
        "ebits",
        "--input-qasm",
        str(source),
        "--config",
        str(config),
        "--strategy",
        "balanced",
        "--out",
        str(plan),
    ]
    _run(args)
    saved_plan = plan.read_bytes()
    report = json.loads(saved_plan)
    assert report["schedule"]["unschedulable_gates"] > 0
    # With ports but no path, aggregation still finds candidate blocks.
    assert bool(report["aggregation"]["blocks"]) == bool(comm_ports)

    program.write_bytes(b"previous program")
    for options, action in (
        (["--emit-qasm", str(program)], "emit QASM"),
        (["--verify"], "verify this plan"),
    ):
        failed = CliRunner().invoke(app, args + options)
        assert failed.exit_code != 0, failed.output
        assert f"Cannot {action}." in failed.output
        assert "unschedulable." in failed.output
        assert plan.read_bytes() == saved_plan
        assert program.read_bytes() == b"previous program"


def test_a_bare_output_filename_still_writes_to_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path with no directory component must not be treated as a directory."""
    monkeypatch.chdir(tmp_path)

    _run(["gen-config", "--out", "bare.json"])

    assert (tmp_path / "bare.json").is_file()


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        ('{"n_qpus": 2,,}', "Invalid --config file"),
        ("[1, 2, 3]", "Invalid --config file"),
        ('{"nope": 1}', "Invalid --config file"),
        ('{"n_qpus": 0}', "n_qpus must be positive"),
        ('{"n_qpus": -1}', "n_qpus must be positive"),
        ('{"n_qpus": 2, "inter_topology": "banana"}', "Unknown inter_topology"),
        # Read lazily: only when a coupling map is built ...
        (
            '{"inter_topology": "degree_d", "inter_degree": "two"}',
            "inter_degree must be an integer",
        ),
        ('{"intra_topology": "grid2d", "grid_rows": 0}', "grid_rows must be positive"),
        (
            '{"intra_topology": "grid2d", "grid_rows": 2, "grid_cols": 2}',
            "grid_rows * grid_cols must cover",
        ),
        # ... or only when a schedule is estimated, after the compile has run.
        ('{"link_capacity": -1}', "link_capacity must be non-negative"),
        ('{"switch_parallel_links": 1.5}', "switch_parallel_links must be an integer"),
        ('{"switch_reconfig_delay": "x"}', "switch_reconfig_delay must be numeric"),
    ],
)
def test_a_bad_config_file_is_reported_as_a_cli_error(
    tmp_path: Path, contents: str, expected: str
) -> None:
    """``_load_config_or_default`` exists to keep config problems off the console
    as tracebacks, but only caught the missing-PyYAML case. A typo'd path, text
    neither parser accepts, and a document that parses but cannot describe an
    architecture are all far more common, and all printed a traceback.

    The last two of these are what ``topology-info`` shows: it reads the
    inter-QPU graph without constructing an architecture, so it never reached
    the checks every other command runs, and printed a table for ``n_qpus: 0``.
    """
    from quport.cli import _load_config_or_default

    config = tmp_path / "cfg.json"
    config.write_text(contents, encoding="utf-8")

    with pytest.raises(typer.BadParameter, match=re.escape(expected)):
        _load_config_or_default(str(config))


@pytest.mark.parametrize(
    "contents",
    [
        # Fields a topology never reads are not held against it ...
        '{"intra_topology": "line", "grid_rows": 0}',
        '{"inter_topology": "ring", "switch_reconfig_delay": "x"}',
        '{"inter_topology": "switch", "inter_degree": "two"}',
        # ... and a negative degree is clamped to zero by design.
        '{"inter_topology": "degree_d", "inter_degree": -3}',
    ],
)
def test_config_fields_are_checked_only_where_they_are_read(
    tmp_path: Path, contents: str
) -> None:
    """Loading must not reject a config any command would accept."""
    from quport.cli import _load_config_or_default

    config = tmp_path / "cfg.json"
    config.write_text(contents, encoding="utf-8")

    _load_config_or_default(str(config))


def test_an_unreadable_config_path_is_reported_as_a_cli_error(tmp_path: Path) -> None:
    from quport.cli import _load_config_or_default

    missing = tmp_path / "does-not-exist.json"

    with pytest.raises(typer.BadParameter, match="Unable to read --config file"):
        _load_config_or_default(str(missing))


def test_a_malformed_yaml_config_is_reported_as_a_cli_error(tmp_path: Path) -> None:
    """PyYAML raises its own hierarchy, not a ValueError, so it needs naming."""
    pytest.importorskip("yaml")
    from quport.cli import _load_config_or_default

    config = tmp_path / "cfg.yaml"
    config.write_text("n_qpus: [unclosed\n", encoding="utf-8")

    with pytest.raises(typer.BadParameter, match="Invalid --config file"):
        _load_config_or_default(str(config))


def test_a_bad_config_exits_without_a_traceback(tmp_path: Path) -> None:
    """End to end, the command must exit as a usage error rather than crash.

    The message itself is asserted above, against the exception: the rendered
    box is wrapped to the console width and coloured when the environment asks
    for it, so matching text in it turns on where the path happens to break.
    """
    config = tmp_path / "cfg.json"
    config.write_text('{"n_qpus": 0}', encoding="utf-8")

    result = CliRunner().invoke(app, ["topology-info", "--config", str(config)])

    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)


def test_input_qasm_loader_reads_what_qiskits_own_exporter_writes(
    tmp_path: Path,
) -> None:
    """``qasm2.dumps`` writes ``sx``, ``swap`` and ``cp``, which qelib1.inc lacks."""
    circuit = QuantumCircuit(3, 3)
    circuit.sx(0)
    circuit.swap(0, 1)
    circuit.cp(0.25, 1, 2)
    circuit.rzz(0.5, 0, 2)
    circuit.measure(range(3), range(3))
    path = tmp_path / "exported.qasm"
    path.write_text(qasm2.dumps(circuit), encoding="utf-8")

    loaded = _load_or_random_circuit(
        input_qasm=str(path), n_logical=None, depth=1, seed=0
    )

    assert dict(loaded.count_ops()) == dict(circuit.count_ops())


def test_input_qasm_loader_reports_a_file_that_is_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / "latin1.qasm"
    path.write_bytes(b"OPENQASM 2.0;\n// caf\xe9\nqreg q[1];\n")

    with pytest.raises(typer.BadParameter, match="Unable to read --input-qasm"):
        _load_or_random_circuit(input_qasm=str(path), n_logical=None, depth=1, seed=0)


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        ('{"routing_method": "stochastic"}', "routing_method 'stochastic'"),
        ('{"layout_method": "noise_adaptive"}', "layout_method 'noise_adaptive'"),
        (
            '{"basis_gates": ["cx", "rz", "sx", "x", "foo"]}',
            "'foo' is not a standard Qiskit gate",
        ),
        (
            '{"basis_gates": ["ccx", "cx", "rz", "sx", "x"]}',
            "'ccx' acts on 3 qubits",
        ),
        (
            '{"basis_gates": ["cx", "rz", "sx", "x", "global_phase"]}',
            "'global_phase' acts on 0 qubits",
        ),
        ('{"basis_gates": ["cx", "rz", "sx", "x", "barrier"]}', "'barrier'"),
    ],
)
def test_transpiler_settings_qiskit_would_refuse_are_reported_at_load(
    tmp_path: Path, contents: str, expected: str
) -> None:
    """Qiskit refuses these too, but only once ``transpile`` runs, after partitioning."""
    from quport.cli import _load_config_or_default

    config = tmp_path / "cfg.json"
    config.write_text(contents, encoding="utf-8")

    with pytest.raises(typer.BadParameter, match=re.escape(expected)):
        _load_config_or_default(str(config))


@pytest.mark.parametrize(
    "contents",
    [
        '{"routing_method": "basic", "layout_method": "dense"}',
        '{"routing_method": "lookahead", "layout_method": "trivial"}',
        '{"basis_gates": ["cz", "rz", "sx", "x", "measure", "reset", "delay"]}',
        '{"basis_gates": ["cx", "rz", "sx", "x", "if_else", "for_loop"]}',
    ],
)
def test_transpiler_settings_qiskit_accepts_load(tmp_path: Path, contents: str) -> None:
    from qiskit import transpile

    from quport.architecture import MultiQPUArchitecture
    from quport.cli import _load_config_or_default

    config = tmp_path / "cfg.json"
    config.write_text(contents, encoding="utf-8")
    cfg = _load_config_or_default(str(config))

    # The check must agree with Qiskit's own, on the coupling map it routes on.
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 2)
    transpile(
        circuit,
        coupling_map=MultiQPUArchitecture(cfg).build_coupling_map(),
        basis_gates=list(cfg.basis_gates),
        layout_method=cfg.layout_method,
        routing_method=cfg.routing_method,
        optimization_level=0,
        seed_transpiler=0,
    )


@pytest.mark.parametrize("nested", [False, True])
def test_qasm3_gate_arguments_follow_declaration_order(
    tmp_path: Path, nested: bool
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit.quantum_info import Operator

    source = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
        "gate arrange(z, spare, a) operand { rx(z) operand; rz(a) operand; }\n"
    )
    if nested:
        source += (
            "gate nested(v, b, spare) operand { arrange(v, spare, b) operand; }\n"
            "qubit q;\nnested(0.25, 0.75, 0.9) q;\n"
        )
    else:
        source += "qubit q;\narrange(0.25, 0.9, 0.75) q;\n"
    path = tmp_path / "gate-order.qasm"
    path.write_text(source, encoding="utf-8")

    expected = QuantumCircuit(1)
    expected.rx(0.25, 0)
    expected.rz(0.75, 0)
    assert Operator(_load_qasm_circuit(str(path))).equiv(Operator(expected))


@pytest.mark.parametrize("in_include", [False, True])
def test_input_qasm_loader_keeps_a_programs_own_gate_definitions(
    tmp_path: Path, in_include: bool
) -> None:
    """Qiskit's legacy gates fill in names the program leaves undefined only.

    Loading them for every name replaced a program's own ``swap`` with a real
    SWAP, and rejected an ``rzz`` defined without a parameter.
    """
    from qiskit.quantum_info import Operator

    definitions = "gate swap a, b { cx a, b; }\ngate rzz a, b { cz a, b; }\n"
    body = "qreg q[3];\nx q[0];\nswap q[0], q[1];\nrzz q[1], q[2];\nsx q[2];\n"
    header = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
    if in_include:
        (tmp_path / "mine.inc").write_text(definitions, encoding="utf-8")
        source = header + 'include "mine.inc";\n' + body
    else:
        source = header + definitions + body
    path = tmp_path / "own.qasm"
    path.write_text(source, encoding="utf-8")

    loaded = _load_or_random_circuit(
        input_qasm=str(path), n_logical=None, depth=1, seed=0
    )

    expected = QuantumCircuit(3)
    expected.x(0)
    expected.cx(0, 1)
    expected.cz(1, 2)
    expected.sx(2)  # still Qiskit's: the program does not define it
    assert Operator(loaded).equiv(Operator(expected))


@pytest.mark.parametrize(
    ("command", "extra"), [("gen-config", "[yaml]"), ("sweep", "[viz]")]
)
def test_help_keeps_the_bracketed_extras_names(command: str, extra: str) -> None:
    """Rich read ``quport[yaml]`` as markup and printed ``quport``."""
    result = CliRunner().invoke(app, [command, "--help"], env={"COLUMNS": "200"})

    assert result.exit_code == 0
    assert extra in result.output


def test_a_qasm_programs_own_gates_survive_compilation(tmp_path: Path) -> None:
    """Loading kept them, but basis translation swapped in Qiskit's by name."""
    from qiskit.quantum_info import Operator

    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    path = tmp_path / "own.qasm"
    path.write_text(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
        "gate swap a, b { cx a, b; }\ngate rzz a, b { cz a, b; }\n"
        "qreg q[3];\nx q[0];\nswap q[0], q[1];\nrzz q[1], q[2];\n",
        encoding="utf-8",
    )
    loaded = _load_or_random_circuit(
        input_qasm=str(path), n_logical=None, depth=1, seed=0
    )
    result = compile_distributed(
        loaded,
        MultiQPUConfig(n_qpus=3, compute_qubits_per_qpu=1, comm_qubits_per_qpu=1),
        seed=0,
    )

    expected = QuantumCircuit(3)
    expected.x(0)
    expected.cx(0, 1)
    expected.cz(1, 2)
    assert not result.basis_circuit.parameters
    assert Operator(result.basis_circuit).equiv(Operator(expected))


def test_an_opaque_standard_gate_reads_as_qiskits_gate(tmp_path: Path) -> None:
    """``opaque sx a;`` declares a native gate and supplies no definition, so
    there is nothing of the program's own to keep; it loaded as a bodiless
    custom ``sx`` that every pipeline then refused."""
    from qiskit.circuit.library import SXGate

    path = tmp_path / "native.qasm"
    path.write_text(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nopaque sx a;\n'
        "qreg q[2];\nsx q[0];\ncx q[0], q[1];\n",
        encoding="utf-8",
    )
    config = tmp_path / "cfg.json"
    config.write_text(
        json.dumps(
            {"n_qpus": 1, "compute_qubits_per_qpu": 2, "comm_qubits_per_qpu": 0}
        ),
        encoding="utf-8",
    )

    loaded = _load_or_random_circuit(
        input_qasm=str(path), n_logical=None, depth=1, seed=0
    )

    assert isinstance(loaded.data[0].operation, SXGate)
    _run(["map", "--input-qasm", str(path), "--config", str(config)])


@pytest.mark.parametrize(
    ("declaration", "statement", "expected"),
    [
        ("opaque ecr a, b;", "ecr q[0], q[1];", "ecr"),
        ("opaque ecr()a, b,;", "ecr q[0], q[1];", "ecr"),
        ("opaque rzx(theta) a, b;", "rzx(0.3) q[0], q[1];", "rzx"),
        ("opaque rzx(theta,) a, // operands\n b;", "rzx(0.3) q[0], q[1];", "rzx"),
    ],
)
def test_an_opaque_standard_gate_outside_the_legacy_table_reads_as_qiskits(
    tmp_path: Path, declaration: str, statement: str, expected: str
) -> None:
    """Qiskit's legacy table lacks ``ecr``, so ``opaque ecr`` loaded as a
    bodiless custom gate that every pipeline refused."""
    from qiskit.circuit.library import get_standard_gate_name_mapping

    path = tmp_path / "native.qasm"
    path.write_text(
        f'OPENQASM 2.0;\ninclude "qelib1.inc";\n{declaration}\nqreg q[2];\n'
        f"{statement}\n",
        encoding="utf-8",
    )
    config = tmp_path / "cfg.json"
    config.write_text(
        json.dumps(
            {"n_qpus": 1, "compute_qubits_per_qpu": 2, "comm_qubits_per_qpu": 0}
        ),
        encoding="utf-8",
    )

    loaded = _load_or_random_circuit(
        input_qasm=str(path), n_logical=None, depth=1, seed=0
    )

    operation = loaded.data[0].operation
    assert isinstance(operation, type(get_standard_gate_name_mapping()[expected]))
    _run(["map", "--input-qasm", str(path), "--config", str(config)])


def test_an_opaque_gate_with_another_signature_stays_custom(tmp_path: Path) -> None:
    path = tmp_path / "odd.qasm"
    path.write_text(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nopaque ecr a;\nqreg q[1];\necr q[0];\n',
        encoding="utf-8",
    )

    loaded = _load_or_random_circuit(
        input_qasm=str(path), n_logical=None, depth=1, seed=0
    )

    assert loaded.data[0].operation.definition is None


@pytest.mark.parametrize("separator", [" ", ""], ids=["separated", "adjacent"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"], ids=["plain", "bom"])
def test_qasm2_include_names_do_not_declare_gates_or_start_comments(
    tmp_path: Path, separator: str, encoding: str
) -> None:
    from qiskit.circuit.library import SXGate
    from qiskit.quantum_info import Operator

    (tmp_path / "gates").mkdir()
    library = tmp_path / "gates" / "report gate sx.inc"
    library.write_text("gate swap a, b { CX a, b; }\n", encoding=encoding)
    source = tmp_path / "source.qasm"
    source.write_text(
        f'OPENQASM 2.0;\ninclude{separator}"gates//report gate sx.inc";\n'
        "qreg q[2];\nsx q[0];\nswap q[0], q[1];\n",
        encoding="utf-8",
    )

    includes: list[Path] = []
    loaded = _load_qasm_circuit(str(source), include_files=includes)
    expected = QuantumCircuit(2)
    expected.sx(0)
    expected.cx(0, 1)
    assert isinstance(loaded.data[0].operation, SXGate)
    assert Operator(loaded).equiv(Operator(expected))
    assert includes == [library]


def test_qasm2_loads_parameterized_gates_from_nested_includes(tmp_path: Path) -> None:
    from qiskit.quantum_info import Operator

    (tmp_path / "rotations.inc").write_text(
        '// include "not-a-file.inc";\ngate rotate(t) a { rx(t*t) a; }\n',
        encoding="utf-8",
    )
    (tmp_path / "library.inc").write_text(
        'include "rotations.inc"; gate wrapped(t) a { rotate(t) a; }\n',
        encoding="utf-8",
    )
    source = tmp_path / "source.qasm"
    code = (
        'OPENQASM 2.0; include "qelib1.inc"; include "library.inc"; '
        "qreg q[2]; wrapped(0.5) q[0]; wrapped(0.75) q[1];"
    )
    source.write_text(code, encoding="utf-8")
    includes: list[Path] = []
    loaded = _load_qasm_circuit(str(source), include_files=includes)

    expected = QuantumCircuit(2)
    expected.rx(0.25, 0)
    expected.rx(0.5625, 1)
    assert Operator(loaded).equiv(Operator(expected))
    assert includes == [tmp_path / "library.inc", tmp_path / "rotations.inc"]

    source.write_text(code.replace("wrapped(0.75)", "wrapped(1e308)"), encoding="utf-8")
    with pytest.raises(
        typer.BadParameter, match="numeric values for 'rx' must be finite"
    ):
        _load_qasm_circuit(str(source))


def test_qasm2_does_not_expand_an_include_inside_a_gate(tmp_path: Path) -> None:
    (tmp_path / "body.inc").write_text("rx(0.5) a;\n", encoding="utf-8")
    source = tmp_path / "source.qasm"
    source.write_text(
        'OPENQASM 2.0; include "qelib1.inc"; gate custom a { include "body.inc"; } '
        "qreg q[1]; custom q[0];",
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 2"):
        _load_qasm_circuit(str(source))


def test_qasm2_scans_deep_include_chains(tmp_path: Path) -> None:
    from quport.cli import _qasm2_declarations

    for index in range(1049):
        (tmp_path / f"{index}.inc").write_text(
            f'include "{index + 1}.inc";\n', encoding="utf-8"
        )
    (tmp_path / "1049.inc").write_text(
        "gate sx a { U(0,0,0) a; }\nopaque ecr a,b;\n", encoding="utf-8"
    )
    includes: dict[str, Path] = {}

    defined, opaque = _qasm2_declarations(
        'OPENQASM 2.0; include "0.inc";', (str(tmp_path),), includes
    )

    assert defined == {"sx": "gate"}
    assert opaque == {"ecr": (0, 2)}
    assert len(includes) == 1050


@pytest.mark.parametrize(
    "program",
    [
        "OPENQASM 2.0; qreg sx[1]; U(0,0,0) sx[0];",
        "OPENQASM 2.0; qreg q[1]; creg swap[1]; measure q[0] -> swap[0];",
    ],
    ids=["quantum-register", "classical-register"],
)
def test_qasm2_keeps_register_names_used_by_legacy_gates(
    tmp_path: Path, program: str
) -> None:
    source = tmp_path / "source.qasm"
    source.write_text(program, encoding="utf-8")
    config = tmp_path / "config.json"
    _write_small_config(config)
    out = tmp_path / "mapped.qasm"

    loaded = _load_or_random_circuit(
        input_qasm=str(source), n_logical=None, depth=0, seed=0
    )
    assert loaded == qasm2.loads(program)
    _run(
        ["map", "--input-qasm", str(source), "--config", str(config), "--out", str(out)]
    )
    assert out.read_text(encoding="utf-8").startswith("OPENQASM 3.0;")


def test_qasm2_reader_preserves_legacy_math_functions(tmp_path: Path) -> None:
    source = tmp_path / "functions.qasm"
    program = (
        'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; '
        "rx(asin(0.4) + acos(0.2) + atan(0.1)) q[0];"
    )
    source.write_text(program, encoding="utf-8")

    loaded = _load_or_random_circuit(
        input_qasm=str(source), n_logical=None, depth=0, seed=0
    )

    assert loaded == QuantumCircuit.from_qasm_str(program)


@pytest.mark.parametrize("guard", ["", "if (c == 1) "], ids=["direct", "conditional"])
def test_qasm2_rejects_nonfinite_values_inside_called_gates(
    tmp_path: Path, guard: str
) -> None:
    source = tmp_path / "source.qasm"
    source.write_text(
        'OPENQASM 2.0; include "qelib1.inc"; '
        "gate rotate(t) a { rx(t*t) a; } gate wrapped(t) a { rotate(t) a; } "
        f"qreg q[2]; creg c[1]; wrapped(2) q[0]; {guard}wrapped(1e308) q[1];",
        encoding="utf-8",
    )
    destination = tmp_path / "mapped.qasm"
    destination.write_bytes(b"previous output")

    result = CliRunner().invoke(
        app, ["map", "--input-qasm", str(source), "--out", str(destination)]
    )

    assert result.exit_code == 2, result.output
    output = _diagnostic_text(result.output)
    assert "Unable to parse OpenQASM 2" in output
    assert "numeric values for 'rx' must be finite" in output
    assert destination.read_bytes() == b"previous output"


def test_qasm2_reader_does_not_reserve_legacy_function_names(tmp_path: Path) -> None:
    source = tmp_path / "source.qasm"
    program = "OPENQASM 2.0; gate asin a { U(0,0,0) a; } qreg q[1]; asin q[0];"
    source.write_text(program, encoding="utf-8")

    loaded = _load_or_random_circuit(
        input_qasm=str(source), n_logical=None, depth=0, seed=0
    )

    assert loaded == qasm2.loads(program)


@pytest.mark.parametrize(
    ("definition", "body"),
    [
        (
            "gate asin a { U(pi,0,pi) a; }",
            "qreg q[1]; asin q[0]; rx(atan(0.125)) q[0];",
        ),
        ("opaque asin a;", "qreg q[1]; rx(atan(0.125)) q[0];"),
        ("creg asin[1];", "qreg q[1]; rx(atan(0.125)) q[0];"),
        ("qreg asin[1];", "rx(atan(0.125)) asin[0];"),
    ],
    ids=["declared-gate", "opaque-gate", "classical-register", "quantum-register"],
)
def test_qasm2_legacy_math_respects_names_declared_in_include_files(
    tmp_path: Path, definition: str, body: str
) -> None:
    from math import atan

    (tmp_path / "definitions.inc").write_text(definition, encoding="utf-8")
    source = tmp_path / "source.qasm"
    source.write_text(
        'OPENQASM 2.0; include "qelib1.inc"; include "definitions.inc"; ' + body,
        encoding="utf-8",
    )

    loaded = _load_qasm_circuit(str(source))

    assert loaded.data[-1].operation.name == "rx"
    assert loaded.data[-1].operation.params == pytest.approx([atan(0.125)])
    if definition.startswith("gate"):
        assert loaded.data[0].operation.name == "asin"
        assert loaded.data[0].operation.definition is not None


def test_an_opaque_legacy_gate_with_another_signature_stays_custom(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.qasm"
    source.write_text(
        "OPENQASM 2.0; opaque sx(a) q; qreg q[1]; sx(0.3) q[0];",
        encoding="utf-8",
    )

    loaded = _load_or_random_circuit(
        input_qasm=str(source), n_logical=None, depth=0, seed=0
    )

    operation = loaded.data[0].operation
    assert operation.name == "sx"
    assert operation.params == [0.3]
    assert operation.definition is None


def test_qasm2_explains_a_qiskit_custom_store_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.qasm"
    source.write_text(
        "OPENQASM 2.0; gate store a { U(0, 0, 0) a; } qreg q[1]; store q[0];",
        encoding="utf-8",
    )

    def reject_custom_store(*args: object, **kwargs: object) -> QuantumCircuit:
        raise IndexError("list index out of range")

    monkeypatch.setattr(qasm2, "loads", reject_custom_store)
    result = CliRunner().invoke(app, ["map", "--input-qasm", str(source)])

    assert result.exit_code == 2, result.output
    assert "custom gate named 'store'" in " ".join(result.output.split())


@pytest.mark.parametrize("command", ["split", "compile-dist"])
def test_a_rerun_on_fewer_qpus_leaves_no_stale_programs(
    tmp_path: Path, command: str
) -> None:
    """A program written by an earlier run for a QPU the new run lacks was left
    beside the new bundle, where a consumer globbing the names would read it."""
    suffix = "_routed" if command == "compile-dist" else ""
    out_dir = tmp_path / "bundle"
    out_dir.mkdir()
    unrelated = {
        "notes.txt": b"mine",
        "qpu_00.qasm": b"external numbered program",
        "qpu_\u0662.qasm": b"external program with a Unicode digit",
    }
    for name, content in unrelated.items():
        (out_dir / name).write_bytes(content)
    for n_qpus in (3, 2):
        config = tmp_path / f"cfg{n_qpus}.json"
        config.write_text(
            json.dumps(
                {
                    "n_qpus": n_qpus,
                    "compute_qubits_per_qpu": 2,
                    "comm_qubits_per_qpu": 1,
                }
            ),
            encoding="utf-8",
        )
        _run(
            [
                command,
                "--n-logical",
                "4",
                "--depth",
                "3",
                "--seed",
                "0",
                "--config",
                str(config),
                "--out-dir",
                str(out_dir),
            ]
        )
    assert {path.name for path in out_dir.glob("qpu_*.qasm")} == {
        f"qpu_0{suffix}.qasm",
        f"qpu_1{suffix}.qasm",
        "qpu_00.qasm",
        "qpu_\u0662.qasm",
    }
    assert {name: (out_dir / name).read_bytes() for name in unrelated} == unrelated


@pytest.mark.parametrize(
    "args",
    [
        ["map", "--n-logical", "4", "--strategy", "bogus"],
        ["migrate", "--n-logical", "6", "--depth", "4", "--windows", "0"],
        ["migrate", "--n-logical", "6", "--depth", "4", "--migration-cost", "-1"],
        ["bench", "--n-logical", "4", "--trials", "-1", "--out", "r.csv"],
        ["bench", "--n-logical", "4", "--strategies", "baseline,nope"],
        ["map", "--n-logical", "20"],
        ["optimal", "--n-logical", "6", "--depth", "4", "--max-nodes", "0"],
        ["map", "--n-logical", "4", "--depth", "-1"],
        ["map", "--n-logical", "4", "--seed", "-1"],
        ["compile-dist", "--n-logical", "4", "--temporal-decay", "0"],
        ["compile-dist", "--n-logical", "4", "--temporal-decay", "nan"],
        [
            "compile-dist",
            "--n-logical",
            "4",
            "--temporal-decay",
            "1.00000000000000000001",
        ],
        ["map", "--n-logical", "4", "--depth", "2", "--out", "."],
    ],
    ids=[
        "strategy",
        "windows",
        "migration-cost",
        "trials",
        "strategies",
        "too-wide",
        "max-nodes",
        "depth",
        "seed",
        "temporal-decay",
        "temporal-decay-nan",
        "temporal-decay-rounds-to-one",
        "out-directory",
    ],
)
def test_a_bad_option_is_a_usage_error_not_a_traceback(
    args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """These reached the library and came back as tracebacks, some only after
    a whole compile; optimal blamed its cut objective for a bad --max-nodes."""
    config = tmp_path / "small.json"
    config.write_text(
        '{"n_qpus": 4, "compute_qubits_per_qpu": 2, "comm_qubits_per_qpu": 1}',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, [*args, "--config", str(config)])

    assert result.exit_code == 2, result.output
    assert isinstance(result.exception, SystemExit)


def test_option_checks_name_what_is_wrong() -> None:
    from quport.cli import _checked_strategies, _checked_strategy, _require_room
    from quport.config import MultiQPUConfig

    with pytest.raises(typer.BadParameter, match="must be one of: balanced"):
        _checked_strategy("bogus")
    assert _checked_strategy("tpccap_sa") == "tpccap_sa"
    with pytest.raises(typer.BadParameter, match="nope"):
        _checked_strategies("baseline,nope")
    with pytest.raises(typer.BadParameter, match="duplicate"):
        _checked_strategies("baseline,baseline")
    cfg = MultiQPUConfig(n_qpus=4, compute_qubits_per_qpu=2, comm_qubits_per_qpu=1)
    with pytest.raises(typer.BadParameter, match="20 qubits, more than the 12"):
        _require_room(20, cfg)
    _require_room(12, cfg)


def _small_config(tmp_path: Path) -> Path:
    config = tmp_path / "cfg.json"
    config.write_text(
        '{"n_qpus": 3, "compute_qubits_per_qpu": 2, "comm_qubits_per_qpu": 1}',
        encoding="utf-8",
    )
    return config


@pytest.mark.parametrize(
    "order", [("compile-dist", "split"), ("split", "compile-dist")]
)
def test_split_and_compile_dist_into_one_directory_leave_one_bundle(
    tmp_path: Path, order: tuple[str, str]
) -> None:
    """Each command removed only its own kind of program, so the other's stayed
    beside a manifest that no longer described them, and split left
    compile-dist's schedule summaries contradicting its own manifest."""
    config = _small_config(tmp_path)
    out_dir = tmp_path / "bundle"
    for command in order:
        _run(
            [
                command,
                "--n-logical",
                "5",
                "--depth",
                "4",
                "--config",
                str(config),
                "--out-dir",
                str(out_dir),
            ]
        )

    names = sorted(path.name for path in out_dir.iterdir())
    if order[-1] == "split":
        assert names == [
            "layout.json",
            "qpu_0.qasm",
            "qpu_1.qasm",
            "qpu_2.qasm",
            "remote_ops.json",
        ]
    else:
        assert not any(re.fullmatch(r"qpu_\d+\.qasm", name) for name in names)
        assert {"schedule.json", "schedule_trace.json"} <= set(names)


@pytest.mark.parametrize(
    ("command", "name"),
    [
        ("split", "qpu_0.qasm"),
        ("split", "qpu_9.qasm"),
        ("compile-dist", "qpu_9_routed.qasm"),
        ("split", "schedule.json"),
    ],
)
def test_an_input_named_like_a_bundle_file_is_refused(
    tmp_path: Path, command: str, name: str
) -> None:
    """The input sat in the output directory under a bundle file's name: it
    was deleted as a stale program, overwritten by the program it was named
    like, or kept beside the bundle and read as a program of a QPU it lacks."""
    circuit = QuantumCircuit(4, 4)
    circuit.h(0)
    circuit.cx(0, 3)
    circuit.measure(range(4), range(4))
    source = tmp_path / name
    source.write_text(qasm2.dumps(circuit), encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            command,
            "--input-qasm",
            str(source),
            "--config",
            str(_small_config(tmp_path)),
            "--out-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 2, result.output
    assert source.read_text(encoding="utf-8") == qasm2.dumps(circuit)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cfg.json", name]


@pytest.mark.parametrize("command", ["split", "compile-dist"])
def test_the_bundle_records_where_each_input_qubit_ends(
    tmp_path: Path, command: str
) -> None:
    """No file recorded the layout, so a reader of the files alone could not
    tell which physical qubit ends up holding which input qubit: on a line,
    routing permutes them, and the state read off the programs was wrong."""
    from qiskit.quantum_info import Statevector

    from quport.architecture import MultiQPUArchitecture
    from quport.compiler import compile_distributed
    from quport.config import LatencyModel, MultiQPUConfig, load_config
    from quport.distributed import reassemble_distributed_program, split_into_qpus
    from quport.pipeline import map_and_transpile

    circuit = QuantumCircuit(5)
    circuit.h(0)
    for target in range(1, 5):
        circuit.cx(target - 1, target)
        circuit.ry(0.3 * target, target)
    # Triangles, which no line embeds, so local routing has to move qubits.
    for a, b, c in ((0, 1, 2), (2, 3, 4)):
        circuit.cx(a, b)
        circuit.cx(b, c)
        circuit.cx(c, a)
    source = tmp_path / "input.qasm"
    source.write_text(qasm2.dumps(circuit), encoding="utf-8")
    config = tmp_path / "cfg.json"
    config.write_text(
        json.dumps(
            {
                "n_qpus": 2,
                "compute_qubits_per_qpu": 3,
                "comm_qubits_per_qpu": 1,
                "intra_topology": "line",
                "optimization_level": 1,
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "bundle"
    _run(
        [
            command,
            "--input-qasm",
            str(source),
            "--config",
            str(config),
            "--seed",
            "0",
            "--out-dir",
            str(out_dir),
        ]
    )
    layout = json.loads((out_dir / "layout.json").read_text(encoding="utf-8"))

    cfg = load_config(str(config))
    arch = MultiQPUArchitecture(cfg)
    loaded = qasm2.loads(source.read_text(encoding="utf-8"))
    if command == "split":
        mapped = map_and_transpile(
            loaded, cfg, latency=LatencyModel(), seed=0, strategy="tpccap"
        ).mapped_circuit
        program = split_into_qpus(mapped, arch)
        merged = reassemble_distributed_program(
            mapped, program.local_circuits, program.remote_ops, arch
        )
    else:
        result = compile_distributed(
            loaded, cfg, latency=LatencyModel(), seed=0, strategy="tpccap_sa"
        )
        merged = reassemble_distributed_program(
            result.physical_circuit,
            result.local_routed,
            result.routed_remote_ops,
            arch,
            restore_layout=False,
        )

    assert len(layout["initial_layout"]) == len(layout["final_layout"]) == 5
    assert layout["initial_layout"] != layout["final_layout"]
    if command == "split":
        assert layout["routing_permutation"] == list(range(arch.n_phys))
    else:
        assert layout["final_layout"] == [
            layout["routing_permutation"][physical]
            for physical in layout["initial_layout"]
        ]
    expected = QuantumCircuit(merged.num_qubits)
    expected.compose(circuit, qubits=layout["final_layout"], inplace=True)
    assert Statevector(merged).equiv(Statevector(expected))


def test_routed_bundle_restores_physical_layout_from_files(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3
    from qiskit.quantum_info import Operator

    from quport.architecture import MultiQPUArchitecture
    from quport.compiler import compile_distributed
    from quport.config import load_config
    from quport.distributed import RemoteOp, qasm3_text, reassemble_distributed_program
    from quport.protocol import verify_distributed_program

    circuit = QuantumCircuit(6)
    circuit.h(0)
    for root in (0, 3):
        for _ in range(3):
            circuit.cx(root, root + 1)
            circuit.cx(root + 1, root + 2)
            circuit.cx(root + 2, root)
        for qubit in range(root, root + 3):
            circuit.ry(0.3 + qubit / 10, qubit)
    circuit.cx(2, 3)
    source = tmp_path / "input.qasm"
    source.write_text(qasm2.dumps(circuit), encoding="utf-8")
    config = tmp_path / "cfg.json"
    config.write_text(
        json.dumps(
            {
                "n_qpus": 2,
                "compute_qubits_per_qpu": 3,
                "comm_qubits_per_qpu": 1,
                "intra_topology": "line",
                "optimization_level": 1,
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "bundle"
    _run(
        [
            "compile-dist",
            "--input-qasm",
            str(source),
            "--config",
            str(config),
            "--seed",
            "0",
            "--out-dir",
            str(out_dir),
        ]
    )
    cfg = load_config(str(config))
    arch = MultiQPUArchitecture(cfg)
    original = qasm2.loads(source.read_text(encoding="utf-8"))
    mapped = compile_distributed(original, cfg, seed=0).physical_circuit
    reloaded_mapped = qasm3.loads(qasm3_text(mapped))
    reloaded = {
        qpu: qasm3.loads(
            (out_dir / f"qpu_{qpu}_routed.qasm").read_text(encoding="utf-8")
        )
        for qpu in range(cfg.n_qpus)
    }
    manifest = json.loads((out_dir / "remote_ops.json").read_text(encoding="utf-8"))
    assert len(manifest) == 1
    remote_ops = [
        RemoteOp(
            **{
                **entry,
                "operands": [(item["qpu"], item["phys"]) for item in entry["operands"]],
                "markers": [(item["qpu"], item["marker"]) for item in entry["markers"]],
            }
        )
        for entry in manifest
    ]
    layout = json.loads((out_dir / "layout.json").read_text(encoding="utf-8"))
    permutation = layout["routing_permutation"]
    ancillas = set(range(arch.n_phys)) - set(layout["initial_layout"])
    assert any(permutation[phys] != phys for phys in ancillas)
    uncorrected = reassemble_distributed_program(
        reloaded_mapped, reloaded, remote_ops, arch
    )
    restored = reassemble_distributed_program(
        reloaded_mapped, reloaded, remote_ops, arch, routing_permutation=permutation
    )

    assert not Operator(uncorrected).equiv(Operator(mapped))
    assert Operator(restored).equiv(Operator(mapped))
    assert not verify_distributed_program(reloaded_mapped, reloaded, remote_ops, arch)
    assert verify_distributed_program(
        reloaded_mapped, reloaded, remote_ops, arch, routing_permutation=permutation
    )
    with pytest.raises(
        ValueError, match="routing_permutation must name every physical qubit"
    ):
        verify_distributed_program(
            reloaded_mapped,
            reloaded,
            remote_ops,
            arch,
            routing_permutation=permutation[:-1],
        )


def test_a_circuit_with_an_empty_classical_alias_exits_with_a_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from qiskit import QuantumRegister
    from qiskit.circuit import ClassicalRegister, Clbit

    from quport.cli import _qasm3_or_exit

    bits = [Clbit() for _ in range(2)]
    circuit = QuantumCircuit(
        QuantumRegister(1, "q"),
        ClassicalRegister(bits=bits, name="c"),
        ClassicalRegister(bits=bits[:1], name="first"),
        ClassicalRegister(0, "empty"),
    )
    circuit.measure(0, bits[0])

    with pytest.raises(typer.Exit) as raised:
        _qasm3_or_exit(circuit)
    assert raised.value.exit_code == 1
    assert "Cannot write OpenQASM 3" in capsys.readouterr().out


def test_a_circuit_with_a_qiskit_export_error_exits_with_a_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from qiskit.circuit import Instruction

    from quport.cli import _qasm3_or_exit

    circuit = QuantumCircuit(1)
    circuit.append(Instruction("custom_instruction", 1, 0, []), [0])

    with pytest.raises(typer.Exit) as raised:
        _qasm3_or_exit(circuit)

    assert raised.value.exit_code == 1
    assert "Cannot write OpenQASM 3" in capsys.readouterr().out


def test_disconnected_route_ends_with_a_message_not_a_traceback(tmp_path: Path) -> None:
    config = tmp_path / "cfg.json"
    config.write_text(
        json.dumps(
            {"n_qpus": 2, "compute_qubits_per_qpu": 2, "comm_qubits_per_qpu": 0}
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "bundle"
    args = [
        "split",
        "--config",
        str(config),
        "--out-dir",
        str(out_dir),
        "--n-logical",
        "4",
        "--depth",
        "4",
    ]
    result = CliRunner().invoke(app, args)

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit)
    assert "Error:" in result.output


@pytest.mark.parametrize("command", ["split", "compile-dist"])
def test_bundle_commands_keep_a_classical_register_named_q(
    tmp_path: Path, command: str
) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3

    source = tmp_path / "input.qasm"
    source.write_text(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg r[2];\ncreg q[2];\n'
        "h r[0];\nmeasure r[0] -> q[0];\nif(q == 1) x r[1];\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "bundle"
    _run(
        [
            command,
            "--config",
            str(_small_config(tmp_path)),
            "--input-qasm",
            str(source),
            "--out-dir",
            str(out_dir),
        ]
    )
    files = sorted(out_dir.glob("qpu_*.qasm"))
    assert files
    imported = [qasm3.loads(path.read_text(encoding="utf-8")) for path in files]
    assert all(
        (circuit.cregs[0].name, len(circuit.cregs[0])) == ("q", 2)
        for circuit in imported
    )
    conditions = [
        item.operation.condition
        for circuit in imported
        for item in circuit.data
        if item.operation.name == "if_else"
    ]
    assert [(register.name, value) for register, value in conditions] == [("q", 1)]


@pytest.mark.parametrize(
    "args",
    [
        ["gen-config", "--out"],
        ["bench", "--n-logical", "2", "--trials", "1", "--out"],
        ["sweep", "--n-logical", "2", "--trials", "1", "--out"],
        ["map", "--n-logical", "2", "--out"],
        ["optimal", "--n-logical", "3", "--out"],
        ["migrate", "--n-logical", "3", "--out"],
        ["ebits", "--n-logical", "3", "--out"],
        ["ebits", "--n-logical", "3", "--emit-qasm"],
    ],
    ids=lambda args: "-".join(args[:1] + args[-1:]),
)
def test_a_file_option_naming_a_directory_is_refused_up_front(
    tmp_path: Path, args: list[str]
) -> None:
    """Some commands refused it as a usage error only after all their work,
    and others failed writing, with exit code 1."""
    result = CliRunner().invoke(app, [*args, str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("link", ["input-in-out-dir", "out-dir-name-is-a-link"])
def test_a_symlinked_input_named_like_a_bundle_file_is_refused(
    tmp_path: Path, link: str
) -> None:
    """The check compared the input's resolved directory with its given name,
    so a link inside the output directory, or one pointing into it, passed and
    the input was overwritten."""
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    out_dir = tmp_path / "out"
    data = tmp_path / "data"
    out_dir.mkdir()
    data.mkdir()
    if link == "input-in-out-dir":
        real = data / "c.qasm"
        real.write_text(qasm2.dumps(circuit), encoding="utf-8")
        given = out_dir / "qpu_0.qasm"
        given.symlink_to(real)
    else:
        real = out_dir / "qpu_0.qasm"
        real.write_text(qasm2.dumps(circuit), encoding="utf-8")
        given = data / "c.qasm"
        given.symlink_to(real)

    result = CliRunner().invoke(
        app,
        [
            "split",
            "--input-qasm",
            str(given),
            "--config",
            str(_small_config(tmp_path)),
            "--out-dir",
            str(out_dir),
        ],
    )

    assert result.exit_code == 2, result.output
    assert real.read_text(encoding="utf-8") == qasm2.dumps(circuit)


@pytest.mark.parametrize("link", ["symlink", "hard-link"])
def test_a_bundle_file_linked_to_the_input_is_refused(
    tmp_path: Path, link: str
) -> None:
    """Only the input's own name and resolved path were checked, so a bundle
    file already in the output directory that links to the input passed, and
    writing the bundle wrote over the input through it."""
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    out_dir = tmp_path / "out"
    data = tmp_path / "data"
    out_dir.mkdir()
    data.mkdir()
    source = data / "c.qasm"
    source.write_text(qasm2.dumps(circuit), encoding="utf-8")
    entry = out_dir / "qpu_0.qasm"
    if link == "symlink":
        entry.symlink_to(source)
    else:
        entry.hardlink_to(source)

    result = CliRunner().invoke(
        app,
        [
            "split",
            "--input-qasm",
            str(source),
            "--config",
            str(_small_config(tmp_path)),
            "--out-dir",
            str(out_dir),
        ],
    )

    assert result.exit_code == 2, result.output
    assert source.read_text(encoding="utf-8") == qasm2.dumps(circuit)


@pytest.mark.parametrize(
    ("command", "output_option", "include_name"),
    [
        ("map", "--out", "library.inc"),
        ("ebits", "--emit-qasm", "library.inc"),
        ("split", "--out-dir", "qpu_0.qasm"),
        ("compile-dist", "--out-dir", "qpu_0_routed.qasm"),
    ],
)
def test_cli_writers_protect_nested_qasm2_includes(
    tmp_path: Path, command: str, output_option: str, include_name: str
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    gate = bundle / include_name
    original = "gate mine a { U(0,0,0) a; }\n"
    gate.write_text(original, encoding="utf-8")
    (tmp_path / "gateway.inc").write_text(
        f'include "bundle/{include_name}";\n', encoding="utf-8"
    )
    source = tmp_path / "main.qasm"
    source.write_text(
        'OPENQASM 2.0; include "gateway.inc"; qreg q[1]; mine q[0];\n',
        encoding="utf-8",
    )
    if output_option == "--out-dir":
        output = bundle
    else:
        output = tmp_path / "alias"
        output.hardlink_to(gate)

    result = CliRunner().invoke(
        app, [command, "--input-qasm", str(source), output_option, str(output)]
    )

    assert result.exit_code == 2, result.output
    assert "--input-qasm include" in _diagnostic_text(result.output)
    assert gate.read_text(encoding="utf-8") == original
    assert list(bundle.iterdir()) == [gate]


@pytest.mark.parametrize("use_alias", [False, True], ids=["direct", "through-alias"])
def test_a_bundle_protects_an_input_reached_through_an_artifact_link(
    tmp_path: Path, use_alias: bool
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    source = data / "input.qasm"
    _write_qasm(source)
    out_dir = tmp_path / "bundle"
    out_dir.mkdir()
    link = out_dir / "qpu_0.qasm"
    link.symlink_to(data, target_is_directory=True)
    path = link / source.name
    if use_alias:
        alias = tmp_path / "alias"
        alias.symlink_to(link, target_is_directory=True)
        path = alias / source.name

    result = CliRunner().invoke(
        app,
        ["split", "--input-qasm", str(path), "--out-dir", str(out_dir)],
    )

    assert result.exit_code == 2, result.output
    assert link.is_symlink()
    assert path.read_bytes() == source.read_bytes()


@pytest.mark.parametrize(
    ("command", "compiler"),
    [("split", "map_and_transpile"), ("compile-dist", "compile_distributed")],
)
@pytest.mark.parametrize(
    ("blocked_name", "message"),
    [
        (".quport-write", "pending recovery"),
        ("layout.json", "bundle artifact path is not a regular file"),
    ],
)
def test_cli_rejects_blocked_bundle_destinations_before_compiling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    compiler: str,
    blocked_name: str,
    message: str,
) -> None:
    out = tmp_path / "bundle"
    blocker = out / blocked_name
    blocker.mkdir(parents=True)
    saved = blocker / "saved.txt"
    saved.write_bytes(b"keep this data")

    def unexpected_compile(*args: object, **kwargs: object) -> None:
        pytest.fail("the command should discover the output blocker before compiling")

    monkeypatch.setattr(f"quport.cli.{compiler}", unexpected_compile)
    result = CliRunner().invoke(
        app, [command, "--n-logical", "1", "--out-dir", str(out)]
    )

    assert result.exit_code == 1, result.output
    assert message in " ".join(result.output.split())
    assert list(out.iterdir()) == [blocker]
    assert saved.read_bytes() == b"keep this data"


@pytest.mark.parametrize("command", ["split", "compile-dist"])
def test_a_config_named_like_a_bundle_file_is_refused(
    tmp_path: Path, command: str
) -> None:
    config = tmp_path / "schedule.json"
    _write_small_config(config)
    original = config.read_bytes()

    result = CliRunner().invoke(
        app,
        [
            command,
            "--n-logical",
            "2",
            "--config",
            str(config),
            "--out-dir",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 2, result.output
    assert config.read_bytes() == original
    assert list(tmp_path.iterdir()) == [config]


@pytest.mark.parametrize(
    ("command", "output_option", "input_option"),
    [
        ("map", "--out", "--input-qasm"),
        ("optimal", "--out", "--input-qasm"),
        ("migrate", "--out", "--input-qasm"),
        ("ebits", "--out", "--input-qasm"),
        ("ebits", "--emit-qasm", "--input-qasm"),
        ("bench", "--out", "--config"),
    ],
)
def test_a_single_file_output_cannot_replace_an_input(
    tmp_path: Path, command: str, output_option: str, input_option: str
) -> None:
    if input_option == "--config":
        source = tmp_path / "config.json"
        _write_small_config(source)
        options = ["--n-logical", "2"]
    else:
        source = tmp_path / "input.qasm"
        _write_qasm(source)
        options = []
    original = source.read_bytes()
    output = tmp_path / "output"
    output.hardlink_to(source)

    result = CliRunner().invoke(
        app, [command, *options, input_option, str(source), output_option, str(output)]
    )

    assert result.exit_code == 2, result.output
    assert source.read_bytes() == output.read_bytes() == original


def test_compile_dist_preserves_the_bundle_when_a_schedule_audit_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "bundle"
    args = [
        "compile-dist",
        "--n-logical",
        "2",
        "--depth",
        "1",
        "--config",
        str(_small_config(tmp_path)),
        "--out-dir",
        str(out),
    ]
    _run(args)
    original = {path.name: path.read_bytes() for path in out.iterdir()}
    monkeypatch.setattr(
        "quport.cli.audit_entanglement_schedule", lambda *args, **kwargs: ["broken"]
    )

    result = CliRunner().invoke(app, [*args, "--depth", "2"])

    assert result.exit_code == 1, result.output
    assert "Entanglement schedule is inconsistent" in result.output
    assert {path.name: path.read_bytes() for path in out.iterdir()} == original


@pytest.mark.parametrize("command", ["split", "compile-dist"])
def test_cli_preserves_the_bundle_when_a_remote_marker_is_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    from dataclasses import replace

    from quport import cli, distributed

    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cx(0, 2)
    circuit.cx(1, 2)
    source = tmp_path / "input.qasm"
    source.write_text(qasm2.dumps(circuit), encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "n_qpus": 2,
                "compute_qubits_per_qpu": 1,
                "comm_qubits_per_qpu": 1,
                "optimization_level": 0,
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "bundle"
    args = [
        command,
        "--input-qasm",
        str(source),
        "--config",
        str(config),
        "--out-dir",
        str(out),
    ]
    _run(args)
    original = {path.name: path.read_bytes() for path in out.iterdir()}

    def with_stale_marker(operations):
        operation, *rest = operations
        position = operation.qpu0_marker + len(operations) + 1
        return [
            replace(
                operation,
                qpu0_marker=position,
                markers=tuple(
                    (qpu, position if qpu == operation.qpu0 else marker)
                    for qpu, marker in operation.markers
                ),
            ),
            *rest,
        ]

    if command == "split":
        make_program = distributed.split_into_qpus

        def split_with_stale_marker(*args, **kwargs):
            program = make_program(*args, **kwargs)
            return replace(program, remote_ops=with_stale_marker(program.remote_ops))

        monkeypatch.setattr(distributed, "split_into_qpus", split_with_stale_marker)
    else:
        compile_program = cli.compile_distributed

        def compile_with_stale_marker(*args, **kwargs):
            result = compile_program(*args, **kwargs)
            return replace(
                result, routed_remote_ops=with_stale_marker(result.routed_remote_ops)
            )

        monkeypatch.setattr(cli, "compile_distributed", compile_with_stale_marker)

    failed = CliRunner().invoke(app, args)

    assert failed.exit_code == 1, failed.output
    assert "references missing marker" in failed.output
    assert {path.name: path.read_bytes() for path in out.iterdir()} == original


def test_ebits_preserves_outputs_when_verification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = tmp_path / "plan.json"
    program = tmp_path / "protocol.qasm"
    plan.write_text("previous plan", encoding="utf-8")
    program.write_text("previous program", encoding="utf-8")
    monkeypatch.setattr(
        "quport.protocol.verify_telegate_equivalence", lambda *args: False
    )

    result = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--verify",
            "--out",
            str(plan),
            "--emit-qasm",
            str(program),
        ],
    )

    assert result.exit_code == 1, result.output
    assert "Verification failed" in result.output
    assert plan.read_text(encoding="utf-8") == "previous plan"
    assert program.read_text(encoding="utf-8") == "previous program"


@pytest.mark.parametrize("kind", ["regular", "symlink", "hardlink"])
def test_ebits_preserves_the_plan_when_its_companion_cannot_be_opened(
    tmp_path: Path, kind: str
) -> None:
    plan = tmp_path / "plan.json"
    program = tmp_path / "protocol.qasm"
    target = program if kind == "regular" else tmp_path / "target.qasm"
    plan.write_bytes(b"previous plan")
    target.write_bytes(b"previous program")
    try:
        if kind == "symlink":
            program.symlink_to(target.name)
        elif kind == "hardlink":
            program.hardlink_to(target)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support {kind}: {exc}")

    target.chmod(0o444)
    try:
        try:
            descriptor = os.open(program, os.O_WRONLY)
        except PermissionError:
            pass
        else:
            os.close(descriptor)
            pytest.skip("the effective user can write read-only files")
        failed = CliRunner().invoke(
            app,
            [
                "ebits",
                "--n-logical",
                "2",
                "--depth",
                "1",
                "--out",
                str(plan),
                "--emit-qasm",
                str(program),
            ],
        )
    finally:
        target.chmod(0o644)

    assert failed.exit_code == 1, failed.output
    assert plan.read_bytes() == b"previous plan"
    assert target.read_bytes() == b"previous program"
    assert program.samefile(target)


@pytest.mark.parametrize(
    "kind", ["regular", "absent", "symlink", "hardlink", "dangling"]
)
def test_ebits_restores_the_plan_if_final_companion_publication_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    plan = tmp_path / "plan.json"
    program = tmp_path / "protocol.qasm"
    known_plan = kind not in {"absent", "dangling"}
    target = plan if kind in {"regular", "absent"} else tmp_path / "target.json"
    if known_plan:
        target.write_bytes(b"previous plan")
    program.write_bytes(b"previous program")
    try:
        if kind in {"symlink", "dangling"}:
            plan.symlink_to(target.name)
        elif kind == "hardlink":
            plan.hardlink_to(target)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support {kind}: {exc}")

    before = set(tmp_path.iterdir())
    original_replace = Path.replace

    def fail_to_publish(source: Path, destination: Path) -> Path:
        if destination == program:
            raise OSError("could not publish companion program")
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", fail_to_publish)
    failed = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(plan),
            "--emit-qasm",
            str(program),
        ],
    )

    assert failed.exit_code == 1, failed.output
    assert "could not publish companion program" in failed.output
    assert set(tmp_path.iterdir()) == before
    if known_plan:
        assert target.read_bytes() == b"previous plan"
        assert plan.samefile(target)
    else:
        assert not target.exists()
    if kind in {"symlink", "dangling"}:
        assert plan.is_symlink()
    assert program.read_bytes() == b"previous program"


@pytest.mark.parametrize("change", ["edit-in-place", "replace-with-same-bytes"])
def test_ebits_does_not_restore_over_a_changed_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    plan = tmp_path / "plan.json"
    program = tmp_path / "protocol.qasm"
    plan.write_bytes(b"previous plan")
    program.write_bytes(b"previous program")
    replaced = Path.replace
    concurrent_contents = b""

    def change_plan_and_fail(source: Path, destination: Path) -> Path:
        nonlocal concurrent_contents
        if destination == program:
            if change == "edit-in-place":
                concurrent_contents = b"edited plan"
                plan.write_bytes(concurrent_contents)
            else:
                concurrent_contents = plan.read_bytes()
                newer = tmp_path / "other-plan.json"
                newer.write_bytes(concurrent_contents)
                replaced(newer, plan)
            raise OSError("could not publish companion program")
        return replaced(source, destination)

    monkeypatch.setattr(Path, "replace", change_plan_and_fail)
    failed = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(plan),
            "--emit-qasm",
            str(program),
        ],
    )

    assert failed.exit_code == 1, failed.output
    assert "could not publish companion program" in failed.output
    assert "the output changed before rollback" in " ".join(failed.output.split())
    assert plan.read_bytes() == concurrent_contents
    assert program.read_bytes() == b"previous program"
    (backup,) = tmp_path.glob(".quport-rollback-*/plan.json")
    assert backup.read_bytes() == b"previous plan"


@pytest.mark.parametrize("companion_fails", [False, True], ids=["cleanup", "rollback"])
def test_ebits_ignores_a_replacement_backup_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, companion_fails: bool
) -> None:
    plan = tmp_path / "plan.json"
    program = tmp_path / "protocol.qasm"
    plan.write_bytes(b"previous plan")
    program.write_bytes(b"previous program")
    moved = tmp_path / "moved"
    replace = Path.replace

    def replace_backup_directory(source: Path, destination: Path) -> Path:
        if destination == program:
            (backup,) = tmp_path.glob(".quport-rollback-*/plan.json")
            backup.parent.rename(moved)
            backup.parent.mkdir()
            backup.write_bytes(b"other writer")
            if companion_fails:
                raise OSError("could not publish companion program")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", replace_backup_directory)
    result = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(plan),
            "--emit-qasm",
            str(program),
        ],
    )

    if companion_fails:
        assert result.exit_code == 1, result.output
        assert "could not publish companion program" in result.output
        assert "output staging directory changed" in " ".join(result.output.split())
        assert program.read_bytes() == b"previous program"
    else:
        assert result.exit_code == 0, result.output
        assert program.read_bytes() != b"previous program"
    assert json.loads(plan.read_bytes())["aggregation"]
    (replacement,) = tmp_path.glob(".quport-rollback-*/plan.json")
    assert replacement.read_bytes() == b"other writer"
    assert (moved / plan.name).read_bytes() == b"previous plan"


@pytest.mark.parametrize("backup_kind", ["plan", "companion"])
def test_ebits_stops_if_a_readable_output_cannot_be_backed_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backup_kind: str
) -> None:
    import shutil

    plan = tmp_path / "plan.json"
    program = tmp_path / "protocol.qasm"
    target = tmp_path / "target.qasm" if backup_kind == "companion" else program
    plan.write_bytes(b"previous plan")
    target.write_bytes(b"previous program")
    if target != program:
        try:
            program.hardlink_to(target)
        except OSError as exc:
            pytest.skip(f"this filesystem does not support hard links: {exc}")

    backup_name = plan.name if backup_kind == "plan" else program.name
    original_open = Path.open

    def deny_backup(path: Path, mode: str = "r", *args, **kwargs):
        if path.name == backup_name and path.parent.name.startswith(
            ".quport-rollback-"
        ):
            raise PermissionError("cannot open rollback backup for writing")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_backup)
    if backup_kind == "plan":
        replace = Path.replace

        def fail_companion(source: Path, destination: Path) -> Path:
            if destination == program:
                raise OSError("companion publication failed")
            return replace(source, destination)

        monkeypatch.setattr(Path, "replace", fail_companion)
    else:
        identity = target.stat()
        copy = shutil.copyfileobj

        def fail_companion_copy(source, output, length=0):
            if os.path.samestat(identity, os.fstat(output.fileno())):
                output.write(source.read(8))
                output.flush()
                raise OSError("companion write ended partway")
            return copy(source, output, length)

        monkeypatch.setattr(shutil, "copyfileobj", fail_companion_copy)

    before = set(tmp_path.iterdir())
    result = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(plan),
            "--emit-qasm",
            str(program),
        ],
    )

    assert result.exit_code == 1, result.output
    assert plan.read_bytes() == b"previous plan"
    assert target.read_bytes() == b"previous program"
    assert program.samefile(target)
    assert "cannot open rollback backup for writing" in result.output
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
@pytest.mark.parametrize("concurrent_edit", [False, True])
def test_ebits_recovers_from_a_partial_linked_plan_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    link_kind: str,
    concurrent_edit: bool,
) -> None:
    import shutil

    plan = tmp_path / "plan.json"
    program = tmp_path / "protocol.qasm"
    target = tmp_path / "previous.json"
    target.write_bytes(b"previous plan")
    program.write_bytes(b"previous program")
    try:
        if link_kind == "symlink":
            plan.symlink_to(target.name)
        else:
            plan.hardlink_to(target)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support {link_kind}: {exc}")

    identity = target.stat()
    copy = shutil.copyfileobj
    sent_partial = False
    other_plan = b"another writer's plan"

    def fail_in_the_middle(source, output, length=0):
        nonlocal sent_partial
        if not sent_partial and os.path.samestat(identity, os.fstat(output.fileno())):
            sent_partial = True
            output.write(source.read(9))
            output.flush()
            if concurrent_edit:
                target.write_bytes(other_plan)
            raise OSError("plan write ended partway")
        return copy(source, output, length)

    monkeypatch.setattr(shutil, "copyfileobj", fail_in_the_middle)
    result = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(plan),
            "--emit-qasm",
            str(program),
        ],
    )

    assert result.exit_code == 1, result.output
    assert sent_partial and "plan write ended partway" in result.output
    assert plan.samefile(target) and os.path.samestat(identity, target.stat())
    if link_kind == "symlink":
        assert plan.is_symlink()
    assert program.read_bytes() == b"previous program"
    if concurrent_edit:
        assert "the partial output could not be verified" in " ".join(
            result.output.split()
        )
        assert target.read_bytes() == other_plan
        (backup,) = tmp_path.glob(".quport-rollback-*/plan.json")
        assert backup.read_bytes() == b"previous plan"
    else:
        assert target.read_bytes() == b"previous plan"
        assert set(tmp_path.iterdir()) == {plan, program, target}


@pytest.mark.parametrize("output_kind", ["plan", "companion"])
@pytest.mark.parametrize("take_effect", [False, True], ids=["before", "after"])
def test_ebits_recovers_after_interrupted_linked_truncate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output_kind: str, take_effect: bool
) -> None:
    from contextlib import contextmanager

    from quport import _artifacts

    plan = tmp_path / "plan.json"
    program = tmp_path / "protocol.qasm"
    plan.write_bytes(b"previous plan")
    program.write_bytes(b"previous program")
    output = plan if output_kind == "plan" else program
    alias = tmp_path / f"alias{output.suffix}"
    try:
        alias.hardlink_to(output)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support hard links: {exc}")

    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    open_existing = _artifacts._open_existing_output
    interrupted = False

    @contextmanager
    def fail_truncate(path, existing, *, follow_link=False):
        with open_existing(path, existing, follow_link=follow_link) as stream:
            if path == output and not interrupted:
                truncate = stream.truncate

                def interrupt(size):
                    nonlocal interrupted
                    interrupted = True
                    if take_effect:
                        truncate(size)
                    raise OSError("output truncate interrupted")

                monkeypatch.setattr(stream, "truncate", interrupt)
            yield stream

    monkeypatch.setattr(_artifacts, "_open_existing_output", fail_truncate)
    result = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(plan),
            "--emit-qasm",
            str(program),
        ],
    )

    assert result.exit_code == 1, result.output
    assert interrupted and "output truncate interrupted" in result.output
    assert "Could not restore" not in " ".join(result.output.split())
    assert alias.samefile(output)
    assert set(tmp_path.iterdir()) == before.keys()
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
@pytest.mark.parametrize(
    ("concurrent_edit", "block_recovery", "close_error"),
    [
        (None, False, False),
        (b"another writer's program", False, False),
        (b"OPENQASM", False, False),
        (None, True, False),
        (None, False, True),
    ],
    ids=[
        "restored",
        "other-contents",
        "shorter-prefix",
        "recovery-io-error",
        "secondary-close",
    ],
)
def test_ebits_recovers_from_a_partial_linked_companion_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    link_kind: str,
    concurrent_edit: bytes | None,
    block_recovery: bool,
    close_error: bool,
) -> None:
    import shutil
    from contextlib import contextmanager

    from quport import _artifacts

    plan = tmp_path / "plan.json"
    target = tmp_path / "previous.qasm"
    alias = tmp_path / "protocol.qasm"
    plan.write_bytes(b"previous plan")
    target.write_bytes(b"previous program")
    try:
        if link_kind == "symlink":
            alias.symlink_to(target.name)
        else:
            alias.hardlink_to(target)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support {link_kind}: {exc}")

    identity = target.stat()
    original_copy = shutil.copyfileobj
    sent_partial = False

    def fail_in_the_middle(source, output, length=0):
        nonlocal sent_partial
        if os.path.samestat(identity, os.fstat(output.fileno())):
            if not sent_partial:
                sent_partial = True
                output.write(source.read(9))
                output.flush()
                if concurrent_edit is not None:
                    target.write_bytes(concurrent_edit)
                raise OSError("companion write ended partway")
            if block_recovery:
                raise OSError("recovery could not write to the companion")
        return original_copy(source, output, length)

    monkeypatch.setattr(shutil, "copyfileobj", fail_in_the_middle)
    if close_error:
        original_open = _artifacts._open_existing_output

        @contextmanager
        def also_fails_on_close(path, existing, *, follow_link=False):
            with original_open(path, existing, follow_link=follow_link) as stream:
                try:
                    yield stream
                except OSError as failure:
                    if path == alias:
                        raise OSError("companion close also failed") from failure
                    raise

        monkeypatch.setattr(_artifacts, "_open_existing_output", also_fails_on_close)
    failed = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(plan),
            "--emit-qasm",
            str(alias),
        ],
    )

    assert failed.exit_code == 1, failed.output
    assert sent_partial
    assert "companion write ended partway" in failed.output
    assert "companion close also failed" not in failed.output
    assert plan.read_bytes() == b"previous plan"
    assert os.path.samestat(identity, target.stat()) and alias.samefile(target)
    if concurrent_edit is not None:
        assert target.read_bytes() == concurrent_edit
    if block_recovery:
        assert "recovery could not write to the companion" in " ".join(
            failed.output.split()
        )
    if concurrent_edit is not None or block_recovery:
        (backup,) = tmp_path.glob(".quport-rollback-*/protocol.qasm")
        assert backup.read_bytes() == b"previous program"
    else:
        assert target.read_bytes() == b"previous program"
        assert set(tmp_path.iterdir()) == {plan, target, alias}


@pytest.mark.skipif(os.name != "posix", reason="uses POSIX write-only file permissions")
def test_ebits_keeps_write_only_linked_companions_usable(tmp_path: Path) -> None:
    plan = tmp_path / "plan.json"
    target = tmp_path / "previous.qasm"
    alias = tmp_path / "protocol.qasm"
    target.write_bytes(b"previous program")
    alias.hardlink_to(target)
    target.chmod(0o200)
    try:
        if os.access(target, os.R_OK):
            pytest.skip("the effective user can read write-only files")
        _run(
            [
                "ebits",
                "--n-logical",
                "2",
                "--depth",
                "1",
                "--out",
                str(plan),
                "--emit-qasm",
                str(alias),
            ]
        )
    finally:
        target.chmod(0o600)

    assert alias.samefile(target)
    assert target.read_text(encoding="utf-8").startswith("OPENQASM 3.0;")
    assert json.loads(plan.read_text(encoding="utf-8"))["aggregation"]
    assert set(tmp_path.iterdir()) == {plan, target, alias}


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("handle_changed", [False, True])
def test_written_bytes_compare_path_and_handle_change_times_separately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    partial: bool,
    handle_changed: bool,
) -> None:
    from types import SimpleNamespace

    from quport import _artifacts

    source = tmp_path / "prepared.qasm"
    target = tmp_path / "actual.qasm"
    source.write_bytes(b"OPENQASM 3.0;")
    target.write_bytes(b"OPENQASM " if partial else source.read_bytes())
    observed = target.stat()

    def handle_stat(descriptor: int):
        info = os.fstat(descriptor)
        changed = handle_changed and bool(os.lseek(descriptor, 0, os.SEEK_CUR))
        return SimpleNamespace(
            st_dev=info.st_dev,
            st_ino=info.st_ino,
            st_mode=info.st_mode,
            st_nlink=info.st_nlink,
            st_size=info.st_size,
            st_mtime_ns=info.st_mtime_ns,
            st_ctime_ns=observed.st_ctime_ns + (2 if changed else 1),
        )

    # Windows CPython 3.12+ leaves the creation time in the path stat's
    # st_ctime but exposes change time on the open handle.
    monkeypatch.setattr(
        _artifacts,
        "os",
        SimpleNamespace(**(vars(os) | {"name": "nt", "fstat": handle_stat})),
    )

    assert (
        _artifacts._has_written_bytes(source, target, observed, partial=partial)
        is not handle_changed
    )


def test_ebits_keeps_both_files_if_companion_error_follows_its_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = tmp_path / "plan.json"
    program = tmp_path / "protocol.qasm"
    plan.write_bytes(b"previous plan")
    program.write_bytes(b"previous program")
    original_replace = Path.replace

    def replace_then_fail(source: Path, destination: Path) -> Path:
        replaced = original_replace(source, destination)
        if destination == program:
            raise OSError("companion rename took effect before the error")
        return replaced

    monkeypatch.setattr(Path, "replace", replace_then_fail)
    failed = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(plan),
            "--emit-qasm",
            str(program),
        ],
    )

    assert failed.exit_code == 1, failed.output
    assert "companion rename took effect" in failed.output
    assert json.loads(plan.read_text(encoding="utf-8"))["aggregation"]
    assert program.read_text(encoding="utf-8").startswith("OPENQASM 3.0;")
    assert set(tmp_path.iterdir()) == {plan, program}


@pytest.mark.parametrize("previous_program", [False, True])
def test_ebits_recovers_if_its_companion_directory_alias_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous_program: bool
) -> None:
    plan = tmp_path / "plan.json"
    plan.write_bytes(b"previous plan")
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    directory = tmp_path / "current"
    try:
        directory.symlink_to(first, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support directory symlinks: {exc}")

    program = directory / "protocol.qasm"
    original = first / program.name
    if previous_program:
        original.write_bytes(b"previous program")

    write_text = Path.write_text

    def retarget_after_render(staged: Path, text: str, **kwargs) -> int:
        count = write_text(staged, text, **kwargs)
        if staged.name == program.name and staged.parent.name.startswith(
            ".quport-file-"
        ):
            directory.unlink()
            directory.symlink_to(second, target_is_directory=True)
        return count

    monkeypatch.setattr(Path, "write_text", retarget_after_render)
    result = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(plan),
            "--emit-qasm",
            str(program),
        ],
    )

    assert result.exit_code == 1, result.output
    assert "output directory changed" in result.output
    assert plan.read_bytes() == b"previous plan"
    assert directory.resolve() == second.resolve()
    assert not list(second.iterdir())
    assert set(first.iterdir()) == ({original} if previous_program else set())
    if previous_program:
        assert original.read_bytes() == b"previous program"


@pytest.mark.parametrize("plan_kind", ["regular", "symlink", "hardlink"])
def test_ebits_restores_original_plan_after_its_directory_alias_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan_kind: str
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    directory = tmp_path / "current"
    original = first / "plan.json"
    previous = original if plan_kind == "regular" else first / "previous.json"
    previous.write_bytes(b"previous plan")
    try:
        directory.symlink_to(first, target_is_directory=True)
        if plan_kind == "symlink":
            original.symlink_to(previous.name)
        elif plan_kind == "hardlink":
            original.hardlink_to(previous)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support the links: {exc}")

    program = tmp_path / "protocol.qasm"
    program.write_bytes(b"previous program")
    (second / original.name).write_bytes(b"unrelated plan")
    original_names = set(first.iterdir())

    replace = Path.replace

    def retarget_on_companion_failure(source: Path, target: Path) -> Path:
        if target == program:
            directory.unlink()
            directory.symlink_to(second, target_is_directory=True)
            raise OSError("companion failed to publish")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", retarget_on_companion_failure)
    result = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(directory / original.name),
            "--emit-qasm",
            str(program),
        ],
    )

    assert result.exit_code == 1, result.output
    assert "companion failed to publish" in result.output
    assert directory.resolve() == second.resolve()
    assert (second / original.name).read_bytes() == b"unrelated plan"
    assert program.read_bytes() == b"previous program"
    assert original.read_bytes() == previous.read_bytes() == b"previous plan"
    assert set(first.iterdir()) == original_names
    assert original.samefile(previous)
    if plan_kind == "symlink":
        assert original.is_symlink()


@pytest.mark.parametrize("output_kind", ["plan", "companion"])
def test_ebits_recovers_if_linked_output_directory_changes_during_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output_kind: str
) -> None:
    import shutil

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    directory = tmp_path / "current"
    name = "plan.json" if output_kind == "plan" else "protocol.qasm"
    original = first / name
    peer = tmp_path / "peer"
    original.write_bytes(b"previous output")
    try:
        directory.symlink_to(first, target_is_directory=True)
        peer.hardlink_to(original)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support the links: {exc}")

    (second / name).write_bytes(b"unrelated output")
    output = directory / name
    plan = output if output_kind == "plan" else tmp_path / "plan.json"
    program = output if output_kind == "companion" else tmp_path / "protocol.qasm"
    other = program if output_kind == "plan" else plan
    other.write_bytes(b"other previous output")
    identity = original.stat()
    copy = shutil.copyfileobj
    redirected = False

    def retarget_after_copy(source, target, length=0):
        nonlocal redirected
        copy(source, target, length)
        if not redirected and os.path.samestat(identity, os.fstat(target.fileno())):
            directory.unlink()
            directory.symlink_to(second, target_is_directory=True)
            redirected = True

    monkeypatch.setattr(shutil, "copyfileobj", retarget_after_copy)
    result = CliRunner().invoke(
        app,
        [
            "ebits",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--out",
            str(plan),
            "--emit-qasm",
            str(program),
        ],
    )

    assert result.exit_code == 1, result.output
    assert "output file changed while writing it" in result.output
    assert redirected and directory.resolve() == second.resolve()
    assert original.read_bytes() == peer.read_bytes() == b"previous output"
    assert original.samefile(peer)
    assert other.read_bytes() == b"other previous output"
    assert (second / name).read_bytes() == b"unrelated output"
    assert set(first.iterdir()) == {original}
    assert set(second.iterdir()) == {second / name}


@pytest.mark.parametrize("phase", ["backup", "publish"])
def test_split_rolls_back_the_original_bundle_when_its_directory_alias_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    directory = tmp_path / "current"
    try:
        directory.symlink_to(first, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"this filesystem does not support directory symlinks: {exc}")

    args = [
        "split",
        "--n-logical",
        "2",
        "--depth",
        "2",
        "--config",
        str(_small_config(tmp_path)),
        "--out-dir",
        str(directory),
    ]
    _run(args)
    previous_qasm = first / "qpu_0.qasm"
    old_link = tmp_path / "saved-link.qasm"
    old_link.hardlink_to(previous_qasm)
    (first / "qpu_99_routed.qasm").write_bytes(b"stale program")
    before = {file.name: file.read_bytes() for file in first.iterdir()}

    (second / "qpu_0.qasm").write_bytes(b"unrelated program")
    other_stage = second / ".quport-write"
    other_stage.mkdir()
    marker = other_stage / "writer.txt"
    marker.write_bytes(b"unrelated publisher")

    replace = Path.replace
    redirected = False

    def retarget_during_publication(source: Path, target: Path) -> Path:
        nonlocal redirected
        result = replace(source, target)
        if (
            not redirected
            and target.name == previous_qasm.name
            and (
                (phase == "backup" and target.parent.name == "previous")
                or (phase == "publish" and source.parent.name == "new")
            )
        ):
            directory.unlink()
            directory.symlink_to(second, target_is_directory=True)
            redirected = True
        return result

    monkeypatch.setattr(Path, "replace", retarget_during_publication)
    result = CliRunner().invoke(app, args)

    assert result.exit_code == 1, result.output
    assert "output directory changed" in result.output
    assert redirected and directory.resolve() == second.resolve()
    assert {file.name for file in first.iterdir()} == before.keys()
    assert {file.name: file.read_bytes() for file in first.iterdir()} == before
    assert previous_qasm.samefile(old_link)
    assert (second / "qpu_0.qasm").read_bytes() == b"unrelated program"
    assert marker.read_bytes() == b"unrelated publisher"
    assert set(second.iterdir()) == {second / "qpu_0.qasm", other_stage}


@pytest.mark.parametrize(
    "args",
    [
        ["map", "--n-logical", "2", "--out"],
        ["optimal", "--n-logical", "3", "--out"],
        ["migrate", "--n-logical", "3", "--out"],
        ["ebits", "--n-logical", "3", "--out"],
        ["ebits", "--n-logical", "3", "--emit-qasm"],
        ["sweep", "--n-logical", "2", "--trials", "1", "--out", "s.csv", "--plot"],
    ],
    ids=lambda args: "-".join(args[:1] + args[-1:]),
)
def test_an_empty_optional_file_option_is_not_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    """An empty value is how the commands read "not given", and the up-front
    check refused it as naming a directory, since ``Path("")`` is ``.``."""
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, [*args, ""])

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "args",
    [
        ["gen-config", "--out"],
        ["bench", "--n-logical", "2", "--trials", "1", "--out"],
        ["sweep", "--n-logical", "2", "--trials", "1", "--out"],
    ],
    ids=lambda args: args[0],
)
def test_an_empty_required_file_option_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, [*args, ""])

    assert result.exit_code == 2, result.output
    assert "is a directory" not in result.output
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "args",
    [
        ["gen-config", "--out"],
        ["map", "--n-logical", "2", "--out"],
        ["optimal", "--n-logical", "3", "--out"],
        ["ebits", "--n-logical", "3", "--emit-qasm"],
        ["split", "--n-logical", "2", "--depth", "2", "--out-dir"],
        ["compile-dist", "--n-logical", "2", "--depth", "2", "--out-dir"],
    ],
    ids=lambda args: "-".join(args[:1] + args[-1:]),
)
def test_an_output_path_under_a_file_is_refused_up_front(
    tmp_path: Path, args: list[str]
) -> None:
    """A path whose parent is a file cannot be written, and the commands found
    out only after all their work, failing with exit code 1."""
    blocker = tmp_path / "blocker"
    blocker.write_text("mine", encoding="utf-8")

    result = CliRunner().invoke(app, [*args, str(blocker / "x")])

    assert result.exit_code == 2, result.output
    assert blocker.read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("command", ["split", "compile-dist"])
def test_an_output_directory_that_is_a_file_is_refused_up_front(
    tmp_path: Path, command: str
) -> None:
    """The commands compiled the whole circuit before failing to create it."""
    out_dir = tmp_path / "bundle"
    out_dir.write_text("mine", encoding="utf-8")

    result = CliRunner().invoke(
        app, [command, "--n-logical", "2", "--depth", "2", "--out-dir", str(out_dir)]
    )

    assert result.exit_code == 2, result.output
    assert out_dir.read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize(
    "args",
    [
        ["map", "--n-logical", "2", "--out", "{link}/x.qasm"],
        ["split", "--n-logical", "2", "--depth", "2", "--out-dir", "{link}/x"],
        ["split", "--n-logical", "2", "--depth", "2", "--out-dir", "{link}"],
        ["compile-dist", "--n-logical", "2", "--depth", "2", "--out-dir", "{link}"],
    ],
    ids=["map-under", "split-under", "split-at", "compile-dist-at"],
)
def test_an_output_path_through_a_broken_link_is_refused_up_front(
    tmp_path: Path, args: list[str]
) -> None:
    """A broken symlink reads as missing, so the checks let it through, and
    no directory can be made in its place: the commands failed after all
    their work."""
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "missing")

    result = CliRunner().invoke(app, [arg.format(link=link) for arg in args])

    assert result.exit_code == 2, result.output
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize(
    "target",
    [
        "missing/x.qasm",
        "out.qasm",
        "new/",
        "new/.",
        "chain",
        "long-chain",
        pytest.param(
            "missing/../new.qasm",
            marks=pytest.mark.skipif(os.name == "nt", reason="POSIX symlink traversal"),
        ),
    ],
)
def test_an_output_file_that_is_a_broken_link_is_refused_up_front(
    tmp_path: Path, target: str
) -> None:
    """Writing follows the link, and the file it names cannot be made -- its
    directory is missing, the link loops, or it names a directory, which
    ``os.path.realpath`` hides -- so the command failed after all its work."""
    out = tmp_path / "out.qasm"
    if target == "chain":
        (tmp_path / "hop").symlink_to("new/")
        target = "hop"
    elif target == "long-chain":
        # More hops than the system follows to resolve one name.
        for hop in range(45):
            (tmp_path / f"hop{hop}").symlink_to(f"hop{hop + 1}")
        target = "hop0"
    out.symlink_to(target)

    result = CliRunner().invoke(app, ["map", "--n-logical", "2", "--out", str(out)])

    assert result.exit_code == 2, result.output
    assert not [path for path in tmp_path.iterdir() if not path.is_symlink()]


def test_an_output_file_that_is_a_link_to_a_new_file_is_written(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out.qasm"
    out.symlink_to(tmp_path / "new.qasm")

    result = CliRunner().invoke(app, ["map", "--n-logical", "2", "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "new.qasm").read_text(encoding="utf-8").startswith("OPENQASM")


@pytest.mark.parametrize("command", ["split", "compile-dist"])
def test_an_empty_output_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """An empty --out-dir, as an unset variable gives, wrote the bundle into
    the working directory and removed the program files it found there."""
    monkeypatch.chdir(tmp_path)
    mine = tmp_path / "qpu_7.qasm"
    mine.write_text("mine", encoding="utf-8")

    result = CliRunner().invoke(
        app, [command, "--n-logical", "2", "--depth", "2", "--out-dir", ""]
    )

    assert result.exit_code == 2, result.output
    assert sorted(path.name for path in tmp_path.iterdir()) == ["qpu_7.qasm"]


def test_a_plot_name_without_a_suffix_is_checked_as_the_file_written(
    tmp_path: Path,
) -> None:
    """matplotlib adds ``.png`` to such a name, so the up-front check looked
    at one path, the plot went to another, and the message named the first."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    import matplotlib

    matplotlib.use("Agg")
    (tmp_path / "plot").symlink_to(tmp_path / "missing" / "x.png")

    result = CliRunner().invoke(
        app,
        [
            "sweep",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--trials",
            "1",
            "--strategies",
            "baseline",
            "--out",
            str(tmp_path / "s.csv"),
            "--plot",
            str(tmp_path / "plot"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "plot.png").is_file()
    assert "plot.png" in result.output.replace("\n", "")


def test_a_plot_output_that_names_a_directory_is_rejected(tmp_path: Path) -> None:
    plot_directory = tmp_path / "plot.png"
    plot_directory.mkdir()
    csv = tmp_path / "sweep.csv"

    result = CliRunner().invoke(
        app,
        [
            "sweep",
            "--n-logical",
            "2",
            "--out",
            str(csv),
            "--plot",
            str(tmp_path / "plot"),
        ],
        env={"COLUMNS": "240", "NO_COLOR": "1"},
    )

    assert result.exit_code == 2, result.output
    assert "name a file to write" in result.output
    assert plot_directory.is_dir()
    assert not csv.exists()


@pytest.mark.parametrize(
    ("given", "written"),
    [
        ("plot.", "plot.png"),
        ("..png", "..png.png"),
        ("sub/.v", "sub/.v.png"),
        ("...", ".png"),
        ("results", "results.png"),
    ],
)
def test_a_plot_name_is_the_file_matplotlib_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, given: str, written: str
) -> None:
    """``Path.suffix`` and matplotlib disagree on dotted names, so the check
    and the report named one file and matplotlib wrote another; ``...`` gave
    ``.png``, which matplotlib renamed again; and the name of an existing
    directory was refused, though the plot goes beside it."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    import matplotlib

    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "results").mkdir()

    result = CliRunner().invoke(
        app,
        [
            "sweep",
            "--n-logical",
            "2",
            "--depth",
            "1",
            "--trials",
            "1",
            "--strategies",
            "baseline",
            "--out",
            "s.csv",
            "--plot",
            given,
        ],
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / written).is_file()
    assert not list(tmp_path.rglob("*.png.png")) or written.endswith(".png.png")
    assert f"Wrote plot to {Path(written)}" in result.output.replace("\n", "")


@pytest.mark.parametrize(
    "args",
    [
        ["map", "--n-logical", "2", "--out", "new/"],
        ["map", "--n-logical", "2", "--out", "new/."],
        [
            "sweep",
            "--n-logical",
            "2",
            "--trials",
            "1",
            "--out",
            "s.csv",
            "--plot",
            "new/",
        ],
    ],
    ids=["out-slash", "out-dot", "plot-slash"],
)
def test_a_file_name_ending_in_a_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    """``Path`` drops a trailing ``/`` or ``/.``, so such a name wrote a file
    where a directory was meant, or a hidden ``.png`` inside it."""
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 2, result.output
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "args",
    [
        ["sweep", "--n-logical", "2", "--trials", "1", "--out", "p.png", "--plot", "p"],
        ["ebits", "--n-logical", "3", "--out", "same", "--emit-qasm", "./same"],
    ],
    ids=["sweep", "ebits"],
)
def test_two_outputs_naming_one_file_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    """The second write replaced the first -- the plot the CSV, the circuit
    the plan -- and the command reported writing both."""
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 2, result.output
    assert list(tmp_path.iterdir()) == []


def test_two_outputs_may_share_a_device() -> None:
    """Neither write replaces the other on the null device, which runs the plan's
    audit and keeps nothing; the check refused it as one file."""
    result = CliRunner().invoke(
        app,
        ["ebits", "--n-logical", "3", "--out", os.devnull, "--emit-qasm", os.devnull],
    )

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "args",
    [
        [
            "sweep",
            "--n-logical",
            "2",
            "--trials",
            "1",
            "--out",
            "r",
            "--plot",
            "r/p.png",
        ],
        ["ebits", "--n-logical", "3", "--out", "d/plan.json", "--emit-qasm", "d"],
        ["ebits", "--n-logical", "3", "--out", "x", "--emit-qasm", "x/../y.qasm"],
        ["sweep", "--n-logical", "2", "--out", os.devnull, "--plot", "p"],
    ],
    ids=["sweep", "ebits", "through-the-first", "plot-from-a-device"],
)
def test_two_outputs_one_under_the_other_are_refused_up_front(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    """The first output made the second unwritable -- reached through it as
    a directory, even by ``x/..``, which ``os.path.realpath`` drops while
    ``x`` does not exist -- or, for a plot, unreadable, and the command found
    out only after all its work."""
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 2, result.output
    assert list(tmp_path.iterdir()) == []


def test_a_second_output_found_to_be_the_first_is_not_written(tmp_path: Path) -> None:
    """Some names for one file -- another case of it, a bind mount -- show
    as the same only once the first output exists."""
    from quport.cli import _refuse_replacing

    first = tmp_path / "plan.json"
    first.write_text("plan", encoding="utf-8")
    alias = tmp_path / "alias.json"
    alias.hardlink_to(first)

    with pytest.raises(ValueError, match="just written"):
        _refuse_replacing("--out", str(first), str(alias))
    _refuse_replacing("--out", str(first), str(tmp_path / "other.json"))


def test_an_error_mentioning_brackets_is_printed_verbatim(tmp_path: Path) -> None:
    """The message went through rich markup: a path with [old] in it lost
    those characters, and one with [/b] in it crashed the error handler."""
    out_dir = tmp_path / "runs[old]"
    # A directory where the bundle writes a file: the write itself fails.
    (out_dir / "qpu_0.qasm").mkdir(parents=True)

    result = CliRunner().invoke(
        app,
        ["split", "--n-logical", "2", "--depth", "2", "--out-dir", str(out_dir)],
    )

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit)
    assert "runs[old]" in result.output.replace("\n", "")


@pytest.mark.parametrize(
    ("command", "option"), [("map", "--out"), ("split", "--out-dir")]
)
def test_output_option_filesystem_errors_are_usage_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, option: str
) -> None:
    output = tmp_path / "unusable"
    original_lstat = Path.lstat

    def failed_lstat(path: Path) -> object:
        if path == output:
            raise OSError("Filename too long")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", failed_lstat)
    result = CliRunner().invoke(
        app,
        [command, "--n-logical", "2", option, str(output)],
        env={"COLUMNS": "240", "NO_COLOR": "1"},
    )

    assert result.exit_code == 2, result.output
    assert "Filename too long" in " ".join(result.output.split())


def test_bench_prints_config_values_as_text(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text('{"grid_rows": "[/b]"}', encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "bench",
            "--n-logical",
            "2",
            "--trials",
            "0",
            "--config",
            str(config),
            "--out",
            str(tmp_path / "bench.csv"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "[/b]" in result.output
