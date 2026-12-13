# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from cmath import exp
from collections.abc import Callable
from math import pi
from operator import eq, lt
from pathlib import Path

import numpy as np
import pytest
import typer

pytest.importorskip("qiskit_qasm3_import")

from qiskit.circuit.classical import expr
from qiskit.quantum_info import Operator

from quport.cli import _load_qasm_circuit
from quport.distributed import qasm3_text


@pytest.mark.parametrize(
    ("operand", "indices"),
    [("uint[2](2)", [2]), ("{int[3](-1), uint[2](1)}", [3, 1])],
)
def test_direct_quantum_operands_preserve_sized_indices(
    tmp_path: Path, operand: str, indices: list[int]
) -> None:
    path = tmp_path / "quantum_indices.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; ' f"x q[{operand}];",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(path)

    assert [circuit.find_bit(item.qubits[0]).index for item in circuit.data] == indices


@pytest.mark.parametrize(
    ("source_wire", "index"),
    [("q[2]", 2), ("q[int[3](-1)]", 3), ("q[3:-2:0][-1]", 1)],
)
def test_scalar_qubit_aliases_round_trip_as_the_original_wire(
    tmp_path: Path, source_wire: str, index: int
) -> None:
    path = tmp_path / "scalar_qubit_alias.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; '
        f"let selection = {source_wire}; let wire = selection; x wire;",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        (instruction,) = circuit.data
        assert instruction.operation.name == "x"
        assert instruction.qubits == (circuit.qubits[index],)


def test_local_qubit_alias_shadows_an_index_without_changing_its_angle_use(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shadowed_qubit_alias.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[2] q; bit flag; '
        "for uint[2] slot in [0:1] { "
        "if (flag) { let slot = q[-1]; x slot; } rx(slot) q[0]; }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        loop = circuit.data[0]
        _, loop_index, body = loop.operation.params
        branch, rotation = body.data
        (selected,) = branch.operation.blocks
        assert selected.data[0].operation.name == "x"
        assert branch.qubits == (body.qubits[loop.qubits.index(circuit.qubits[1])],)
        assert rotation.operation.params == [loop_index]


def test_concatenated_scalar_aliases_keep_source_wire_order(tmp_path: Path) -> None:
    path = tmp_path / "concatenated_scalar_aliases.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; bit[4] c; '
        "let first = q[3]; let pair = first ++ q[1]; "
        "let left = c[1]; let target = left ++ c[3]; "
        "x pair; target = measure pair;",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(path)

    assert [item.qubits[0] for item in circuit.data] == [
        circuit.qubits[3],
        circuit.qubits[1],
        circuit.qubits[3],
        circuit.qubits[1],
    ]
    assert [item.clbits[0] for item in circuit.data if item.clbits] == [
        circuit.clbits[1],
        circuit.clbits[3],
    ]


@pytest.mark.parametrize("condition", ["c > -1", "-1 != c"])
def test_unsigned_register_comparison_rejects_negative_literals(
    tmp_path: Path, condition: str
) -> None:
    path = tmp_path / "unsigned_comparison.qasm"
    path.write_text(
        f"OPENQASM 3.1; bit[4] c; qubit q; if (bool(1) && ({condition})) {{ reset q; }}",
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("statement", ["if", "while"])
@pytest.mark.parametrize(
    ("condition", "compare", "expected"),
    [("-2 < -1", lt, True), ("0 < -1", lt, False), ("-1 == -1", eq, True)],
)
def test_negative_constant_comparisons_round_trip_with_unsigned_operands(
    tmp_path: Path,
    statement: str,
    condition: str,
    compare: Callable[[int, int], bool],
    expected: bool,
) -> None:
    path = tmp_path / "signed_constant_comparison.qasm"
    path.write_text(
        f"OPENQASM 3.1; qubit q; {statement} ({condition}) {{ reset q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        comparison = circuit.data[0].operation.condition
        assert isinstance(comparison, expr.Binary)
        operands = [comparison.left.value, comparison.right.value]
        assert all(type(value) is int and value >= 0 for value in operands)
        assert compare(*operands) is expected


@pytest.mark.parametrize(
    ("index", "bit"),
    [
        ("uint[2](3) + uint[2](1)", 3),
        ("(uint[4](1) << 3) >> 3", 2),
        ("uint[2](~uint[8](1))", 1),
    ],
)
def test_constant_arithmetic_index_into_a_reordered_view_reads_one_bit(
    tmp_path: Path, index: str, bit: int
) -> None:
    path = tmp_path / "constant_view_index.qasm"
    path.write_text(
        "OPENQASM 3.1; bit[4] c; qubit q; " f"if (c[3:-1:0][{index}]) {{ reset q; }}",
        encoding="utf-8",
    )

    circuit = _load_qasm_circuit(path)

    assert circuit.data[0].operation.condition == expr.lift(circuit.clbits[bit])


@pytest.mark.parametrize(
    "index", ["uint[3](3) + uint[3](1)", "uint[3](2) - uint[3](3)"]
)
def test_constant_arithmetic_index_outside_a_register_is_rejected(
    tmp_path: Path, index: str
) -> None:
    path = tmp_path / "out_of_bounds_index.qasm"
    path.write_text(
        "OPENQASM 3.1; bit[4] c; qubit q; " f"if (c[{index}]) {{ reset q; }}",
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("symbolic", [False, True])
def test_tagged_phase_header_preserves_an_earlier_untagged_phase(
    tmp_path: Path, symbolic: bool
) -> None:
    path = tmp_path / "later_phase_header.qasm"
    declaration = "input float[64] offset;\n" if symbolic else ""
    offset = "offset" if symbolic else "0.25"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q;\n"
        f"{declaration}gphase({offset});\n"
        "// quport: phase binding header\n"
        "gphase(theta);\n",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    bindings = {"theta": 0.125, "offset": 0.25} if symbolic else {"theta": 0.125}
    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters(bindings)
        assert Operator(bound).data[0, 0] == pytest.approx(
            exp(0.375j), rel=0, abs=1e-15
        )


@pytest.mark.parametrize(
    "expression",
    ["13.0*pi", "6.5*tau", "26*pi/2.0", "(13.0 + (1e16 + 1.0 - 1e16))*pi"],
)
def test_named_turn_coefficients_preserve_fractional_power_branch_cut(
    tmp_path: Path, expression: str
) -> None:
    path = tmp_path / "named_turn_roots.qasm"
    path.write_text(
        f"OPENQASM 3.0; qubit q; pow(0.5) @ gphase({expression});",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert Operator(circuit).data[0, 0] == pytest.approx(1j, rel=0, abs=1e-15)


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        ("gphase(10000000000000000*pi);", 1),
        ("gphase(9007199254740993*pi);", -1),
        ("inv @ gphase(9007199254740993*pi/2);", -1j),
        ("gphase(10000000000000000*pi); gphase(9.0);", exp(9j)),
        ("pow(5) @ gphase(9007199254740993*pi/4);", exp(-0.75j * pi)),
    ],
)
def test_large_named_turns_are_reduced_before_rounding(
    tmp_path: Path, phase: str, expected: complex
) -> None:
    path = tmp_path / "large_named_turns.qasm"
    path.write_text(f"OPENQASM 3.0; qubit q; {phase}", encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert Operator(circuit).data[0, 0] == pytest.approx(expected, rel=0, abs=1e-15)


@pytest.mark.parametrize(
    ("argument", "input_angle", "expected"),
    [
        ("1e308 * theta", 5e-309, exp(0.5j)),
        ("(theta * 1e9) * 1e9", 1e-18, exp(1j)),
        ("theta * 9007199254740993", 0.125, exp(2**50 * 1j) * exp(0.125j)),
        ("theta * 100000000000000000001", 5e-21, exp(0.5j)),
    ],
)
def test_large_symbolic_products_defer_scaling_without_a_modifier(
    tmp_path: Path, argument: str, input_angle: float, expected: complex
) -> None:
    path = tmp_path / "unmodified_symbolic_scale.qasm"
    path.write_text(
        "OPENQASM 3.0; input float[64] theta; qubit q; "
        f"gphase({argument}); gphase(0.125);",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": input_angle})
        assert Operator(bound).data[0, 0] == pytest.approx(
            expected * exp(0.125j), rel=0, abs=1e-15
        )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "argument",
    ["theta * 100000000000000000001", "-(theta * 100000000000000000001)"],
)
def test_oversized_direct_scale_preserves_the_preceding_entry_phase(
    tmp_path: Path, nested: bool, argument: str
) -> None:
    path = tmp_path / "grouped_symbolic_scale.qasm"
    phase = f"gphase(0.25); gphase({argument});"
    body = f"bit flag; if (flag) {{ {phase} }}" if nested else phase
    path.write_text(
        f"OPENQASM 3.0; input float[64] theta; qubit q; {body}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": 0.0})
        if nested:
            (bound,) = bound.data[0].operation.blocks
        assert Operator(bound).data[0, 0] == pytest.approx(exp(0.25j), rel=0, abs=1e-15)


@pytest.mark.parametrize("with_header", [False, True])
def test_single_raw_phase_stays_separate_when_controlling_a_custom_gate(
    tmp_path: Path, with_header: bool
) -> None:
    path = tmp_path / "controlled_phase.qasm"
    header = "// quport: phase binding header\ngphase(theta);\n" if with_header else ""
    declaration = "input float[64] bound_phase;\n" if with_header else ""
    argument = "(bound_phase)" if with_header else ""
    formals = "(theta)" if with_header else ""
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc";\n'
        f"{declaration}gate phased{formals} target {{\n"
        f"{header}gphase(1e16); x target;\n}}\n"
        f"qubit[2] q; ctrl @ phased{argument} q[0], q[1];\n",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    expected = exp(1e16j) * (exp(0.125j) if with_header else 1)
    for circuit in (loaded, _load_qasm_circuit(path)):
        if with_header:
            circuit = circuit.assign_parameters({"bound_phase": 0.125})
        assert Operator(circuit).data[3, 1] == pytest.approx(expected, rel=0, abs=1e-15)


@pytest.mark.parametrize(
    ("modifiers", "angle", "width", "selected", "expected", "tolerance"),
    [
        ("ctrl", "1e16", 1, 1, exp(1e16j), 1e-15),
        ("negctrl", "-1e-18", 1, 0, exp(-1e-18j), 1e-21),
        ("negctrl @ ctrl @ inv", "1e16", 2, 2, exp(-1e16j), 1e-15),
        ("ctrl(3)", "13.0*pi", 3, 7, -1, 2e-15),
        ("pow(0.5) @ ctrl", "1e16", 1, 1, exp(1e16j) ** 0.5, 1e-15),
        ("ctrl @ pow(0.5)", "1e16", 1, 1, exp(1e16j) ** 0.5, 1e-15),
    ],
)
def test_wired_scalar_phases_preserve_the_selected_basis_phase(
    tmp_path: Path,
    modifiers: str,
    angle: str,
    width: int,
    selected: int,
    expected: complex,
    tolerance: float,
) -> None:
    path = tmp_path / "wired_scalar_phase.qasm"
    arguments = ", ".join(f"q[{index}]" for index in range(width))
    path.write_text(
        f"OPENQASM 3.0; qubit[{width}] q; {modifiers} @ gphase({angle}) {arguments};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    matrix = np.eye(1 << width, dtype=complex)
    matrix[selected, selected] = expected

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert Operator(circuit).data == pytest.approx(matrix, rel=0, abs=tolerance)


@pytest.mark.filterwarnings("error::PendingDeprecationWarning")
@pytest.mark.parametrize("operation", ["ctrl(3) @ x", "ctrl(2) @ cx"])
def test_native_multi_control_import_has_no_pending_deprecation_warning(
    tmp_path: Path, operation: str
) -> None:
    path = tmp_path / "native_multi_control.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit[4] q; '
        f"{operation} q[0], q[1], q[2], q[3];",
        encoding="utf-8",
    )
    expected = np.eye(16)
    expected[[7, 15]] = expected[[15, 7]]

    assert Operator(_load_qasm_circuit(path)).data == pytest.approx(expected)


@pytest.mark.parametrize(
    ("spelling", "ticks"),
    [
        ("9007199254740993.0", 2**53 + 1),
        ("9.007199254740993e15", 2**53 + 1),
        ("9_007_199_254_740_993.0", 2**53 + 1),
        ("0e+9999999999999999999999999", 0),
    ],
)
def test_integral_device_ticks_round_trip_without_binary64_rounding(
    tmp_path: Path, spelling: str, ticks: int
) -> None:
    path = tmp_path / "decimal_ticks.qasm"
    path.write_text(
        "OPENQASM 3.0; qubit q; "
        f"delay[{spelling} dt] q; box[( /* ticks */ {spelling}dt )] {{ reset q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert [(item.operation.duration, item.operation.unit) for item in circuit] == [
            (ticks, "dt"),
            (ticks, "dt"),
        ]


@pytest.mark.parametrize(
    "duration",
    [
        "9007199254740992.5dt",
        "1e-325dt",
        "1dt + 1e-325dt",
        "1e-9999999999999999999999999dt",
    ],
)
def test_fractional_delays_cannot_round_to_integral_device_ticks(
    tmp_path: Path, duration: str
) -> None:
    path = tmp_path / "fractional_ticks.qasm"
    path.write_text(f"OPENQASM 3.0; qubit q; delay[{duration}] q;", encoding="utf-8")

    with pytest.raises(
        typer.BadParameter, match=r"Integer duration is expected for 'dt'"
    ):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("version", "statement"),
    [
        (2, "rx(1e400) q[0];"),
        (2, "rx(1e300 * 1e300) q[0];"),
        (3, "rx(1e400) q[0];"),
        (3, "rx(1e300 * 1e300) q[0];"),
        (3, "gphase(1e400);"),
        (3, "delay[1e400ns] q[0];"),
        (3, "box[1e400ns] { reset q[0]; }"),
        (3, "gate wide a { rx(1e400) a; } wide q[0];"),
        (3, "if (bool(1e300 * 1e300)) { reset q[0]; }"),
    ],
)
def test_qasm_input_rejects_nonfinite_circuit_numbers(
    tmp_path: Path, version: int, statement: str
) -> None:
    path = tmp_path / "nonfinite.qasm"
    registers = (
        'include "qelib1.inc"; qreg q[1];'
        if version == 2
        else 'include "stdgates.inc"; qubit[1] q;'
    )
    path.write_text(f"OPENQASM {version}.0; {registers} {statement}", encoding="utf-8")

    with pytest.raises(typer.BadParameter, match="must be finite"):
        _load_qasm_circuit(path)
