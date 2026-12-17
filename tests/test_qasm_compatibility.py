# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from cmath import exp
from collections.abc import Callable
from math import pi, sin, sqrt
from operator import eq, lt
from pathlib import Path

import numpy as np
import pytest
import typer

pytest.importorskip("qiskit_qasm3_import")

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.classical import expr
from qiskit.quantum_info import Operator

from quport._phase import (
    _DeferredControlledPhaseGate,
    _DeferredPhaseDivision,
    _DeferredPhaseOperation,
    _DeferredPhaseProduct,
    _DeferredScalarPhaseGate,
)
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
    ("statement", "qubits", "clbits"),
    [
        ("x q[uint[2](3) + uint[2](1)];", [0], []),
        ("let wire = q[uint[2](3) + uint[2](2)]; x wire;", [1], []),
        ("c[uint[2](0) - uint[2](1)] = measure q[1];", [1], [3]),
        ("c[uint[2](2.0)] = measure q[uint[2](1.0)];", [1], [2]),
        ("x q[{uint[2](3) + uint[2](1), uint[2](2.0)}];", [0, 2], []),
        ("x q[uint[2](3) + uint[2](1):uint[2](1) + uint[2](1):3];", [0, 2], []),
    ],
)
def test_constant_typed_wire_selectors_round_trip_using_declared_widths(
    tmp_path: Path, statement: str, qubits: list[int], clbits: list[int]
) -> None:
    path = tmp_path / "typed_wire_selectors.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; bit[4] c; ' + statement,
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert [
            circuit.find_bit(bit).index for item in circuit.data for bit in item.qubits
        ] == qubits
        assert [
            circuit.find_bit(bit).index for item in circuit.data for bit in item.clbits
        ] == clbits


@pytest.mark.parametrize(
    "statement",
    [
        "x q[2:7];",
        "x q[7:-1:0];",
        "let selected = q[-7:-1]; x selected;",
        "c[0:4] = measure q[0:7];",
        "c[0:7] = measure q[0:4];",
        "delay[1dt] q[0:7];",
    ],
)
def test_wire_ranges_reject_endpoints_outside_the_register(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "wire_range_bounds.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[5] q; bit[5] c; ' + statement,
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="outside its register"):
        _load_qasm_circuit(path)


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


@pytest.mark.parametrize(
    ("modifiers", "argument", "scale", "offset", "selected"),
    [
        ("", "100000000000000000001 * theta", 1, 0.0, None),
        ("pow(2) @ ", "100000000000000000001 * theta", 2, 0.0, None),
        ("ctrl @ ", "theta * 100000000000000000001", 1, 0.0, 1),
        ("pow(2) @ ctrl @ ", "100000000000000000001 * theta", 2, 0.0, 1),
        ("negctrl @ inv @ ", "100000000000000000001 * theta + 0.125", -1, 0.125, 0),
    ],
)
def test_oversized_integer_phase_scale_survives_modifiers_and_reload(
    tmp_path: Path,
    modifiers: str,
    argument: str,
    scale: int,
    offset: float,
    selected: int | None,
) -> None:
    from fractions import Fraction

    path = tmp_path / "oversized_phase_scale.qasm"
    operand = " q" if selected is not None else ""
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; "
        f"{modifiers}gphase({argument}){operand};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    factor = 100000000000000000001
    theta = 1e-20
    expected_phase = exp(
        1j * float((Fraction(theta) * factor + Fraction(offset)) * scale)
    )
    expected = np.eye(2, dtype=complex)
    if selected is None:
        expected *= expected_phase
    else:
        expected[selected, selected] = expected_phase

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert any(
            factor in instruction.operation.factors
            for instruction in circuit.data
            if isinstance(
                instruction.operation,
                (_DeferredScalarPhaseGate, _DeferredControlledPhaseGate),
            )
        )
        bound = circuit.assign_parameters({"theta": theta})
        assert Operator(bound).data == pytest.approx(expected, rel=0, abs=5e-16)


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


@pytest.mark.parametrize(
    ("modifiers", "cancellation", "offset", "theta", "expected", "tolerance"),
    [
        ("ctrl", "ctrl", 0.125, 1e16, 0.125, 1e-15),
        ("ctrl", "ctrl", 1e-15, 0.0, 1e-15, 1e-18),
        ("pow(3) @ ctrl", "ctrl @ pow(3)", 0.125, 1e16, 0.375, 1e-15),
        ("negctrl @ inv", "negctrl", 0.125, 1e16, -0.125, 1e-15),
    ],
)
def test_wired_symbolic_phases_preserve_independent_offsets(
    tmp_path: Path,
    modifiers: str,
    cancellation: str,
    offset: float,
    theta: float,
    expected: float,
    tolerance: float,
) -> None:
    path = tmp_path / "symbolic_wired_phase.qasm"
    control = 0 if modifiers.startswith("negctrl") else 1
    opposite = "theta" if modifiers.endswith("@ inv") else "-theta"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; "
        f"{modifiers} @ gphase(theta + {offset}) q; "
        f"{cancellation} @ gphase({opposite}) q;",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    matrix = np.eye(2, dtype=complex)
    matrix[control, control] = exp(1j * expected)

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": theta})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=tolerance)


@pytest.mark.parametrize(
    ("statement", "width", "selected", "expected"),
    [
        ("ctrl @ gphase(theta * 1e308) q[0];", 1, 1, 0.5),
        ("negctrl @ ctrl(2) @ gphase(theta * 1e308) q[0],q[1],q[2];", 3, 6, 0.5),
        ("pow(2) @ ctrl @ gphase(theta * 1e308 + 0.125) q[0];", 1, 1, 1.25),
        ("ctrl @ gphase(0.125 - theta * 1e308) q[0];", 1, 1, -0.375),
        (
            "gate phase_around(a) target { ctrl @ gphase(a * 1e308) target; }"
            " phase_around(theta) q[0];",
            1,
            1,
            0.5,
        ),
    ],
)
def test_wired_large_phase_scales_bind_exactly_before_and_after_round_trip(
    tmp_path: Path, statement: str, width: int, selected: int, expected: float
) -> None:
    path = tmp_path / "deferred_wired_phase.qasm"
    path.write_text(
        f"OPENQASM 3.1; input float[64] theta; qubit[{width}] q; {statement}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    matrix = np.eye(1 << width, dtype=complex)
    matrix[selected, selected] = exp(1j * expected)

    for circuit in (loaded, reloaded):
        bound = circuit.assign_parameters({"theta": 5e-309})
        path.write_text(qasm3_text(bound), encoding="utf-8")
        for candidate in (bound, _load_qasm_circuit(path)):
            assert Operator(candidate).data == pytest.approx(matrix, rel=0, abs=1e-15)


@pytest.mark.parametrize(
    ("statement", "expected", "selected"),
    [
        ("gphase(theta * 2);", 2e-16, None),
        ("gphase(theta * -2);", -2e-16, None),
        ("gphase(theta * 1e12);", 1e-4, None),
        ("pow(2) @ gphase(theta);", 2e-16, None),
        ("ctrl @ gphase(theta * 2) q;", 2e-16, 1),
        ("negctrl @ gphase(theta * -1e12) q;", -1e-4, 0),
        (
            "gate phased(a) t { ctrl @ gphase(a * 1e12) t; } phased(theta) q;",
            1e-4,
            1,
        ),
    ],
)
def test_integer_phase_scales_preserve_tiny_inputs_through_reload_and_compilation(
    tmp_path: Path, statement: str, expected: float, selected: int | None
) -> None:
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    path = tmp_path / "small_scaled_phase.qasm"
    path.write_text(
        f"OPENQASM 3.1; input float[64] theta; qubit q; {statement}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    matrix = np.eye(2, dtype=complex)
    if selected is None:
        matrix *= exp(1j * expected)
    else:
        matrix[selected, selected] = exp(1j * expected)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": 1e-16})
        compiled = compile_distributed(bound, config, seed=0).physical_circuit
        binding_tolerance = abs(expected) * 2e-13
        synthesis_tolerance = 5e-16 if selected == 0 else binding_tolerance
        assert Operator(bound).data == pytest.approx(
            matrix, rel=0, abs=binding_tolerance
        )
        assert Operator(compiled).data == pytest.approx(
            matrix, rel=0, abs=synthesis_tolerance
        )
        if selected is None and abs(expected) == 2e-16:
            compiled_unbound = compile_distributed(
                circuit, config, seed=0
            ).physical_circuit
            assert Operator(
                compiled_unbound.assign_parameters({"theta": 1e-16})
            ).data == pytest.approx(matrix, rel=0, abs=binding_tolerance)


def test_unscaled_scalar_and_controlled_phases_still_compile_before_binding(
    tmp_path: Path,
) -> None:
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    path = tmp_path / "unscaled_phase.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; "
        "gphase(theta); ctrl @ gphase(theta) q;",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    compiled = compile_distributed(loaded, config, seed=0).physical_circuit
    bound = compiled.assign_parameters({"theta": 0.125})

    assert Operator(bound).data == pytest.approx(np.diag([exp(0.125j), exp(0.25j)]))


def test_scaled_scalar_phase_only_applies_each_term_once(tmp_path: Path) -> None:
    path = tmp_path / "scaled_scalar_offset.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; "
        "gphase(0.125 + theta * 1e12);",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        for theta in (1e-16, 1.25e-13):
            unitary = Operator(circuit.assign_parameters({"theta": theta})).data
            expected = np.eye(2) * exp((0.125 + theta * 1e12) * 1j)
            assert unitary == pytest.approx(expected, rel=0, abs=5e-16)


def test_doubled_mixed_control_phase_round_trips_before_binding(tmp_path: Path) -> None:
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    path = tmp_path / "doubled_mixed_control_phase.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit[2] q; "
        "ctrl @ negctrl @ gphase(2 * theta) q[0], q[1];",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=2, comm_qubits_per_qpu=0)

    for circuit in (loaded, _load_qasm_circuit(path)):
        compiled = compile_distributed(circuit, config, seed=0).physical_circuit
        for candidate in (circuit, compiled):
            unitary = Operator(candidate.assign_parameters({"theta": 1e-16})).data
            expected = np.diag([1, exp(2e-16j), 1, 1])
            assert unitary == pytest.approx(expected, rel=0, abs=2e-28)


@pytest.mark.parametrize("wired", [False, True])
def test_fractional_product_is_distinct_from_quotient_under_amplification(
    tmp_path: Path, wired: bool
) -> None:
    from fractions import Fraction

    theta = float.fromhex("0x0.002c2e1b755b5p-1022")
    path = tmp_path / "scaled_fractional_input.qasm"
    for expression, rounded in (
        ("0.1 * theta", theta * 0.1),
        ("theta / 10", theta / 10),
    ):
        control, operand = ("negctrl @ ", " q") if wired else ("", "")
        path.write_text(
            "OPENQASM 3.1; input float[64] theta; qubit q; "
            f"pow(1e308) @ {control}gphase({expression}){operand};",
            encoding="utf-8",
        )
        loaded = _load_qasm_circuit(path)
        path.write_text(qasm3_text(loaded), encoding="utf-8")
        expected = exp(complex(0, float(Fraction(rounded) * int(1e308))))
        for circuit in (loaded, _load_qasm_circuit(path)):
            bound = circuit.assign_parameters({"theta": theta})
            assert Operator(bound).data[0, 0] == pytest.approx(
                expected, rel=0, abs=1e-16
            )


@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize(
    ("argument", "value", "expected", "power"),
    [
        ("(theta * 0.1) / 2", 1e-16, 5e-18, ""),
        ("(theta / -2.5) * -3", 1e-16, (1e-16 / -2.5) * -3, ""),
        ("(theta * -1.25) / 3", 1e-16, (1e-16 * -1.25) / 3, ""),
        ("(theta * 0.1) / 2", 5e-323, 0, "pow(1e308) @ "),
        ("(theta / 2) * 0.1", 5e-323, 5e-324 * 1e308, "pow(1e308) @ "),
        ("(theta / 2) * 2", 5e-324, 0, "pow(1e308) @ "),
    ],
)
def test_literal_phase_chain_rounds_each_link_before_any_power(
    tmp_path: Path,
    wired: bool,
    argument: str,
    value: float,
    expected: float,
    power: str,
) -> None:
    path = tmp_path / "phase_arithmetic_chain.qasm"
    control, operand = ("ctrl @ ", " q") if wired else ("", "")
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; "
        f"{power}{control}gphase({argument}){operand};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    scalar = exp(1j * expected)
    matrix = np.diag([1 if wired else scalar, scalar])

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": value})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=4e-29)


def test_marked_phase_chain_keeps_compound_input_outside_recorded_steps(
    tmp_path: Path,
) -> None:
    path = tmp_path / "marked_phase_chain.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q;\n"
        "// quport: phase binding deferred chain 2\n"
        "ctrl @ pow(1) @ gphase(((theta * 2) * 0.1) / 2) q;\n",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        gate = circuit.data[0].operation
        assert isinstance(gate, _DeferredControlledPhaseGate)
        assert len(gate.operations) == 2
        assert not isinstance(gate.params[0], Parameter)
        bound = circuit.assign_parameters([0.125])
        matrix = np.diag([1, exp(0.0125j)])
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=1e-16)


@pytest.mark.parametrize(
    ("width", "theta", "tolerance"),
    [
        (3, 2e-323, 0.0),
        (3, -2e-323, 0.0),
        (4, 2e-16, 2e-30),
        (5, -2e-16, 2e-30),
        (6, 2e-16, 2e-30),
    ],
)
def test_wide_fractional_phase_changes_only_the_selected_state(
    tmp_path: Path, width: int, theta: float, tolerance: float
) -> None:
    path = tmp_path / "wide_small_phase.qasm"
    operands = ", ".join(f"q[{index}]" for index in range(width))
    path.write_text(
        f"OPENQASM 3.1; input float[64] theta; qubit[{width}] q; "
        f"negctrl(2) @ ctrl({width - 2}) @ gphase(theta * 0.5) {operands};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    selected = (1 << width) - 4
    expected = np.eye(1 << width, dtype=complex)
    expected[selected, selected] = exp(0.5j * theta)
    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": theta})
        np.testing.assert_allclose(
            Operator(bound).data, expected, atol=tolerance, rtol=0
        )


@pytest.mark.parametrize(
    ("width", "modifiers", "literal", "selected", "angle", "tolerance"),
    [
        (3, "ctrl(2) @ negctrl", "2e-323", 3, 2e-323, 0.0),
        (4, "ctrl(4)", "-1e-16", 15, -1e-16, 2e-30),
        (4, "pow(2) @ ctrl(4)", "5e-17", 15, 1e-16, 2e-30),
        (5, "negctrl(5)", "1e-16", 0, 1e-16, 2e-30),
        (6, "ctrl(2) @ negctrl(2) @ ctrl(2)", "1e-16", 51, 1e-16, 2e-30),
    ],
)
def test_authored_wide_small_numeric_phase_changes_only_its_selected_state(
    tmp_path: Path,
    width: int,
    modifiers: str,
    literal: str,
    selected: int,
    angle: float,
    tolerance: float,
) -> None:
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    path = tmp_path / "wide_numeric_phase.qasm"
    operands = ", ".join(f"q[{index}]" for index in range(width))
    path.write_text(
        f"OPENQASM 3.1; qubit[{width}] q; "
        f"{modifiers} @ gphase({literal}) {operands};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    expected = np.eye(1 << width, dtype=complex)
    expected[selected, selected] = exp(1j * angle)
    # The width-three subnormal phase has representable U parity rotations.
    # Native RZ would need an additional half of its smallest component.
    basis = ("u", "cx") if width == 3 else ("rz", "sx", "x", "cx")
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=width,
        comm_qubits_per_qpu=0,
        basis_gates=basis,
    )

    for circuit in (loaded, _load_qasm_circuit(path)):
        compiled = compile_distributed(circuit, config, seed=0).physical_circuit
        for candidate in (circuit, compiled):
            np.testing.assert_allclose(
                Operator(candidate).data, expected, atol=tolerance, rtol=0
            )


@pytest.mark.parametrize(
    ("width", "modifiers", "selected", "sign"),
    [
        (3, "inv @ ctrl(2) @ negctrl", 3, -1),
        (4, "negctrl(4)", 0, 1),
        (6, "ctrl(3) @ negctrl(2) @ ctrl", 39, 1),
    ],
)
def test_wide_bare_phase_preserves_tiny_input_and_still_compiles_unbound(
    tmp_path: Path, width: int, modifiers: str, selected: int, sign: int
) -> None:
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    path = tmp_path / "wide_bare_phase.qasm"
    operands = ", ".join(f"q[{i}]" for i in range(width))
    path.write_text(
        f"OPENQASM 3.1; input float[64] theta; qubit[{width}] q; "
        f"{modifiers} @ gphase(theta) {operands};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    config = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=width, comm_qubits_per_qpu=0
    )

    for circuit in (loaded, _load_qasm_circuit(path)):
        matrix = np.eye(1 << width, dtype=complex)
        matrix[selected, selected] = exp(sign * 1e-16j)
        bound = circuit.assign_parameters({"theta": 1e-16})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=5e-31)

        compiled = compile_distributed(circuit, config, seed=0).physical_circuit
        compiled_tiny = compiled.assign_parameters({"theta": 1e-16})
        np.testing.assert_allclose(
            Operator(compiled_tiny).data.diagonal().imag,
            matrix.diagonal().imag,
            rtol=0,
            atol=2e-30,
        )
        matrix[selected, selected] = exp(sign * 0.125j)
        bound = compiled.assign_parameters({"theta": 0.125})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=3e-13)


@pytest.mark.parametrize(
    ("statement", "expected", "can_compile_unbound"),
    [
        ("gphase(-0.5 * theta);", [-5e-17, -5e-17], True),
        ("ctrl @ gphase(theta / -2) q;", [0, -5e-17], True),
        ("negctrl @ gphase(theta * 0.5) q;", [5e-17, 0], True),
        ("gphase(theta / 0.25);", [4e-16, 4e-16], False),
    ],
)
def test_signed_fractional_inputs_round_trip(
    tmp_path: Path, statement: str, expected: list[float], can_compile_unbound: bool
) -> None:
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    path = tmp_path / "fractional_input.qasm"
    path.write_text(
        f"OPENQASM 3.1; input float[64] theta; qubit q; {statement}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    matrix = np.diag([exp(1j * value) for value in expected])

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": 1e-16})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=2e-28)
        compiled = compile_distributed(
            circuit if can_compile_unbound else bound, config, seed=0
        ).physical_circuit
        if can_compile_unbound:
            compiled = compiled.assign_parameters({"theta": 1e-16})
        assert Operator(compiled).data == pytest.approx(matrix, rel=0, abs=2e-28)


@pytest.mark.parametrize(
    "statement",
    [
        "gphase(-theta);",
        "gphase(theta * -1);",
        "gphase(theta / -1);",
        "inv @ gphase(theta);",
        "pow(-1) @ gphase(theta);",
    ],
)
def test_negative_unit_scalar_phase_preserves_a_tiny_binding(
    tmp_path: Path, statement: str
) -> None:
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    path = tmp_path / "negative_unit_phase.qasm"
    path.write_text(
        f"OPENQASM 3.1; input float[64] theta; qubit q; {statement}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    config = MultiQPUConfig(n_qpus=1, compute_qubits_per_qpu=1, comm_qubits_per_qpu=0)
    expected = np.eye(2) * exp(-1e-16j)

    for circuit in (loaded, _load_qasm_circuit(path)):
        compiled = compile_distributed(circuit, config, seed=0).physical_circuit
        for candidate in (circuit, compiled):
            bound = candidate.assign_parameters({"theta": 1e-16})
            assert Operator(bound).data == pytest.approx(expected, rel=0, abs=1e-30)


@pytest.mark.parametrize("offset", ["", "gphase(1e-16);"])
def test_bare_input_phase_preserves_a_negative_tiny_binding(
    tmp_path: Path, offset: str
) -> None:
    path = tmp_path / "bare_negative_phase.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; " f"gphase(theta); {offset}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    value = -2e-16 if offset else -1e-16
    expected = np.eye(2) * exp(-1e-16j)

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": value})
        assert Operator(bound).data == pytest.approx(expected, rel=0, abs=1e-30)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2*pi + 1e-16", 1e-16),
        ("2*pi - 1e-16", -1e-16),
        ("2*pi + 1e-15", 8.881784197001252e-16),
        ("2*pi + 1e-16 + theta", 1e-16),
        ("theta + 2*pi + 1e-16", 1e-16),
        ("2*pi + ((1e16 + 1e-16) - 1e16)", 0.0),
        ("(theta + 2*pi) / 2", pi),
    ],
)
def test_additive_named_full_turn_keeps_a_small_remainder(
    tmp_path: Path, expression: str, expected: float
) -> None:
    path = tmp_path / "named_turn_offset.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; " f"gphase({expression});",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    matrix = np.eye(2) * exp(1j * expected)

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": 0.0})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=1e-30)


@pytest.mark.parametrize(
    ("width", "modifiers", "argument", "value", "selected", "angle"),
    [
        (1, "ctrl", "2*pi + 1e-16", None, 1, 1e-16),
        (1, "negctrl", "2*pi - 1e-16", None, 0, -1e-16),
        (1, "pow(0.5) @ ctrl", "2*pi - 1e-16", None, 1, -5e-17),
        (2, "ctrl @ negctrl", "2*pi + 1e-16 + theta", 0.0, 1, 1e-16),
        (3, "ctrl(2) @ negctrl", "theta * 0.5 + 2*pi + 1e-16", 2e-16, 3, 2e-16),
        (4, "pow(2) @ ctrl(2) @ negctrl(2)", "2*pi + 5e-17", None, 3, 1e-16),
        (1, "ctrl", "(theta + 2*pi) / 2", 0.0, 1, pi),
        (1, "ctrl", "2*pi + ((1e16 + 1e-16) - 1e16)", None, 1, 0.0),
        (1, "ctrl", "2*pi + 1e-15", None, 1, 2 * pi + 1e-15),
    ],
)
def test_wired_named_full_turn_preserves_rounded_away_offsets(
    tmp_path: Path,
    width: int,
    modifiers: str,
    argument: str,
    value: float | None,
    selected: int,
    angle: float,
) -> None:
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    path = tmp_path / "wired_turn_offset.qasm"
    inputs = "input float[64] theta; " if value is not None else ""
    operands = ", ".join(f"q[{wire}]" for wire in range(width))
    path.write_text(
        f"OPENQASM 3.1; {inputs}qubit[{width}] q; "
        f"{modifiers} @ gphase({argument}) {operands};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    expected = np.eye(1 << width, dtype=complex)
    expected[selected, selected] = exp(1j * angle)
    config = MultiQPUConfig(
        n_qpus=1, compute_qubits_per_qpu=width, comm_qubits_per_qpu=0
    )

    for circuit in (loaded, _load_qasm_circuit(path)):
        if value is not None:
            circuit = circuit.assign_parameters({"theta": value})
        np.testing.assert_allclose(Operator(circuit).data, expected, atol=2e-30, rtol=0)
        if 0 < abs(angle) < 1e-15:
            compiled = compile_distributed(circuit, config, seed=0).physical_circuit
            np.testing.assert_allclose(
                Operator(compiled).data, expected, atol=2e-30, rtol=0
            )


@pytest.mark.parametrize(
    ("statement", "expected"),
    [("gphase(theta / 1e-320);", [1, 1]), ("ctrl @ gphase(theta / 1e-320) q;", [0, 1])],
)
def test_nonzero_subnormal_divisor_binds_without_reciprocal_overflow(
    tmp_path: Path, statement: str, expected: list[int]
) -> None:
    path = tmp_path / "tiny_divisor.qasm"
    path.write_text(
        f"OPENQASM 3.1; input float[64] theta; qubit q; {statement}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    matrix = np.diag([exp(1j * value) for value in expected])

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": 1e-320})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=5e-16)


@pytest.mark.parametrize("divisor", [1e-320, 1e-300])
@pytest.mark.parametrize(
    ("expression", "quotient_sign", "offset", "control", "operand", "selected"),
    [
        ("{q} + 0.125", 1, 0.125, "", "", [0, 1, 2, 3]),
        ("0.125 - {q}", -1, 0.125, "negctrl @ ", " q[0]", [0, 2]),
        ("-({q} - 0.25)", -1, 0.25, "ctrl @ negctrl @ ", " q[0], q[1]", [1]),
        ("-0.25 + ({q} - 0.125)", 1, -0.375, "ctrl @ ", " q[1]", [2, 3]),
        ("{q} + (0.5 - 0.375)", 1, 0.125, "ctrl @ ", " q[1]", [2, 3]),
    ],
)
def test_tiny_literal_phase_quotient_recovers_independent_offsets(
    tmp_path: Path,
    divisor: float,
    expression: str,
    quotient_sign: int,
    offset: float,
    control: str,
    operand: str,
    selected: list[int],
) -> None:
    path = tmp_path / "tiny_quotient_offset.qasm"
    quotient = f"theta / {divisor!r}"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit[2] q; "
        f"pow(3) @ {control}gphase({expression.format(q=quotient)}){operand}; "
        f"pow({-3 * quotient_sign}) @ {control}gphase({quotient}){operand};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    matrix = np.eye(4, dtype=complex)
    matrix[selected, selected] = exp(3j * offset)

    for circuit in (loaded, _load_qasm_circuit(path)):
        # At this input, combining the quotient with the offset before
        # applying the gate would round away the entire offset.
        bound = circuit.assign_parameters({"theta": divisor * 2**53})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=5e-16)


def test_phase_quotient_recovery_rejects_a_zero_divisor_with_offset(
    tmp_path: Path,
) -> None:
    path = tmp_path / "zero_divisor_offset.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; gphase(theta / 0.0 + 0.125);",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_inverse_power_between_mixed_controls_keeps_independent_phases(
    tmp_path: Path,
) -> None:
    path = tmp_path / "inverse_power.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; input float[64] theta; qubit[3] q; '
        "gate g(a) w { gphase(1e16); gphase(a); x w; } "
        "negctrl @ pow(-1) @ ctrl @ g(theta) q[0], q[1], q[2];",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    matrix = np.eye(8, dtype=complex)
    matrix[2, 2] = matrix[6, 6] = 0
    matrix[2, 6] = matrix[6, 2] = exp(-1e16j) * exp(-0.375j)

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": 0.375})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=1e-14)


@pytest.mark.parametrize(
    ("operation", "selected"),
    [
        ("scaled(theta) q[0];", [0, 1, 2, 3]),
        ("negctrl @ scaled(theta) q[0], q[1];", [0, 2]),
    ],
)
def test_custom_scalar_phase_keeps_its_scale_when_binding(
    tmp_path: Path, operation: str, selected: list[int]
) -> None:
    path = tmp_path / "custom_scaled_phase.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit[2] q; "
        "gate inner(a) t { gphase(a * 1e12); gphase(a * 2.5); } "
        f"gate scaled(a) t {{ inner(a) t; }} {operation}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    expected = np.eye(4, dtype=complex)
    expected[selected, selected] = exp(1j * 1e-4) * exp(1j * 2.5e-16)

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": 1e-16})
        assert Operator(bound).data == pytest.approx(expected, rel=0, abs=1e-16)


@pytest.mark.parametrize(
    ("statements", "angle"),
    [
        ("gate g(a,b) t { p(a-b) t; } g(b,a) q;", 0.125),
        ("gate g(x,b) t { p(x-b) t; } g(a+b,a) q;", 0.25),
        (
            "gate g(a,b) t { p(a-b) t; } "
            "gate nested(a,b) t { g(b,a) t; } nested(a,b) q;",
            0.125,
        ),
        (
            "gate g(a,b) t { p(a-b) t; } "
            "gate nested(a,b) t { g(b,a) t; } nested(b,a) q;",
            -0.125,
        ),
    ],
)
def test_gate_arguments_bind_across_matching_formal_names(
    tmp_path: Path, statements: str, angle: float
) -> None:
    path = tmp_path / "gate_formal_names.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; '
        f"input float[64] a; input float[64] b; qubit q; {statements}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"a": 0.125, "b": 0.25})
        expected = np.diag([1, exp(1j * angle)])
        assert Operator(bound).data == pytest.approx(expected, rel=0, abs=1e-16)


def test_gate_formal_name_repair_keeps_native_angle_grammar(tmp_path: Path) -> None:
    path = tmp_path / "unsupported_gate_angle.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; '
        "input float[64] a; input float[64] b; qubit q; "
        "gate g(a,b) t { rx(a ** 2) t; } g(b,a) q;",
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="unsupported binary operation"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("nested", [False, True])
def test_wired_gate_formals_keep_separate_scopes_for_repeated_calls(
    tmp_path: Path, nested: bool
) -> None:
    path = tmp_path / "wired_gate_scope.qasm"
    definitions = "gate inner(a, b) t { ctrl @ gphase(a - b) t; } "
    if nested:
        definitions += "gate outer(a, b) t { inner(b, a) t; } "
        calls = "outer(a, b) q[0]; outer(b, a) q[1];"
    else:
        calls = "inner(b, a) q[0]; inner(a, b) q[1];"
    path.write_text(
        "OPENQASM 3.1; input float[64] a; input float[64] b; "
        f"{definitions}qubit[2] q; {calls}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    matrix = np.diag([1, exp(0.25j), exp(-0.25j), 1])

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert {parameter.name for parameter in circuit.parameters} == {"a", "b"}
        bound = circuit.assign_parameters({"a": 0.125, "b": 0.375})
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=5e-16)


@pytest.mark.parametrize("wrapped", [False, True])
def test_repeated_ordinary_gate_calls_bind_box_contents_independently(
    tmp_path: Path, wrapped: bool
) -> None:
    path = tmp_path / "ordinary_boxed_gate.qasm"
    definition = "gate g(a) x,y { box { negctrl @ p(a) x,y; } } "
    gate = "g"
    if wrapped:
        definition += "gate outer(a) x,y { g(a) x,y; } "
        gate = "outer"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[2] q; '
        f"{definition}{gate}(0.25) q[0],q[1]; {gate}(0.5) q[0],q[1];",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        for call, angle in zip(circuit.data, (0.25, 0.5), strict=True):
            assert call.operation.params == [angle]
            (instruction,) = call.operation.definition.data
            if wrapped:
                (instruction,) = instruction.operation.definition.data
            (body,) = instruction.operation.blocks
            (boxed_gate,) = body.data
            assert boxed_gate.operation.params == [angle]
            assert Operator(boxed_gate.operation).data == pytest.approx(
                np.diag([1, 1, exp(1j * angle), 1]), rel=0, abs=5e-16
            )


def test_repeated_gate_calls_bind_boxed_wired_phases_independently(
    tmp_path: Path,
) -> None:
    path = tmp_path / "boxed_gate_scope.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] a; input float[64] b; "
        "gate g(a, b) t { box { ctrl @ gphase(a * 0.5) t; } "
        "ctrl @ gphase(a - b) t; } "
        "qubit[2] q; g(b, a) q[0]; g(a, b) q[1];",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"a": 0.125, "b": 0.375})
        for call, first in zip(bound.data, (0.375, 0.125), strict=True):
            box = call.operation.definition.data[0].operation
            (body,) = box.blocks
            assert Operator(body).data == pytest.approx(
                np.diag([1, exp(0.5j * first)]), rel=0, abs=5e-16
            )


def test_box_only_gate_binds_same_named_phase_formals(tmp_path: Path) -> None:
    path = tmp_path / "box_only_gate_scope.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] a; input float[64] b; "
        "gate g(a, b) t { box { ctrl @ gphase(a - b) t; } } "
        "qubit q; g(b, a) q;",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"a": 0.125, "b": 0.375})
        (call,) = bound.data
        (box,) = call.operation.definition.data
        (body,) = box.operation.blocks
        assert Operator(body).data == pytest.approx(
            np.diag([1, exp(0.25j)]), rel=0, abs=5e-16
        )


def test_repeated_boxed_gate_calls_bind_noncolliding_formals(tmp_path: Path) -> None:
    path = tmp_path / "distinct_box_formals.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] a; input float[64] b; "
        "gate g(x, y) t { box { ctrl @ gphase(x * 0.5) t; "
        "ctrl @ gphase(y * 0.25) t; } } "
        "qubit[2] q; g(a, b) q[0]; g(b, a) q[1];",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"a": 0.125, "b": 0.375})
        for call, angle in zip(bound.data, (0.15625, 0.21875), strict=True):
            (box,) = call.operation.definition.data
            (body,) = box.operation.blocks
            assert Operator(body).data == pytest.approx(
                np.diag([1, exp(1j * angle)]), rel=0, abs=5e-16
            )


def test_wired_deferred_quotient_keeps_the_binding_order_and_control_state(
    tmp_path: Path,
) -> None:
    path = tmp_path / "deferred_wired_quotient.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q;\n"
        "// quport: phase binding deferred quotient\n"
        "pow(1e308) @ negctrl @ gphase(sin(theta / 2.5)) q;\n",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")
    reloaded = _load_qasm_circuit(path)
    matrix = np.diag([exp(0.2j), 1])

    for circuit in (original, reloaded):
        bound = circuit.assign_parameters({"theta": 5e-309})
        path.write_text(qasm3_text(bound), encoding="utf-8")
        reload = _load_qasm_circuit(path)
        for candidate in (bound, reload):
            operation = candidate.data[0].operation
            assert isinstance(operation, _DeferredControlledPhaseGate)
            assert operation.ctrl_state == 0
            assert operation.division is not None
            assert operation.division.divisor == 2.5
            assert operation.division.function == "sin"
            assert Operator(candidate).data == pytest.approx(matrix, rel=0, abs=1e-15)


@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize(
    ("operations", "scale", "value", "scalar"),
    [
        ((_DeferredPhaseDivision(-2.5, "sqrt"),), 1e162, -1e-323, sqrt(5e-324)),
        ((_DeferredPhaseDivision(0.25, "sqrt"),), 1e162, 5e-324, sqrt(2e-323)),
        ((_DeferredPhaseDivision(0.25, "sin"),), 1e308, 5e-324, sin(2e-323)),
        (
            (_DeferredPhaseDivision(2.5, "sin"), _DeferredPhaseProduct(0.5)),
            1e308,
            5e-309,
            sin(5e-309 / 2.5) * 0.5,
        ),
        (
            (_DeferredPhaseProduct(0.5), _DeferredPhaseDivision(-2.5, "sqrt")),
            1e162,
            -2e-323,
            sqrt(5e-324),
        ),
    ],
)
def test_saved_deferred_phase_functions_keep_ordered_arithmetic(
    tmp_path: Path,
    wired: bool,
    operations: tuple[_DeferredPhaseOperation, ...],
    scale: float,
    value: float,
    scalar: float,
) -> None:
    path = tmp_path / "saved_deferred_function.qasm"
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    factors = (int(scale),)
    if wired:
        circuit.append(
            _DeferredControlledPhaseGate(theta, factors, 1, 1, operations=operations),
            [0],
        )
    else:
        circuit.append(
            _DeferredScalarPhaseGate(theta, factors, operations=operations), []
        )
    path.write_text(qasm3_text(circuit), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    restored = loaded.data[0].operation
    assert isinstance(
        restored, (_DeferredControlledPhaseGate, _DeferredScalarPhaseGate)
    )
    assert restored.operations == operations
    phase = exp(1j * (scalar * scale))
    matrix = np.diag([1 if wired else phase, phase])
    bound = loaded.assign_parameters({"theta": value})
    assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=5e-16)


@pytest.mark.parametrize("divisor", [0.25, -0.25])
def test_authored_square_root_rounds_division_by_small_nonzero_literal(
    tmp_path: Path, divisor: float
) -> None:
    path = tmp_path / "authored_sqrt_quotient.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; "
        f"pow(1e162) @ gphase(sqrt(theta / {divisor}));",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    theta = 5e-324 if divisor > 0 else -5e-324
    phase = exp(1j * (sqrt(theta / divisor) * 1e162))
    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": theta})
        assert Operator(bound).data == pytest.approx(
            np.eye(2) * phase, rel=0, abs=5e-16
        )


@pytest.mark.parametrize(
    ("statement", "value", "expected"),
    [
        ("gphase(sqrt(theta / 1e-320));", 1e-320, 1.0),
        ("pow(2) @ gphase(sin(theta / 1e-320));", 1e-320, 2 * sin(1.0)),
        ("gphase(0.125 - sqrt(theta / -1e-320));", -1e-320, -0.875),
        ("gphase(-sqrt((-theta) / 1e-320));", -1e-320, -1.0),
    ],
)
def test_phase_function_rounds_a_quotient_without_forming_its_reciprocal(
    tmp_path: Path, statement: str, value: float, expected: float
) -> None:
    path = tmp_path / "phase_function_tiny_divisor.qasm"
    path.write_text(
        f"OPENQASM 3.1; input float[64] theta; qubit q; {statement}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": value})
        matrix = np.eye(2) * exp(1j * expected)
        assert Operator(bound).data == pytest.approx(matrix, rel=0, abs=5e-16)


@pytest.mark.parametrize(
    ("modifiers", "argument", "exponent", "controlled"),
    [
        ("pow(5)", "theta", 5, False),
        ("pow(-2)", "theta", -2, False),
        ("pow(0)", "theta", 0, False),
        ("ctrl @ pow(3)", "theta", 3, True),
        ("pow(-2) @ ctrl", "theta", -2, True),
        ("pow(5)", "0.375", 5, False),
    ],
)
def test_integer_gate_powers_round_trip_with_bound_and_symbolic_angles(
    tmp_path: Path, modifiers: str, argument: str, exponent: int, controlled: bool
) -> None:
    path = tmp_path / "integer_gate_power.qasm"
    symbolic = argument == "theta"
    declaration = "input float[64] theta; " if symbolic else ""
    qubits = "qubit[2] q; " if controlled else "qubit[1] q; "
    operands = "q[0], q[1]" if controlled else "q[0]"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; '
        f"{declaration}{qubits}gate work(a) t {{ rx(a) t; h t; }} "
        f"{modifiers} @ work({argument}) {operands};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    base = QuantumCircuit(1)
    base.rx(0.375, 0)
    base.h(0)
    expected = np.linalg.matrix_power(Operator(base).data, exponent)
    if controlled:
        matrix = np.eye(4, dtype=complex)
        matrix[np.ix_([1, 3], [1, 3])] = expected
        expected = matrix

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert circuit.num_parameters == int(symbolic)
        if symbolic:
            circuit = circuit.assign_parameters({"theta": 0.375})
        assert Operator(circuit).data == pytest.approx(expected, rel=0, abs=3e-15)


def test_integer_builtin_gate_power_round_trips_without_a_matrix_parameter(
    tmp_path: Path,
) -> None:
    path = tmp_path / "builtin_integer_power.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; pow(3) @ h q;',
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    expected = QuantumCircuit(1)
    expected.h(0)
    for circuit in (loaded, _load_qasm_circuit(path)):
        assert Operator(circuit).data == pytest.approx(Operator(expected).data)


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
