# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from cmath import exp
from collections.abc import Callable
from math import pi, sin, sqrt, ulp
from operator import (
    add,
    and_,
    eq,
    floordiv,
    ge,
    gt,
    le,
    lshift,
    lt,
    mul,
    ne,
    or_,
    rshift,
    sub,
    xor,
)
from pathlib import Path

import numpy as np
import pytest
import typer

pytest.importorskip("qiskit_qasm3_import")

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import Clbit, Duration, Parameter, ParameterExpression
from qiskit.circuit.classical import expr, types
from qiskit.converters import circuit_to_dag, dag_to_circuit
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


def test_standalone_variables_keep_declarations_and_initializer_order(
    tmp_path: Path,
) -> None:
    path = tmp_path / "classical_declarations.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "bool armed; h q; uint[5] count = 7; armed = count[2]; "
        "if (armed) { x q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        armed, count = circuit.iter_declared_vars()
        assert armed.name == "armed" and armed.type == types.Bool()
        assert count.name == "count" and count.type == types.Uint(5)
        assert [item.operation.name for item in circuit.data] == [
            "h",
            "store",
            "store",
            "if_else",
        ]
        initializer = circuit.data[1].operation
        assert initializer.lvalue == count
        assert initializer.rvalue == expr.lift(7, types.Uint(5))
        assert circuit.data[2].operation.rvalue == expr.index(count, 2)
        assert circuit.data[3].operation.condition == armed


def test_unused_boolean_declaration_can_load_on_its_own(tmp_path: Path) -> None:
    path = tmp_path / "unused_bool.qasm"
    path.write_text("OPENQASM 3.0; bool spare;", encoding="utf-8")
    circuit = _load_qasm_circuit(path)

    (variable,) = circuit.iter_declared_vars()
    assert variable.name == "spare" and variable.type == types.Bool()
    assert not circuit.data


def test_classical_inputs_round_trip_as_runtime_variables(tmp_path: Path) -> None:
    from quport.pipeline import _translate_to_basis

    original = QuantumCircuit(1)
    enabled = original.add_input("enabled", types.Bool())
    mode = original.add_input("mode", types.Uint(3))
    total = original.add_var(expr.Var.new("total", types.Uint(4)), 0)
    theta = Parameter("theta")
    with original.if_test(enabled):
        with original.if_test(expr.equal(mode, 4)):
            original.store(total, expr.cast(expr.add(mode, 1), types.Uint(4)))
            original.rx(theta, 0)

    path = tmp_path / "classical_inputs.qasm"
    path.write_text(qasm3_text(original), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, loaded, compiled, _load_qasm_circuit(path)):
        variables = {variable.name: variable for variable in circuit.iter_input_vars()}
        assert {name: var.type for name, var in variables.items()} == {
            "enabled": types.Bool(),
            "mode": types.Uint(3),
        }
        assert tuple(parameter.name for parameter in circuit.parameters) == ("theta",)
        (total,) = circuit.iter_declared_vars()
        outer = circuit.data[1].operation
        assert outer.condition == variables["enabled"]
        (branch,) = outer.blocks
        assert set(branch.iter_captured_vars()) == {total, variables["mode"]}
        bound = circuit.assign_parameters({"theta": 0.125})
        for inputs, expected in (
            ({"enabled": False, "mode": 4}, (0, [])),
            ({"enabled": True, "mode": 3}, (0, [])),
            ({"enabled": True, "mode": 4}, (5, [0.125])),
        ):
            assert _run_typed_loop(bound, inputs=inputs) == expected


@pytest.mark.parametrize(
    ("declaration", "dtype"), [("bool", types.Bool()), ("uint[65]", types.Uint(65))]
)
def test_unused_classical_input_keeps_its_type(
    tmp_path: Path, declaration: str, dtype: types.Type
) -> None:
    path = tmp_path / "unused_classical_input.qasm"
    path.write_text(f"OPENQASM 3.0; input {declaration} spare;", encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        (variable,) = circuit.iter_input_vars()
        assert variable.name == "spare" and variable.type == dtype
        assert not circuit.data and not circuit.num_declared_vars


@pytest.mark.parametrize(
    "declaration",
    [
        "input uint[0] value;",
        "input int[3] value;",
        "output bool value;",
        "output uint[3] value;",
        "if (true) { input bool value; }",
    ],
)
def test_unsupported_classical_io_retains_import_error(
    tmp_path: Path, declaration: str
) -> None:
    path = tmp_path / "unsupported_classical_io.qasm"
    path.write_text(f"OPENQASM 3.0; {declaration}", encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_unused_typed_loop_keeps_an_outer_switch_selector(tmp_path: Path) -> None:
    path = tmp_path / "captured_selector.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; uint[3] mode = 1; '
        "for uint[3] i in [uint[3](1):uint[3](3)] { "
        "switch (mode) { case 1 { x q; } default { h q; } } }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    exported = qasm3_text(original)
    assert "for uint[3]" in exported
    path.write_text(exported, encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        (mode,) = circuit.iter_declared_vars()
        values, _, body = circuit.data[1].operation.params
        assert tuple(values) == (1, 2, 3)
        assert tuple(body.iter_captured_vars()) == (mode,)
        switch = body.data[0].operation
        assert switch.target == mode
        assert [block.data[0].operation.name for block in switch.blocks] == ["x", "h"]


def test_unused_stretch_declaration_can_load_on_its_own(tmp_path: Path) -> None:
    path = tmp_path / "unused_stretch.qasm"
    path.write_text("OPENQASM 3.0; stretch pad;", encoding="utf-8")
    circuit = _load_qasm_circuit(path)

    (stretch,) = circuit.iter_declared_stretches()
    assert stretch.name == "pad"
    assert not circuit.data


def test_unsigned_variable_initializers_and_assignments_can_widen(
    tmp_path: Path,
) -> None:
    path = tmp_path / "widening_assignments.qasm"
    path.write_text(
        "OPENQASM 3.0; uint[3] low = 1; uint[5] high = low; high = uint[4](3);",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        low, high = circuit.iter_declared_vars()
        initializer, assignment = (item.operation for item in circuit.data[1:])
        assert initializer.lvalue == assignment.lvalue == high
        assert initializer.rvalue == expr.cast(low, types.Uint(5))
        assert assignment.rvalue == expr.cast(
            expr.cast(3, types.Uint(4)), types.Uint(5)
        )


def test_declared_classical_variables_round_trip_with_nested_captures(
    tmp_path: Path,
) -> None:
    circuit = QuantumCircuit(1, 3)
    trigger, output, status = circuit.clbits
    count = circuit.add_var(expr.Var.new("count", types.Uint(4)), 3)
    with circuit.if_test((trigger, True)):
        flag = circuit.add_var("flag", expr.index(count, 2))
        circuit.store(output, flag)
        with circuit.if_test(flag):
            circuit.x(0)
            circuit.store(flag, expr.logic_not(output))
            circuit.store(status, flag)
    source = qasm3_text(circuit)
    path = tmp_path / "captured_variables.qasm"
    path.write_text(source, encoding="utf-8")

    loaded = _load_qasm_circuit(path)
    (count,) = loaded.iter_declared_vars()
    (branch,) = loaded.data[1].operation.blocks
    (flag,) = branch.iter_declared_vars()
    assert tuple(branch.iter_captured_vars()) == (count,)
    assert branch.data[0].operation.rvalue == expr.index(count, 2)
    inner_if = branch.data[2].operation
    assert inner_if.condition == flag
    (inner,) = inner_if.blocks
    assert tuple(inner.iter_captured_vars()) == (flag,)
    assert inner.data[1].operation.lvalue == flag
    assert qasm3_text(loaded) == source


@pytest.mark.parametrize("unsigned", [False, True])
def test_declaration_can_shadow_an_earlier_variable_capture(
    tmp_path: Path, unsigned: bool
) -> None:
    declaration = (
        "uint[5] flag = uint[2](3);" if unsigned else "bool flag; flag = true;"
    )
    read = "flag[1]" if unsigned else "flag"
    path = tmp_path / "variable_shadow.qasm"
    path.write_text(
        "OPENQASM 3.0; bit[4] out; bool flag = false; "
        f"if (out[0]) {{ out[1] = flag; {declaration} out[2] = {read}; }} "
        "else { bool flag = true; out[2] = flag; } "
        "out[3] = flag; bool quport_local_0;",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    source = qasm3_text(original)
    path.write_text(source, encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        outer, reserved = circuit.iter_declared_vars()
        branch, alternate = circuit.data[1].operation.blocks
        (local,) = branch.iter_declared_vars()
        (uncaptured_shadow,) = alternate.iter_declared_vars()
        assert tuple(branch.iter_captured_vars()) == (outer,)
        assert local.name not in {outer.name, reserved.name}
        assert uncaptured_shadow.name == outer.name
        first, initializer, last = (item.operation for item in branch.data)
        assert first.rvalue == outer
        assert initializer.lvalue == local
        assert last.rvalue == (expr.index(local, 1) if unsigned else local)
        assert circuit.data[2].operation.rvalue == outer
        assert qasm3_text(circuit) == source


def test_stretch_declaration_can_shadow_an_earlier_timing_capture(
    tmp_path: Path,
) -> None:
    path = tmp_path / "stretch_shadow.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit[1] q; stretch gap; '
        "box { delay[gap] q[0]; stretch gap; delay[gap + 3dt] q[0]; "
        "box[gap] { x q[0]; } } delay[gap] q[0];",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    source = qasm3_text(original)
    path.write_text(source, encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        (outer,) = circuit.iter_declared_stretches()
        (body,) = circuit.data[0].operation.blocks
        (local,) = body.iter_declared_stretches()
        assert tuple(body.iter_captured_stretches()) == (outer,)
        assert local.name != outer.name
        first, last, nested = (item.operation for item in body.data)
        assert first.duration == outer
        assert last.duration == expr.add(local, Duration.dt(3))
        assert nested.duration == local
        assert circuit.data[1].operation.duration == outer
        assert qasm3_text(circuit) == source


def test_delay_and_box_durations_round_trip_with_lexical_stretches(
    tmp_path: Path,
) -> None:
    circuit = QuantumCircuit(1)
    gap = circuit.add_stretch("gap")
    circuit.delay(gap, 0)
    with circuit.box():
        spacing = circuit.add_stretch("spacing")
        circuit.delay(expr.add(Duration.ns(2), expr.mul(gap, 2)), 0)
        with circuit.box(duration=expr.add(spacing, Duration.dt(7)), unit="expr"):
            circuit.x(0)
    source = qasm3_text(circuit)
    path = tmp_path / "scoped_timing.qasm"
    path.write_text(source, encoding="utf-8")

    loaded = _load_qasm_circuit(path)
    (gap,) = loaded.iter_declared_stretches()
    delay, outer_box = (item.operation for item in loaded.data)
    assert delay.unit == "expr" and delay.duration == gap
    (body,) = outer_box.blocks
    (spacing,) = body.iter_declared_stretches()
    assert tuple(body.iter_captured_stretches()) == (gap,)
    compound_delay, inner_box = (item.operation for item in body.data)
    assert compound_delay.duration == expr.add(Duration.ns(2), expr.mul(gap, 2))
    assert inner_box.unit == "expr"
    assert inner_box.duration == expr.add(spacing, Duration.dt(7))
    assert qasm3_text(loaded) == source


@pytest.mark.parametrize("cast", ["{value}", "int[8]({value})"])
@pytest.mark.parametrize(
    ("form", "expression", "magnitude", "unit", "divisor_value"),
    [
        ("delay", "4dt / {divisor}", 4, "dt", 1),
        ("box", "4ns / {divisor}", 4, "s", 1),
        ("delay", "4ns * (1.0 / {divisor})", 4, "s", 1),
        ("box", "3ns + (4ns / {divisor})", 7, "s", 1),
        ("delay", "0ns / {divisor}", 0, "s", 1),
        ("delay", "4ns / {divisor}", 4, "s", 3),
        ("delay", "4ns * (int[8](1.0 / {divisor}) ** int[8](0))", 4, "s", 1),
    ],
)
def test_duration_round_trip_when_nonzero_divisor_rounds_to_zero(
    tmp_path: Path,
    form: str,
    expression: str,
    magnitude: int,
    unit: str,
    divisor_value: int,
    cast: str,
) -> None:
    from fractions import Fraction

    from quport.pipeline import _translate_to_basis
    from quport.schedule import _constant_duration_value

    divisor = cast.format(
        value=f"((72057594037927936.0 + {divisor_value}.0) - 72057594037927936.0)"
    )
    authored_duration = expression.format(divisor=divisor)
    statement = (
        f"delay[{authored_duration}] q;"
        if form == "delay"
        else f"box[{authored_duration}] {{ reset q; }}"
    )
    path = tmp_path / "rounded_timing_divisor.qasm"
    path.write_text(f"OPENQASM 3.0; qubit q; {statement}", encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("u", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")
    exact = Fraction(magnitude, divisor_value * (10**9 if unit == "s" else 1))

    for circuit in (loaded, compiled):
        (instruction,) = circuit.data
        assert instruction.operation.name == form
        duration = instruction.operation.duration
        assert isinstance(duration, expr.Expr)
        assert _constant_duration_value(duration) == (exact, None, unit)

    (restored,) = _load_qasm_circuit(path).data
    assert restored.operation.name == form
    if divisor_value == 1:
        assert restored.operation.duration == magnitude
        assert restored.operation.unit == ("ns" if unit == "s" else unit)
    else:
        duration = restored.operation.duration
        assert isinstance(duration, expr.Expr)
        value = _constant_duration_value(duration)
        assert value is not None
        reloaded_exact, rounded, reloaded_unit = value
        assert (reloaded_exact, reloaded_unit) == (exact, unit)
        assert rounded == pytest.approx(float(exact), rel=1e-15, abs=0)


@pytest.mark.parametrize(
    "scalar", ["int[8]({low} - {high})", "-int[8]({high} - {low})"]
)
def test_negative_signed_timing_cast_retains_rounding(
    tmp_path: Path, scalar: str
) -> None:
    from fractions import Fraction

    from quport.pipeline import _translate_to_basis
    from quport.schedule import _constant_duration_value

    written = scalar.format(
        high="float[64](9007199254740993)", low="float[64](9007199254740992)"
    )
    path = tmp_path / "signed_timing_rounding.qasm"
    path.write_text(
        f"OPENQASM 3.0; qubit q; delay[2ns + 1ns * {written}] q;",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("u", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")
    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        duration = circuit.data[0].operation.duration
        assert isinstance(duration, expr.Expr)
        assert _constant_duration_value(duration) == (Fraction(1, 10**9), 2e-9, "s")


@pytest.mark.parametrize(
    ("duration", "exact", "rounded"),
    [
        ("4dt * uint[1]({positive} > 0)", 4, 0),
        ("4dt * uint[1]({negative} < 0)", 4, 0),
        ("4dt * uint[1]({negative} == {positive})", 0, 4),
        ("4dt / ({positive} + int[8](1))", 2, 4),
        ("4dt * (int[8](2) + {negative})", 4, 8),
        ("2dt + 1dt * ({negative} - int[8](1))", 0, 1),
        ("6dt + 2dt * ({negative} * int[8](3))", 0, 6),
        ("6dt + 2dt * (int[8](-3) / ({positive} + 1))", 4, 0),
        ("4dt + 2dt * (int[8](-3) % ({positive} + 1))", 2, 4),
        ("4dt * ({positive} + uint[3](2))", 12, 8),
        ("4dt * uint[1]({positive} + int[8](0))", 4, 0),
        ("4dt + 1dt * ({positive} - int[8](1))", 4, 3),
        ("4dt * uint[1](({positive} + int[65]({wide})) > int[65]({wide}))", 4, 0),
        ("4dt * uint[1](-({positive} + int[65]({wide})) < int[65](-{wide}))", 4, 0),
        ("6dt + 1dt * {crossing}", 7, 5),
        ("6dt + 1dt * int[8]({delta} - 1.0)", 7, 5),
        ("6dt + 1dt * int[8](1.5 * ({delta} - 1.0))", 7, 5),
        ("1dt * uint[1]({crossing} > int[8](0))", 1, 0),
        ("1dt * uint[1]({crossing} < int[8](0))", 0, 1),
        ("6dt + 1dt * -{crossing}", 5, 7),
        ("6dt + 1dt * ({crossing} + int[8](2))", 9, 7),
        ("6dt + 1dt * ({crossing} * int[8](3))", 9, 3),
        ("6dt + 1dt * (int[8](3) / {crossing})", 9, 3),
        ("6dt + 1dt * ({crossing} % int[8](2))", 7, 5),
        ("1dt * uint[8]({crossing})", 1, 255),
        ("6dt + 1dt * int[16]({crossing})", 7, 5),
        ("5dt * (uint[8]({delta}) ** uint[8](3))", 40, 0),
        ("5dt * (uint[8](19) % (uint[8]({delta}) + uint[8](3)))", 20, 5),
        ("1dt * (int[8](3.0 * {delta} - 2.0) ** int[8](2))", 16, 4),
        ("10dt + 1dt * (int[8](3.0 * {delta} - 2.0) ** int[8](3))", 74, 2),
        (
            "6dt + 1dt * ((int[65]({wide}) + int[8]({delta})) - int[65]({wide} + 1))",
            7,
            5,
        ),
    ],
)
def test_signed_timing_arithmetic_retains_rounding(
    tmp_path: Path, duration: str, exact: int, rounded: int
) -> None:
    from quport.pipeline import _translate_to_basis
    from quport.schedule import _constant_duration_value

    high = "float[64](9007199254740993)"
    low = "float[64](9007199254740992)"
    # Adding half an ULP rounds back down at the even significand.
    delta = "((18014398509481984.0 + 2.0) - 18014398509481984.0)"
    written = duration.format(
        positive=f"int[8]({high} - {low})",
        negative=f"int[8]({low} - {high})",
        wide=1 << 60,
        delta=delta,
        crossing=f"(int[8]({delta}) - int[8](1))",
    )
    path = tmp_path / "signed_timing_arithmetic.qasm"
    path.write_text(f"OPENQASM 3.0; qubit q; delay[{written}] q;", encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("u", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")
    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        delay = circuit.data[0].operation
        assert isinstance(delay.duration, expr.Expr)
        assert _constant_duration_value(delay.duration) == (exact, rounded, "dt")


@pytest.mark.parametrize(
    "operands",
    [
        "uint[65]({high}) - uint[65]({low})",
        "uint[65]({high}) - {low}",
        "{high} - uint[65]({low})",
        "{high} - {low}",
    ],
)
def test_wide_timing_operands_keep_adjacent_integer_values(
    tmp_path: Path, operands: str
) -> None:
    from fractions import Fraction

    from quport.pipeline import _translate_to_basis
    from quport.schedule import _constant_duration_value

    low = 1 << 64
    divisor = operands.format(high=low + 1, low=low)
    path = tmp_path / "wide_timing_divisor.qasm"
    path.write_text(
        f"OPENQASM 3.0; qubit q; delay[4ns / ({divisor})] q;",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("u", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled):
        duration = circuit.data[0].operation.duration
        assert isinstance(duration, expr.Expr)
        assert _constant_duration_value(duration) == (Fraction(4, 10**9), 4e-9, "s")

    delay = _load_qasm_circuit(path).data[0].operation
    assert (delay.duration, delay.unit) == (4, "ns")


@pytest.mark.parametrize("numerator", ["{value}", "float[64]({value})"])
def test_wide_timing_float_conversions_retain_exact_and_rounded_results(
    tmp_path: Path, numerator: str
) -> None:
    from fractions import Fraction

    from quport.schedule import _constant_duration_value

    low = 1 << 64
    converted = numerator.format(value=low + 1)
    path = tmp_path / "wide_float_timing_cast.qasm"
    path.write_text(
        f"OPENQASM 3.0; qubit q; delay[4ns * ({converted} / float[64]({low}))] q;",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")

    expected = Fraction(4 * (low + 1), low * 10**9)
    for circuit in (original, _load_qasm_circuit(path)):
        duration = circuit.data[0].operation.duration
        assert isinstance(duration, expr.Expr)
        assert _constant_duration_value(duration) == (expected, 4e-9, "s")


@pytest.mark.parametrize(
    ("duration", "unit", "count"),
    [
        ("3ns + -(1ns + 1ns)", "s", 1),
        ("-(1ns + 1ns) + 3ns", "s", 1),
        ("3dt + -(1dt + 1dt)", "dt", 1),
        ("3ns + 1ns * -(0.5 + 1.5)", "s", 1),
        ("3dt + 1dt * -2", "dt", 1),
        ("1dt * (1 + 1)", "dt", 2),
        ("4ns / (1 + 1)", "s", 2),
        ("1dt * (2 * 2)", "dt", 4),
        ("3dt + 1dt * -(1 + 1)", "dt", 1),
        ("3ns + 1ns * (1 - 3)", "s", 1),
        ("4ns * ((3 - 1) + uint[5](3))", "s", 20),
        ("5dt * (1.0 + 1)", "dt", 10),
        ("2ns * (1 / 2.0)", "s", 1),
        ("(3.5 - 1) * 2dt", "dt", 5),
        ("(uint[2](3) + 0.5) * 2dt", "dt", 7),
        ("1dt * uint[1](uint[4](3) < 3.5)", "dt", 1),
        ("1dt * uint[1](3.5 < uint[4](3))", "dt", 0),
        ("1dt * ((3 / 2) + 3)", "dt", 4),
        ("4dt * ((2 - 3) / 2 + 2)", "dt", 8),
        ("2dt * (5 % 3)", "dt", 4),
        ("1dt * ((1 << 5) | 2)", "dt", 34),
        ("1dt * ((1 << 64) >> 64)", "dt", 1),
        ("1dt * (uint[4](9) << 1)", "dt", 2),
        ("1dt * (uint[4](7) << 5)", "dt", 0),
        ("5dt * (2 ** 3)", "dt", 40),
        ("5dt * ((-2) ** 4)", "dt", 80),
        ("5dt * (2 ** 3 ** 2)", "dt", 2560),
        ("5dt * (uint[8](3) ** uint[8](2))", "dt", 45),
        ("5dt * (int[8](-3) ** int[8](2))", "dt", 45),
        ("5dt * (uint[8](3) ** 0)", "dt", 5),
        ("5dt * (uint[8](17) % 7)", "dt", 15),
        ("5dt * (uint[8](17) % uint[4](5))", "dt", 10),
        ("5dt * (pi / pi)", "dt", 5),
        ("5dt * (τ / π)", "dt", 10),
        ("5dt * (float[64](euler) / ℇ)", "dt", 5),
        ("5dt * int[8](pi)", "dt", 15),
        ("4dt * (int[8](1) + 2)", "dt", 12),
        ("3dt + 1dt * int[8](-2)", "dt", 1),
        ("2dt * int[8](int[4](-2) + int[5](7))", "dt", 10),
        ("6dt + 1dt * int[4](uint[4](12))", "dt", 2),
        ('5dt + 1dt * int[4]("1101")', "dt", 2),
        ("2dt * uint[4](int[4](-2))", "dt", 28),
        ("4dt * (2 + int[8](-3) / 2)", "dt", 4),
        ("4dt + 1dt * (int[8](-5) % 3)", "dt", 2),
        ("1dt * uint[1](int[8](-5) == -5.0)", "dt", 1),
        ("3dt * int[8](2.75)", "dt", 6),
        ("6dt + 1dt * int[4 + 4](-2.75)", "dt", 4),
        ("8dt * int(1.75)", "dt", 8),
        ("3dt * int[8](true)", "dt", 3),
        ("4dt * (int[4](-1) + uint[3](3))", "dt", 8),
        (
            "2dt * (int[65](1152921504606846977) - int[65](1152921504606846976))",
            "dt",
            2,
        ),
        (
            "1dt * uint[1](int[65](-1152921504606846977) < int[65](-1152921504606846976))",
            "dt",
            1,
        ),
    ],
)
def test_duration_arithmetic_round_trips_across_qiskit_versions(
    tmp_path: Path, duration: str, unit: str, count: int
) -> None:
    from fractions import Fraction

    from quport.pipeline import _translate_to_basis
    from quport.schedule import _DURATION_SI_DIVISORS, _constant_duration_value

    path = tmp_path / "negated_timing.qasm"
    path.write_text(f"OPENQASM 3.0; qubit q; delay[{duration}] q;", encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("u", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")
    expected = Fraction(count, 10**9) if unit == "s" else Fraction(count)

    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        (item,) = circuit.data
        delay = item.operation
        if isinstance(delay.duration, expr.Expr):
            proof = _constant_duration_value(delay.duration)
            assert proof is not None
            assert (proof[0], proof[2]) == (expected, unit)
        else:
            assert ("s" if delay.unit in _DURATION_SI_DIVISORS else delay.unit) == unit
            divisor = _DURATION_SI_DIVISORS.get(delay.unit, 1)
            assert Fraction(delay.duration) / divisor == expected


@pytest.mark.parametrize(
    "expression",
    [
        "4ns / ((9007199254740992.0 + 0.0) - 9007199254740992.0)",
        "4ns * (1.0 / ((9007199254740992.0 + 0.0) - 9007199254740992.0))",
        "4ns / (9007199254740992.0 - (9007199254740992.0 + 1.0))",
        "4ns * (1.0 / (9007199254740992.0 - (9007199254740992.0 + 1.0)))",
        "4ns / (1.0 - ((9007199254740992.0 + 1.0) - 9007199254740992.0))",
        "4ns / (uint[65](18446744073709551617) - 18446744073709551617)",
        "-(1ns + 1ns)",
        "1ns * (1 - 3)",
        "1dt * int[0](1)",
        "1dt * int[4](8)",
        "1dt * int[4](-9)",
        "1dt * (-int[4](-8))",
        "1dt * (int[4](7) + int[4](1))",
        "4dt / int[4](0)",
        "1dt * int[4](-1)",
        '1dt * int[4]("101")',
        "1dt * (int[8](127) + int[8](float[64](9007199254740993) - 9007199254740992.0))",
        "5dt * (uint[8](2) ** uint[8](8))",
        "5dt * (int[8](2) ** int[8](7))",
        "5dt * ((-3) ** (-2))",
        "5dt * (2 ** 10000000000000000000)",
        "5dt * (uint[8](17) % uint[8](0))",
    ],
)
def test_duration_recovery_rejects_true_zero_divisors_and_negative_time(
    tmp_path: Path, expression: str
) -> None:
    path = tmp_path / "invalid_timing_divisor.qasm"
    path.write_text(f"OPENQASM 3.0; qubit q; delay[{expression}] q;", encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("cast", ["{value}", "int[8]({value})"])
def test_stretch_division_round_trips_when_only_binary_divisor_is_zero(
    tmp_path: Path,
    cast: str,
) -> None:
    from quport.pipeline import _translate_to_basis
    from quport.schedule import _constant_duration_value

    divisor = cast.format(value="((9007199254740992.0 + 1.0) - 9007199254740992.0)")
    path = tmp_path / "wide_stretch_divisor.qasm"
    path.write_text(
        "OPENQASM 3.0; stretch gap; qubit q; "
        f"delay[gap / {divisor}] q; box[(gap + 1ns) / {divisor}] {{ reset q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("u", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    restored = _load_qasm_circuit(path)
    for circuit, divisor_witness in (
        (loaded, (1, 0, None)),
        (compiled, (1, 0, None)),
        (restored, (1, 1, None)),
    ):
        (gap,) = circuit.iter_declared_stretches()
        delay, box = (item.operation.duration for item in circuit.data)
        for duration, numerator in ((delay, gap), (box, expr.add(gap, Duration.ns(1)))):
            assert (
                isinstance(duration, expr.Binary) and duration.op is expr.Binary.Op.DIV
            )
            assert duration.left == numerator
            assert _constant_duration_value(duration.right) == divisor_witness


def test_stretch_scale_recovers_after_native_scalar_zero_division(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis
    from quport.schedule import _constant_duration_value

    divisor = "((9007199254740992.0 + 1.0) - 9007199254740992.0)"
    path = tmp_path / "wide_stretch_scale.qasm"
    path.write_text(
        "OPENQASM 3.0; stretch gap; qubit q; "
        f"delay[gap * (1.0 / {divisor})] q; "
        f"box[(1.0 / {divisor}) * gap] {{ reset q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("u", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        (gap,) = circuit.iter_declared_stretches()
        delay, box = (item.operation.duration for item in circuit.data)
        assert isinstance(delay, expr.Binary) and delay.op is expr.Binary.Op.MUL
        assert isinstance(box, expr.Binary) and box.op is expr.Binary.Op.MUL
        assert delay.left == box.right == gap
        assert _constant_duration_value(delay.right) == (1, 1, None)
        assert _constant_duration_value(box.left) == (1, 1, None)


@pytest.mark.parametrize("stretched", [False, True])
def test_compound_timing_recovers_a_leading_scale_with_rounded_zero_divisor(
    tmp_path: Path, stretched: bool
) -> None:
    from quport.schedule import _constant_duration_value

    divisor = "((9007199254740992.0 + 1.0) - 9007199254740992.0)"
    path = tmp_path / "compound_timing_scale.qasm"
    declaration = "stretch gap; " if stretched else ""
    duration = "gap + 2ns" if stretched else "1ns + 1dt"
    scaled = f"(1.0 / {divisor}) * ({duration})"
    path.write_text(
        f"OPENQASM 3.0; {declaration}qubit q; "
        f"delay[3ns + {scaled}] q; box[{scaled}] {{ reset q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        delay, box = (item.operation for item in circuit.data)
        if stretched:
            (gap,) = circuit.iter_declared_stretches()
            duration_expr = expr.add(gap, Duration.ns(2))
        else:
            duration_expr = expr.add(Duration.ns(1), Duration.dt(1))
        assert isinstance(delay.duration, expr.Binary)
        assert delay.duration.op is expr.Binary.Op.ADD
        assert delay.duration.left == expr.lift(Duration.ns(3))
        for product in (delay.duration.right, box.duration):
            assert isinstance(product, expr.Binary) and product.op is expr.Binary.Op.MUL
            assert product.right == duration_expr
            assert _constant_duration_value(product.left) == (1, 1, None)


@pytest.mark.parametrize(
    ("declaration", "expression"),
    [
        ("stretch gap; ", "(gap + 1ns) / 0.0"),
        ("stretch gap; ", "1ns + (gap / 0.0)"),
        ("stretch gap; ", "gap * (1.0 / 0.0)"),
        ("stretch gap; ", "(1.0 / 0.0) * (gap + 1ns)"),
        (
            "stretch gap; ",
            "(1.0 / (9007199254740992.0 - (9007199254740992.0 + 1.0))) * (gap + 1ns)",
        ),
        ("", "(1ns + 1dt) / 0.0"),
    ],
)
def test_timing_import_rejects_invalid_divisor_or_recovered_negative_scale(
    tmp_path: Path, declaration: str, expression: str
) -> None:
    path = tmp_path / "invalid_unresolved_timing_divisor.qasm"
    path.write_text(
        f"OPENQASM 3.0; {declaration}qubit q; delay[{expression}] q;",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_timing_division_retry_keeps_an_unrelated_gate_error(tmp_path: Path) -> None:
    path = tmp_path / "invalid_gate_divisor.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "delay[1ns] q; rx(0.0 / 0.0) q;",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="division by zero") as error:
        _load_qasm_circuit(path)
    assert isinstance(error.value.__cause__, ZeroDivisionError)


@pytest.mark.parametrize("width", [None, 8, 37])
def test_exported_switch_can_reload_a_declared_selector_in_its_scope(
    tmp_path: Path, width: int | None
) -> None:
    circuit = QuantumCircuit(1, 1)
    if width is None:
        mode = circuit.add_var("mode", False)
        target = mode
    else:
        mode = circuit.add_var(expr.Var.new("mode", types.Uint(width)), 3)
        target = expr.bit_xor(mode, 1 << (width - 2))
    with circuit.if_test((circuit.clbits[0], True)):
        with circuit.switch(target) as case:
            with case(0):
                circuit.x(0)
            with case(case.DEFAULT):
                circuit.h(0)
    source = qasm3_text(circuit)
    path = tmp_path / "declared_switch.qasm"
    path.write_text(source, encoding="utf-8")

    loaded = _load_qasm_circuit(path)
    (mode,) = loaded.iter_declared_vars()
    (branch,) = loaded.data[1].operation.blocks
    assert tuple(branch.iter_captured_vars()) == (mode,)
    switch = branch.data[0].operation
    assert switch.target == (
        mode if width is None else expr.bit_xor(mode, 1 << (width - 2))
    )
    assert [block.data[0].operation.name for block in switch.blocks] == ["x", "h"]
    assert qasm3_text(loaded) == source


@pytest.mark.parametrize(
    ("selector", "label", "encoded_label"),
    [
        ("mode", "uint[2](3) + uint[2](2)", 1),
        ("mode", "uint[8](17) % uint[4](4)", 1),
        ("int[2](mode)", "int[2](uint[2](2) + uint[2](1))", 3),
        ("int[2](mode)", "int[2](-2) + int[2](1)", 3),
        ("int[2](mode)", "int[2](-2) + int[3](1)", 3),
        ("int[2](mode)", "int[2](int[3](-2) + int[3](1))", 3),
        ("mode", "-int[3](-1)", 1),
    ],
)
def test_authored_switch_labels_fold_typed_arithmetic_before_encoding(
    tmp_path: Path, selector: str, label: str, encoded_label: int
) -> None:
    path = tmp_path / "typed_case_label.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; uint[2] mode = 1; '
        f"switch ({selector}) {{ case {label} {{ x q; }} }}",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        (mode,) = circuit.iter_declared_vars()
        switch = circuit.data[1].operation
        assert switch.target == mode
        ((labels, block),) = switch.cases_specifier()
        assert labels == (encoded_label,)
        assert block.data[0].operation.name == "x"


def test_signed_switch_case_requires_representable_intermediate_results(
    tmp_path: Path,
) -> None:
    path = tmp_path / "overflowing_case_label.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; uint[2] mode = 1; '
        "switch (int[2](mode)) { "
        "case (int[2](1) + int[2](1)) - int[2](1) { x q; } }",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    "selector, width",
    [
        ("int[3](-2) + int[3](1)", 3),
        ("-int[3](1)", 3),
        ("int[65](-2) + int[65](1)", 65),
        ("int[2](-2) + int[65](1)", 65),
    ],
)
def test_signed_constant_switch_selectors_keep_their_width_and_case(
    tmp_path: Path, selector: str, width: int
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "signed_switch_selector.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        f"switch ({selector}) {{ case -1 {{ rx(0.25) q; }} case 0 {{ rx(2) q; }} }}",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        switch = circuit.data[0].operation
        assert switch.target.type == types.Uint(width)
        assert [labels for labels, _ in switch.cases_specifier()] == [
            ((1 << width) - 1,),
            (0,),
        ]
        assert _run_typed_loop(circuit) == (None, [0.25])


@pytest.mark.parametrize(
    "statement",
    [
        "switch (int[2](1) + int[2](1)) { case -2 { x q; } }",
        "switch (int[3](-2) + int[3](1)) { case 7 { x q; } }",
        "if ((int[2](1) + int[2](1)) - int[2](1) == int[2](1)) { x q; }",
    ],
)
def test_signed_constant_control_expressions_require_proven_widths(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "unproven_signed_control.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; ' + statement,
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_bit_and_register_assignments_round_trip_without_typed_syntax(
    tmp_path: Path,
) -> None:
    flags = ClassicalRegister(4, "flags")
    other = ClassicalRegister(4, "other")
    circuit = QuantumCircuit(flags, other)
    circuit.store(flags[1], True)
    circuit.store(flags[2], expr.logic_not(flags[1]))
    circuit.store(other, 9)
    circuit.store(flags, expr.add(other, 2))
    source = qasm3_text(circuit)
    path = tmp_path / "assignments.qasm"
    path.write_text(source, encoding="utf-8")

    assert "flags[1] = true;" in source
    assert "flags = other + 2;" in source
    loaded = _load_qasm_circuit(path)
    assert loaded == circuit
    assert qasm3_text(loaded) == source


def test_bit_assignments_accept_binary_integer_literals(tmp_path: Path) -> None:
    path = tmp_path / "numeric_bit_assignments.qasm"
    path.write_text(
        "OPENQASM 3.0; bit flag; bit[2] r; flag = 0; r[1] = 1;",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        scalar, indexed = (item.operation for item in circuit.data)
        assert circuit.find_bit(scalar.lvalue.var).index == 0
        assert circuit.find_bit(indexed.lvalue.var).index == 2
        assert scalar.rvalue == expr.lift(False)
        assert indexed.rvalue == expr.lift(True)


def test_scalar_bit_comparisons_keep_unsigned_order_on_reload(tmp_path: Path) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "ordered_bits.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        'bit low = 0; bit high = 1; bit[3] data = "100"; uint[2] i = 1; '
        "if (low < high) { rx(0.125) q; } "
        "if (data[i] <= low) { rx(0.25) q; } i = 2; "
        "if (data[i] <= low) { rx(4) q; } "
        "if (bit(high) > bit(low)) { rx(0.375) q; } "
        "if (high >= 1) { rx(0.5) q; } if (0 < high) { rx(0.625) q; } "
        "if (bool(low == 0)) { rx(0.75) q; } if (bool(high != 0)) { rx(0.875) q; } "
        "bit relation = low < high; if (bool(relation)) { rx(1) q; }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (
            None,
            [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1],
        )


@pytest.mark.parametrize(
    "comparison",
    [
        expr.less,
        expr.less_equal,
        expr.greater,
        expr.greater_equal,
        expr.equal,
        expr.not_equal,
    ],
)
def test_float_literal_comparisons_reload_with_their_types(
    tmp_path: Path, comparison: Callable[[float, float], expr.Expr]
) -> None:
    path = tmp_path / "float_literal_comparisons.qasm"
    original = QuantumCircuit(1)
    condition = comparison(-1.25, 1.75)
    with original.if_test(condition):
        original.x(0)
    path.write_text(qasm3_text(original), encoding="utf-8")

    (branch,) = _load_qasm_circuit(path).data
    assert branch.operation.condition == condition
    (body,) = branch.operation.blocks
    assert body.data[0].operation.name == "x"


def test_nonfinite_float_literal_comparisons_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite_float_comparison.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; if (1e309 < 1.0) { x q; }',
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("form", ["left", "right", "cast"])
def test_runtime_float_comparisons_reload_separately_from_gate_parameters(
    tmp_path: Path, form: str
) -> None:
    def compare(signal: expr.Var) -> expr.Expr:
        if form == "right":
            return expr.greater(0.5, signal)
        threshold = expr.cast(1, types.Float()) if form == "cast" else 0.5
        return expr.greater(signal, threshold)

    original = QuantumCircuit(1)
    signal = original.add_input("angle", types.Float())
    original.ry(Parameter("theta"), 0)
    with original.if_test(compare(signal)):
        original.x(0)
    path = tmp_path / "runtime_float_comparisons.qasm"
    path.write_text(qasm3_text(original), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        (runtime,) = circuit.iter_input_vars()
        assert runtime.type == types.Float()
        (theta,) = circuit.parameters
        gate, branch = circuit.data
        assert gate.operation.params == [theta]
        assert branch.operation.condition == compare(runtime)


def test_float_gate_parameter_keeps_its_type_when_shadowed_in_a_predicate(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shadowed_float_parameter.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; input float[64] theta; '
        "qubit q; bit flag = true; ry(theta) q; "
        "if (true) { let theta = flag; if (theta == true) { x q; } }",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(path)
    assert circuit.num_input_vars == 0
    (theta,) = circuit.parameters
    assert circuit.data[1].operation.params == [theta]


def test_runtime_float_stores_and_nested_casts_round_trip(tmp_path: Path) -> None:
    original = QuantumCircuit(1)
    signal = original.add_input("signal", types.Float())
    count = original.add_input("count", types.Uint(8))
    ready = original.add_var("ready", False)
    original.ry(Parameter("theta"), 0)
    with original.if_test(expr.logic_not(ready)):
        threshold = original.add_var(
            "threshold", expr.add(expr.cast(count, types.Float()), 0.25)
        )
        original.store(ready, expr.greater(signal, threshold))
        with original.if_test(ready):
            original.x(0)
    path = tmp_path / "runtime_float_stores.qasm"
    path.write_text(qasm3_text(original), encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        inputs = {variable.name: variable for variable in circuit.iter_input_vars()}
        assert {name: var.type for name, var in inputs.items()} == {
            "signal": types.Float(),
            "count": types.Uint(8),
        }
        (theta,) = circuit.parameters
        (ready,) = circuit.iter_declared_vars()
        initial, gate, branch = circuit.data
        assert initial.operation.lvalue == ready
        assert initial.operation.rvalue == expr.lift(False)
        assert gate.operation.params == [theta]
        assert branch.operation.condition == expr.logic_not(ready)
        (body,) = branch.operation.blocks
        assert set(body.iter_captured_vars()) == {
            ready,
            inputs["signal"],
            inputs["count"],
        }
        (threshold,) = body.iter_declared_vars()
        assert threshold.type == types.Float()
        declare, store, nested = body.data
        assert declare.operation.lvalue == threshold
        assert declare.operation.rvalue == expr.add(
            expr.cast(inputs["count"], types.Float()), 0.25
        )
        assert store.operation.lvalue == ready
        assert store.operation.rvalue == expr.greater(inputs["signal"], threshold)
        assert nested.operation.condition == ready
        assert nested.operation.blocks[0].data[0].operation.name == "x"


def test_float_input_used_only_as_a_store_target_retains_its_type(
    tmp_path: Path,
) -> None:
    original = QuantumCircuit(1)
    signal = original.add_input("signal", types.Float())
    original.store(signal, 0.625)
    path = tmp_path / "runtime_float_store_target.qasm"
    path.write_text(qasm3_text(original), encoding="utf-8")
    circuit = _load_qasm_circuit(path)

    assert not circuit.parameters
    (signal,) = circuit.iter_input_vars()
    assert signal.type == types.Float()
    (store,) = circuit.data
    assert store.operation.lvalue == signal
    assert store.operation.rvalue == expr.lift(0.625)


def test_computed_scalar_bit_comparisons_keep_unsigned_order(tmp_path: Path) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "ordered_computed_bits.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        'bit low = 0; bit high = 1; bit[3] flags = "100"; uint[2] i = 2; '
        "let selected = flags[2]; "
        "if (~high < ~low) { rx(0.125) q; } "
        "if ((low & high) < (low | high)) { rx(0.25) q; } "
        "if ((high ^ 1) < (0 ^ high)) { rx(0.375) q; } "
        "if ((high << 1) < (high >> 0)) { rx(0.5) q; } "
        "if ((selected & low) <= ~(bit(high) | low)) { rx(0.625) q; } "
        "if ((flags[i] << 1) >= (flags[i] >> 0)) { rx(8) q; } "
        "bit relation = ((~flags[i]) | low) < ((0 | selected) & high); "
        "if (relation) { rx(0.75) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (
            None,
            [0.125, 0.25, 0.375, 0.5, 0.625, 0.75],
        )


def test_computed_integer_bit_reads_keep_unsigned_order(tmp_path: Path) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "ordered_integer_bit_reads.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        'uint[3] word = 4; uint[2] pos = 2; bit[2] low = "01"; bit[2] high = "10"; '
        "if (~word[pos] < ~word[0]) { rx(0.125) q; } "
        "if ((word[2] & word[0]) < (word[2] | word[0])) { rx(0.25) q; } "
        "if ((word[2] << 1) < (word[pos] >> 0)) { rx(0.375) q; } "
        "if ((~word[0]) < (~word[pos])) { rx(8) q; } "
        "if ((~high) < (~low)) { rx(0.5) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.125, 0.25, 0.375, 0.5])


def test_integer_bit_reads_compare_with_single_bit_arrays(tmp_path: Path) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "mixed_one_bit_comparisons.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        'uint[3] word = 4; uint[2] pos = 2; bit[1] low = "0"; bit[1] high = "1"; '
        "if (word[0] < high) { rx(0.125) q; } "
        "if (~word[pos] < ~low) { rx(0.25) q; } "
        "if (high > ((word[2] | word[0]) << 1)) { rx(0.375) q; } "
        'if ((word[2] & word[0]) == "0") { rx(0.5) q; } '
        'if (bit[1]("1") <= word[pos]) { rx(0.625) q; } '
        "if (word[pos] < high) { rx(8) q; }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.125, 0.25, 0.375, 0.5, 0.625])


@pytest.mark.parametrize(
    ("declarations", "comparison"),
    [
        ("bool a = true; bool b = false;", "a < b"),
        ("bit a; bit b;", "!a < !b"),
        ("bit a;", "a >= -1"),
        ("bit a;", "a != 2"),
        ("bit a;", "a < 0.5"),
        ("bit a;", "(a & 1) < 2"),
        ("bit a;", "~a >= -1"),
        ("uint[3] a = 4;", "~a[2] < 2"),
        ("uint[3] a = 4;", "bool(a[2]) < bool(a[0])"),
        ("uint[3] a = 4;", '~a[2] < "01"'),
        ('uint[3] a = 4; bit[1] b = "1";', "bool(a[2]) < b"),
    ],
)
def test_scalar_bit_comparisons_preserve_unsupported_operand_diagnostics(
    tmp_path: Path, declarations: str, comparison: str
) -> None:
    path = tmp_path / "invalid_ordered_bits.qasm"
    path.write_text(
        f"OPENQASM 3.1; qubit q; {declarations} if ({comparison}) {{ reset q; }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    "destination",
    ["flags[4:-1:0][uint[2](2)]", "flags[{4,2,3}][int[2](-2)]"],
)
def test_assignment_to_one_bit_of_a_view_uses_original_storage(
    tmp_path: Path, destination: str
) -> None:
    path = tmp_path / "indexed_view_assignment.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[5] flags; '
        "flags[2] = false; flags[3] = true; "
        f"if (true) {{ {destination} = flags[{{1,3,2}}][1]; }} "
        "if (bool(flags[2])) { rx(0.25) q; }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        (branch,) = circuit.data[2].operation.blocks
        (assignment,) = branch.data
        assert assignment.operation.lvalue == expr.lift(circuit.clbits[2])
        assert assignment.operation.rvalue == expr.lift(circuit.clbits[3])
        assert _run_typed_loop(circuit) == (None, [0.25])


@pytest.mark.parametrize("selection", ["{3, 1}", "3:-2:1"])
@pytest.mark.parametrize("index, result", [(0, 12), (1, 6)])
def test_runtime_assignment_into_a_view_keeps_its_wire_order(
    tmp_path: Path, selection: str, index: int, result: int
) -> None:
    from quport.config import MultiQPUConfig
    from quport.pipeline import map_and_transpile

    path = tmp_path / "runtime_view_assignment.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] flags = "0100"; '
        f"uint[1] index = {index}; "
        f"if (flags[2]) {{ flags[{selection}][index] ^= flags[2]; }} "
        f"if (flags == {result}) {{ rx(0.25) q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        basis_gates=("rx", "cx"),
        optimization_level=0,
    )
    mapped = map_and_transpile(loaded, config, seed=0).mapped_circuit

    for original in (loaded, mapped):
        path.write_text(qasm3_text(original), encoding="utf-8")
        for circuit in (original, _load_qasm_circuit(path)):
            flags, view = circuit.cregs
            assert list(view) == [flags[3], flags[1]]
            (binder,) = circuit.iter_declared_vars()
            (body,) = circuit.data[2].operation.blocks
            (assignment,) = body.data
            assert assignment.operation.lvalue == expr.index(view, binder)
            assert _run_typed_loop(circuit) == (None, [0.25])


@pytest.mark.parametrize(
    ("assignment", "positions", "result"),
    [
        ("flags[1:-1:0] = flags[0:1];", (1, 0), 2),
        ("flags[{1,0}] = flags[{0,1}];", (1, 0), 2),
        ('flags[1:2] = "10";', (1, 2), 5),
        ("view[1:2] = flags[{0,1}];", (1, 0), 2),
    ],
)
def test_static_bit_slice_assignment_is_an_atomic_write(
    tmp_path: Path, assignment: str, positions: tuple[int, ...], result: int
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "static_view_assignment.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] flags = "0001"; '
        "let view = flags[{3,1,0}]; "
        f"if (flags[0]) {{ {assignment} }} "
        f"if (flags == {result}) {{ rx(0.25) q; }}",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert circuit.num_clbits == 4
        (body,) = circuit.data[1].operation.blocks
        (store,) = body.data
        assert store.operation.name == "store"
        target = store.operation.lvalue.var
        assert tuple(target) == tuple(circuit.clbits[index] for index in positions)
        assert _run_typed_loop(circuit) == (None, [0.25])


@pytest.mark.parametrize(
    ("initial", "assignment", "positions", "result", "operator"),
    [
        ("0101", "flags[1:-1:0] &= flags[0:1];", (1, 0), 4, expr.Binary.Op.BIT_AND),
        ("0101", "flags[{1,0}] ^= flags[{0,1}];", (1, 0), 7, expr.Binary.Op.BIT_XOR),
        ("0101", 'flags[{3,1}] |= "01";', (3, 1), 13, expr.Binary.Op.BIT_OR),
        ("0101", "flags[1:-1:0] <<= 1;", (1, 0), 4, expr.Binary.Op.SHIFT_LEFT),
        ("0111", "flags[{3,1}] >>= amount;", (3, 1), 13, expr.Binary.Op.SHIFT_RIGHT),
    ],
)
def test_static_bit_slice_compound_assignment_reads_original_wires(
    tmp_path: Path,
    initial: str,
    assignment: str,
    positions: tuple[int, ...],
    result: int,
    operator: expr.Binary.Op,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "static_view_update.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        f'bit[4] flags = "{initial}"; uint[2] amount = 1; '
        f"if (flags[2]) {{ {assignment} }} "
        f"if (flags == {result}) {{ rx(0.25) q; }}",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert circuit.num_clbits == 4
        (body,) = circuit.data[2].operation.blocks
        (assignment_item,) = body.data
        store = assignment_item.operation
        assert store.name == "store"
        assert tuple(store.lvalue.var) == tuple(circuit.clbits[i] for i in positions)
        assert store.rvalue.op is operator and store.rvalue.left == store.lvalue
        assert store.rvalue.type == types.Uint(len(positions))
        assert _run_typed_loop(circuit) == (None, [0.25])


@pytest.mark.parametrize(
    ("width", "initial", "assignment", "expected"),
    [
        (5, 19, 'total[1:3] = "101";', 27),
        (5, 19, "total[{3,1,2}] = total[{0,3,1}];", 29),
        (5, 19, "total[3:-1:1] ^= total[0:2];", 31),
        (5, 19, "total[{3,1,2}] >>= amount;", 25),
        (5, 19, "total[2:2] = total[0];", 23),
        (5, 15, "total[1:2] <<= 1;", 13),
        (67, (1 << 66) | (1 << 65) | 5, "total[1:65] = total[0:64];", (1 << 66) | 11),
        (
            66,
            (1 << 65) | (1 << 64) | (1 << 63) | 5,
            "total[{65,64,0}] ^= total[{0,2,65}];",
            (1 << 63) | 4,
        ),
    ],
)
def test_unsigned_slice_assignment_is_a_single_masked_store(
    tmp_path: Path, width: int, initial: int, assignment: str, expected: int
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "unsigned_slice_assignment.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        f"uint[{width}] total = {initial}; uint[2] amount = 1; "
        f"if (true) {{ {assignment} }} if (total == {expected}) {{ rx(0.25) q; }}",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert circuit.num_clbits == 0
        total = next(var for var in circuit.iter_declared_vars() if var.name == "total")
        (body,) = next(
            item.operation.blocks
            for item in circuit.data
            if item.operation.name == "if_else"
            and item.operation.blocks[0].data[0].operation.name == "store"
        )
        (assignment_item,) = body.data
        store = assignment_item.operation
        assert store.name == "store" and store.lvalue == total
        assert store.rvalue.type == types.Uint(width)
        assert _run_typed_loop(circuit) == (expected, [0.25])


@pytest.mark.parametrize(
    "assignment",
    [
        'flags[0:1] = "1";',
        'flags[0:1] = "001";',
        'flags[{1,1}] = "01";',
        'flags[0:-1:2] = "01";',
        'flags[3:4] = "01";',
        'word[2:3] = "01";',
        'word[{1,1}] = "01";',
        'word[0:1] = "001";',
        "word[0:1] = uint[2](1);",
        "word[0:1] += 1;",
        'for uint[2] i in [0:1] { i[0:1] = "01"; }',
        'flags[0:1] ^= "1";',
        'flags[0:1] |= "111";',
        "flags[0:1] &= uint[2](1);",
        "flags[0:1] <<= -1;",
        "flags[0:1] >>= flags[0:1];",
        "flags[0:1] += 1;",
    ],
)
def test_static_bit_slice_assignment_requires_matching_writable_wires(
    tmp_path: Path, assignment: str
) -> None:
    path = tmp_path / "invalid_static_view_assignment.qasm"
    path.write_text(
        "OPENQASM 3.1; bit[4] flags; uint[3] word; " + assignment,
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    "assignment",
    [
        'flags[0:2][0:1] = "01";',
        "flags[{0, 0}][i] = true;",
        "flags[0:2][3] = true;",
    ],
)
def test_nested_view_assignment_requires_a_writable_bit(
    tmp_path: Path, assignment: str
) -> None:
    path = tmp_path / "invalid_indexed_view_assignment.qasm"
    path.write_text(
        f"OPENQASM 3.1; bit[4] flags; uint[2] i = 1; {assignment}", encoding="utf-8"
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_global_bit_initializers_match_ordered_assignments_on_reload(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    header = 'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
    authored = tmp_path / "initialized_bits.qasm"
    authored.write_text(
        header + 'bit flag = true; rx(0.125) q; bit[3] data = "101"; '
        'let selected = data[2]; bit mirrored = selected >> 0; bit[1] tail = "1"; '
        "bit measured = measure q;",
        encoding="utf-8",
    )
    separate = tmp_path / "separate_bit_assignments.qasm"
    separate.write_text(
        header + 'bit flag; flag = true; rx(0.125) q; bit[3] data; data = "101"; '
        "let selected = data[2]; bit mirrored; mirrored = selected >> 0; "
        'bit[1] tail; tail = "1"; bit measured = measure q;',
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(authored)
    assert qasm3_text(loaded) == qasm3_text(_load_qasm_circuit(separate))
    assert [item.operation.name for item in loaded.data] == [
        "store",
        "rx",
        "store",
        "store",
        "store",
        "measure",
    ]
    assert loaded.data[0].operation.lvalue.type == types.Bool()
    assert loaded.find_bit(loaded.data[0].operation.lvalue.var).index == 0
    assert loaded.data[2].operation.lvalue.type == types.Uint(3)
    assert loaded.find_bit(loaded.data[3].operation.lvalue.var).index == 4
    assert loaded.data[4].operation.lvalue.type == types.Uint(1)

    compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
    exported = qasm3_text(compiled)
    authored.write_text(exported, encoding="utf-8")
    assert qasm3_text(_load_qasm_circuit(authored)) == exported


def test_explicit_bit_casts_preserve_the_signal_and_bit_pattern(
    tmp_path: Path,
) -> None:
    path = tmp_path / "explicit_bit_cast_initializers.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "bool ready = true; uint[3] value = 6; "
        "bit signal = bit(ready); bit[3] unsigned_copy = bit[3](value); "
        "bit[3] signed_copy = bit[3](int[3](-3)); bit[1] packed = bit[1](signal); "
        "bit truth = bit(bool(value)); bit signed_bit = bit(int[1](-1)); "
        "if (bit(signal)) { rx(0.25) q; } "
        "if ((unsigned_copy ^ 0) == 6) { rx(0.5) q; } "
        "if ((signed_copy ^ 0) == 5) { rx(0.75) q; } "
        "if ((packed ^ 0) == 1) { rx(1) q; } "
        "if (bit(truth)) { rx(1.25) q; } if (bit(signed_bit)) { rx(1.5) q; } "
        "for uint[1] i in [0:1] { if (bit(i)) { rx(1.75) q; } }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75])


def test_integer_indices_can_initialize_and_write_one_bit_registers(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "single_bit_register_from_integer.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        "uint[4] word = 8; uint[2] offset = 0; bit[1] selected = word[-1]; "
        "if ((selected ^ 0) == 1) { rx(0.125) q; } "
        "selected = word[offset]; if ((selected ^ 0) == 1) { rx(4) q; } "
        "offset = 3; selected = word[offset]; if ((selected ^ 0) == 1) { rx(0.25) q; } "
        "selected = (word ^ 0)[3]; if ((selected ^ 0) == 1) { rx(0.3125) q; } "
        "selected = (~word)[3]; if ((selected ^ 0) == 1) { rx(4) q; } "
        "bit[1] complement = (~word)[0]; if ((complement ^ 0) == 1) { rx(0.34375) q; } "
        "bit[1] sign = int[4](word)[-1]; if ((sign ^ 0) == 1) { rx(0.375) q; } "
        "bit scalar = word[0]; if (bool(scalar)) { rx(8) q; } "
        "bit[4] packed; packed[3] = true; bit[1] view = int[4](packed[3:-1:0])[0]; "
        "if ((view ^ 0) == 1) { rx(0.5) q; }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (
            None,
            [0.125, 0.25, 0.3125, 0.34375, 0.375, 0.5],
        )


@pytest.mark.parametrize(
    ("integer", "selection", "width", "value"),
    [
        ("int[3](1) - int[4](4)", "3", 1, 1),
        ("int[3](1) - int[4](4)", "1", 1, 0),
        ("-int[4](3)", "-1", 1, 1),
        ("int[4](-5) / int[3](2)", "0", 1, 0),
        ("int[4](-5) % uint[3](2)", "2", 1, 1),
        ("int[3](1) - int[4](4)", "3:-2:1", 2, 1),
        ("int[3](1) - int[4](4)", "{1,3}", 2, 2),
        (f"int[66](-{2**64}) + int[3](1)", "{65,63,0}", 3, 5),
    ],
)
def test_signed_constant_expression_bit_reads_keep_width_and_order(
    tmp_path: Path, integer: str, selection: str, width: int, value: int
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "signed_expression_bit_reads.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        f"bit[{width}] picked = ({integer})[{selection}]; "
        f'if (picked == "{value:0{width}b}") {{ rx(0.125) q; }}',
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert circuit.data[0].operation.rvalue.type == types.Uint(width)
        assert _run_typed_loop(circuit) == (None, [0.125])


def test_runtime_index_into_signed_constant_expression_reads_its_bits(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "runtime_signed_expression_bit_reads.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        "input uint[2] offset; bit[1] picked; "
        "picked = (int[3](1) - int[4](4))[offset]; "
        "if (bool(picked)) { rx(0.125) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        for offset, angles in enumerate(([0.125], [], [0.125], [0.125])):
            assert _run_typed_loop(circuit, inputs={"offset": offset}) == (None, angles)


@pytest.mark.parametrize(
    "statement",
    [
        "bit scalar = 2;",
        "bit scalar = scalar;",
        'bit[3] data = "01";',
        'bit[3] data = "1011";',
        "bit scalar = bit(uint[3](2));",
        "bit scalar = bit(int[3](-2));",
        "bit[3] data = bit[3](true);",
        "bit[3] data = bit[3](uint[4](5));",
        "bit[3] data = bit[3](int[2](-1));",
        "uint[4] word = 8; bit[2] part = word[3];",
        'bit[4] word = "1000"; bit[1] part = word[3];',
        'bit[4] word = "1000"; uint[2] i = 3; bit[1] part = word[i];',
        'bit[4] bits = "1000"; bit[1] part = (bits ^ 0)[3];',
        'bit[4] bits = "1000"; bit[1] part = (~bits)[0];',
        "bit[1] part = (int[3](3) + int[3](1))[0];",
        "bit[1] part = (int[3](-4) % int[3](-1))[0];",
        "bit[1] part = (int[3](0) - int[3](2))[3];",
        "bit[1] part = (int[3](0) - int[3](2))[-4];",
        "input uint[3] raw; bit[1] part = (int[4](raw) + int[4](1))[0];",
    ],
)
def test_global_bit_initializers_require_a_compatible_value(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "invalid_bit_initializer.qasm"
    path.write_text(f"OPENQASM 3.0; {statement}", encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_measurement_initializers_and_statements_keep_paired_wire_order(
    tmp_path: Path,
) -> None:
    path = tmp_path / "measurement_shapes.qasm"
    path.write_text(
        "OPENQASM 3.1; qubit[4] q; bit scalar = measure q[2]; "
        "bit[1] single = measure q[1:1]; "
        "bit[2] pair = measure q[int[3](-1):-1:int[3](-2)]; "
        "measure q[0] -> single[0]; pair[1:-1:0] = measure q[1:2];",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert [
            (
                circuit.find_bit(item.qubits[0]).index,
                circuit.find_bit(item.clbits[0]).index,
            )
            for item in circuit.data
        ] == [(2, 0), (1, 1), (3, 2), (2, 3), (0, 1), (1, 3), (2, 2)]
        assert all(item.operation.name == "measure" for item in circuit.data)


@pytest.mark.parametrize(
    ("statement", "diagnostic"),
    [
        ("bit[3] dst = measure q[1];", "both be scalar or both be registers"),
        ("bit[3] dst; dst = measure q[1];", "both be scalar or both be registers"),
        ("bit[1] dst; measure q[1] -> dst;", "both be scalar or both be registers"),
        ("bit dst = measure q[1:1];", "both be scalar or both be registers"),
        ("bit[3] dst = measure q[1:1];", "register size error"),
        ("bit[3] dst; measure q[1:1] -> dst;", "register size error"),
    ],
)
def test_measurements_reject_mismatched_operands(
    tmp_path: Path, statement: str, diagnostic: str
) -> None:
    path = tmp_path / "invalid_measurement_shape.qasm"
    path.write_text(f"OPENQASM 3.1; qubit[4] q; {statement}", encoding="utf-8")
    with pytest.raises(typer.BadParameter, match=diagnostic):
        _load_qasm_circuit(path)


def test_bitwise_compound_assignments_update_the_original_typed_storage(
    tmp_path: Path,
) -> None:
    path = tmp_path / "compound_assignments.qasm"
    path.write_text(
        "OPENQASM 3.1;\n"
        "bit[4] a; bit[4] b;\n"
        "a ^= b; a |= 2; a <<= 1; a >>= 30;\n"
        "let flag = a[1];\n"
        "flag &= b[2];\n"
        "flag <<= uint[2](1);\n"
        "if (b[0]) { a[uint[1](b[0])] ^= b[2]; }\n",
        encoding="utf-8",
    )
    a, b = ClassicalRegister(4, "a"), ClassicalRegister(4, "b")
    expected = QuantumCircuit(a, b)
    expected.store(a, expr.bit_xor(a, b))
    expected.store(a, expr.bit_or(a, 2))
    expected.store(a, expr.shift_left(a, 1))
    expected.store(a, expr.shift_right(a, 30))
    expected.store(a[1], expr.bit_and(a[1], b[2]))
    shifted = expr.shift_left(
        expr.cast(a[1], types.Uint(1)), expr.cast(1, types.Uint(2))
    )
    expected.store(a[1], expr.cast(shifted, types.Bool()))
    with expected.if_test((b[0], True)):
        target = expr.index(a, expr.cast(b[0], types.Uint(1)))
        expected.store(target, expr.bit_xor(target, b[2]))

    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    assert loaded == expected
    assert _load_qasm_circuit(path) == expected


def test_scalar_bitwise_binary_literals_match_compound_assignments(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    common = (
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[3] flags; '
        "flags[2] = true; let selected = flags[2]; "
        "selected {keep}; if (0 | flags[2]) {{ rx(0.125) q; }} "
        "flags[2] {flip}; if (selected | 0) {{ rx(4) q; }} "
        "selected {set}; if (1 & selected) {{ rx(0.25) q; }} "
        "bit copied = 0 ^ flags[2]; if (bool(copied)) {{ rx(0.5) q; }}"
    )
    path = tmp_path / "scalar_bitwise_literals.qasm"
    path.write_text(
        common.format(keep="&= 1", flip="^= 1", set="|= 1"), encoding="utf-8"
    )
    compound = _load_qasm_circuit(path)
    path.write_text(
        common.format(
            keep="= selected & 1", flip="= flags[2] ^ 1", set="= selected | 1"
        ),
        encoding="utf-8",
    )
    ordinary = _load_qasm_circuit(path)
    assert qasm3_text(ordinary) == qasm3_text(compound)

    compiled = _translate_to_basis(ordinary, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")
    for circuit in (ordinary, compound, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.125, 0.25, 0.5])


def test_one_bit_register_bitwise_operations_preserve_indexed_integer_values(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    common = (
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        'uint[4] word = 9; uint[2] offset = 3; bit[1] selected = "1"; '
        "selected {keep}; if (bool(selected)) {{ rx(0.125) q; }} "
        "selected {flip}; if (bool(selected)) {{ rx(4) q; }} "
        "selected {set}; if (bool(selected)) {{ rx(0.25) q; }} "
        "selected = int[4](word)[-1] & selected; "
        "if (bool(selected)) {{ rx(0.375) q; }} "
        "selected = word[offset] ^ (word[0] | 0); if (bool(selected)) {{ rx(4) q; }} "
        'selected = ("1" & word[0]) >> uint[1](word[1]); '
        "if (bool(selected)) {{ rx(0.5) q; }} "
        "if (bool(bit[1](true) ^ word[0])) {{ rx(4) q; }} "
        "bit scalar = word[0] & word[offset]; if (bool(scalar)) {{ rx(0.625) q; }}"
    )
    path = tmp_path / "one_bit_register_bitwise.qasm"
    path.write_text(
        common.format(keep="&= word[offset]", flip="^= word[0]", set="|= (~word)[1]"),
        encoding="utf-8",
    )
    compound = _load_qasm_circuit(path)
    path.write_text(
        common.format(
            keep="= selected & word[offset]",
            flip="= selected ^ word[0]",
            set="= selected | (~word)[1]",
        ),
        encoding="utf-8",
    )
    ordinary = _load_qasm_circuit(path)
    assert qasm3_text(ordinary) == qasm3_text(compound)

    compiled = _translate_to_basis(ordinary, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")
    for circuit in (ordinary, compound, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.125, 0.25, 0.375, 0.5, 0.625])


@pytest.mark.parametrize(
    "statement",
    [
        "wide |= word[0];",
        "wide = word[0] ^ word[1];",
        "selected ^= wide[0];",
        "selected = word[0] ^ wide[0];",
        "selected = scalar | word[0];",
        "selected = word[0] ^ 2;",
        "selected <<= word[0];",
        "selected = selected >> word[0];",
    ],
)
def test_one_bit_register_bitwise_operations_require_compatible_operands(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "invalid_one_bit_register_bitwise.qasm"
    path.write_text(
        "OPENQASM 3.1; uint[4] word = 9; bit[1] selected; bit[2] wide; bit scalar; "
        + statement,
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("value", ["flag & 2", "-1 | flag", "flag ^ 0.5"])
def test_scalar_bitwise_binary_literals_reject_non_bit_operands(
    tmp_path: Path, value: str
) -> None:
    path = tmp_path / "invalid_scalar_bitwise_literal.qasm"
    path.write_text(f"OPENQASM 3.1; bit flag; bit copied = {value};", encoding="utf-8")

    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_scalar_bit_shift_round_trips_with_aliases_and_a_typed_loop(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "scalar_bit_shift.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; bit[3] flags; bit scalar; '
        "let alias = flags[2]; alias = true; scalar = alias >> 0; "
        "for uint[2] shift in [0:2] { if (scalar << shift) { rx(0.25) q; } } "
        "alias = scalar << uint[2](1); "
        "if (alias >> 0) { rx(4) q; } if (scalar >> 0) { rx(0.5) q; }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")
    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.25, 0.5])


def test_plain_bit_shift_keeps_the_runtime_indexed_operand(tmp_path: Path) -> None:
    path = tmp_path / "indexed_bit_shift.qasm"
    path.write_text(
        "OPENQASM 3.0; bit[3] data; bit result; uint[2] i = 1; "
        "result = data[i] >> uint[2](0);",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    for circuit in (loaded, _load_qasm_circuit(path)):
        (register,) = circuit.cregs
        (index,) = circuit.iter_declared_vars()
        assignment = circuit.data[-1].operation
        shifted = expr.shift_right(
            expr.cast(expr.index(register, index), types.Uint(1)),
            expr.cast(0, types.Uint(2)),
        )
        assert assignment.rvalue == expr.cast(shifted, types.Bool())
        assert assignment.lvalue == expr.lift(circuit.clbits[-1])


@pytest.mark.parametrize("count", ["-1", "other[0]"])
def test_plain_bit_shift_requires_an_unsigned_count(tmp_path: Path, count: str) -> None:
    path = tmp_path / "invalid_bit_shift.qasm"
    path.write_text(
        f"OPENQASM 3.0; bit flag; bit[2] other; flag = flag >> {count};",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("statement", ["a |= b;", "a >>= -1;"])
def test_compound_assignments_require_compatible_operands(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "invalid_compound_assignment.qasm"
    path.write_text(f"OPENQASM 3.0; bit[2] a; bit[3] b; {statement}", encoding="utf-8")

    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_typed_assignment_values_keep_width_and_indexed_targets(tmp_path: Path) -> None:
    flags = ClassicalRegister(4, "flags")
    other = ClassicalRegister(4, "other")
    circuit = QuantumCircuit(flags, other)
    widened = expr.cast(flags, types.Uint(5))
    offset = expr.cast(other[1], types.Uint(1))
    with circuit.if_test((other[0], True)):
        circuit.store(expr.index(flags, offset), expr.index(widened, 4))
        circuit.store(other, expr.cast(expr.add(widened, 17), types.Uint(4)))
    source = qasm3_text(circuit)
    path = tmp_path / "typed_assignments.qasm"
    path.write_text(source, encoding="utf-8")

    assert "flags[uint[1](other[1])] = uint[5](flags)[4];" in source
    assert "other = uint[4](uint[5](flags) + 17);" in source
    loaded = _load_qasm_circuit(path)
    assert loaded == circuit
    assert qasm3_text(loaded) == source


@pytest.mark.parametrize(
    ("statement", "dynamic_target"), [("r = i;", False), ("r[i] = true;", True)]
)
def test_typed_loop_indices_remain_bound_in_assignment_operands(
    tmp_path: Path, statement: str, dynamic_target: bool
) -> None:
    source = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nbit[2] r;\n'
        f"for uint[2] i in [0:1] {{\n  {statement}\n}}\n"
    )
    path = tmp_path / "typed_loop_assignment.qasm"
    path.write_text(source, encoding="utf-8")
    loaded = _load_qasm_circuit(path)
    dumped = qasm3_text(loaded)
    path.write_text(dumped, encoding="utf-8")
    for circuit in (loaded, _load_qasm_circuit(path)):
        values, binder, body = circuit.data[-1].operation.params
        assert values == range(2)
        if isinstance(binder, expr.Var):
            assert dumped == source
            index = binder
        else:
            (index,) = body.iter_declared_vars()
        assert index.type == types.Uint(2)
        assignment = body.data[-1].operation
        if dynamic_target:
            assert isinstance(assignment.lvalue, expr.Index)
            assert assignment.lvalue.index == index
        else:
            assert assignment.rvalue == index


@pytest.mark.parametrize(
    ("index_type", "collection", "expected"),
    [
        ("int", "[uint[2](3) + uint[2](1):uint[2](2)]", [0, 1, 2]),
        (
            "int[3]",
            "[int[3](uint[3](0) - uint[3](1)):int[2](-1):int[3](-3)]",
            [-1, -2, -3],
        ),
        (
            "uint[2]",
            "{uint[2](3) + uint[2](2), uint[2](2), uint[2](3) + uint[2](1)}",
            [1, 2, 0],
        ),
        ("uint[2]", "[int[2](-1) + int[3](2):int[2](1) + int[3](2)]", [1, 2, 3]),
        ("uint[2]", "[int[3](-1) + uint[2](2):uint[2](2) + int[3](1)]", [1, 2, 3]),
        ("uint[2]", "[uint[8](17) % uint[4](5):3]", [2, 3]),
        ("uint[2]", "{uint[3](5) ** uint[2](2), uint[2](2) ** uint[2](1)}", [1, 2]),
        (
            "int[3]",
            "[int[4](-5) / int[3](2):int[4](5) % int[3](-2)]",
            [-2, -1, 0, 1],
        ),
    ],
)
def test_loop_ranges_and_sets_fold_typed_constant_operands(
    tmp_path: Path, index_type: str, collection: str, expected: list[int]
) -> None:
    path = tmp_path / "typed_loop_set.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        f"for {index_type} i in {collection} {{ x q; }}",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    source = qasm3_text(original)
    path.write_text(source, encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        (loop,) = circuit.data
        indices, _, body = loop.operation.params
        assert list(indices) == expected
        assert body.data[0].operation.name == "x"
    if index_type == "uint[2]":
        assert "for uint[2]" in source


def _run_typed_loop(
    circuit: QuantumCircuit, *, inputs: dict[str, int] | None = None
) -> tuple[int | None, list[float]]:
    """Execute the classical and angle operations in the test circuits."""
    state = (
        {}
        if inputs is None
        else {variable: inputs[variable.name] for variable in circuit.iter_input_vars()}
    )
    bits = dict.fromkeys(circuit.clbits, 0)
    parameters: dict[Parameter, int] = {}
    angles: list[float] = []
    operators = {
        expr.Binary.Op.ADD: add,
        expr.Binary.Op.SUB: sub,
        expr.Binary.Op.MUL: mul,
        expr.Binary.Op.DIV: floordiv,
        expr.Binary.Op.EQUAL: eq,
        expr.Binary.Op.NOT_EQUAL: ne,
        expr.Binary.Op.LESS: lt,
        expr.Binary.Op.LESS_EQUAL: le,
        expr.Binary.Op.GREATER: gt,
        expr.Binary.Op.GREATER_EQUAL: ge,
        expr.Binary.Op.BIT_AND: and_,
        expr.Binary.Op.BIT_OR: or_,
        expr.Binary.Op.BIT_XOR: xor,
        expr.Binary.Op.LOGIC_AND: and_,
        expr.Binary.Op.SHIFT_LEFT: lshift,
        expr.Binary.Op.SHIFT_RIGHT: rshift,
    }

    def value(node: expr.Expr) -> int:
        if isinstance(node, expr.Var):
            if isinstance(node.var, Clbit):
                return bits[node.var]
            if isinstance(node.var, ClassicalRegister):
                return sum(bits[bit] << i for i, bit in enumerate(node.var))
            return state[node]
        if isinstance(node, expr.Value):
            return int(node.value)
        if isinstance(node, expr.Index):
            return (value(node.target) >> value(node.index)) & 1
        if isinstance(node, expr.Cast):
            raw = value(node.operand)
        elif isinstance(node, expr.Unary):
            operand = value(node.operand)
            if node.op is expr.Unary.Op.LOGIC_NOT:
                return int(not operand)
            assert node.op is expr.Unary.Op.BIT_NOT
            raw = operand ^ 1 if isinstance(node.type, types.Bool) else ~operand
        else:
            assert isinstance(node, expr.Binary)
            raw = operators[node.op](value(node.left), value(node.right))
        if isinstance(node.type, types.Uint):
            return raw % (1 << node.type.width)
        return int(bool(raw))

    def write(target: expr.Expr, data: int) -> None:
        if isinstance(target, expr.Index):
            index = value(target.index)
            mask = 1 << index
            write(target.target, (value(target.target) & ~mask) | (data << index))
            return
        assert isinstance(target, expr.Var)
        if isinstance(target.var, Clbit):
            bits[target.var] = data
        elif isinstance(target.var, ClassicalRegister):
            for index, bit in enumerate(target.var):
                bits[bit] = (data >> index) & 1
        else:
            state[target] = data

    def execute(block: QuantumCircuit) -> str | None:
        for item in block.data:
            operation = item.operation
            match operation.name:
                case "store":
                    write(operation.lvalue, value(operation.rvalue))
                case "for_loop":
                    indices, binder, body = operation.params
                    for index in indices:
                        if isinstance(binder, expr.Var):
                            state[binder] = index
                        elif binder is not None:
                            parameters[binder] = index
                        if execute(body) == "break_loop":
                            break
                case "if_else":
                    assert len(operation.blocks) == 1
                    condition = operation.condition
                    enabled = (
                        value(expr.lift(condition[0])) == condition[1]
                        if isinstance(condition, tuple)
                        else bool(value(condition))
                    )
                    if enabled and (jump := execute(operation.blocks[0])):
                        return jump
                case "switch_case":
                    selector = value(expr.lift(operation.target))
                    branch = next(
                        body
                        for labels, body in operation.cases_specifier()
                        if selector in labels
                    )
                    if jump := execute(branch):
                        return jump
                case "break_loop" | "continue_loop":
                    return operation.name
                case "rx":
                    angle = operation.params[0]
                    if isinstance(angle, ParameterExpression):
                        angle = angle.bind(
                            {key: parameters[key] for key in angle.parameters}
                        )
                    angles.append(float(angle))
                case "delay":
                    assert operation.duration == 0
                case _:
                    raise AssertionError(operation.name)
        return None

    assert execute(circuit) is None
    output = next(
        (var for var in circuit.iter_declared_vars() if var.name == "total"), None
    )
    return (None if output is None else state[output]), angles


@pytest.mark.parametrize(
    ("collection", "skipped", "stop", "expected"),
    [
        ("[7:-2:1]", 3, 1, (14, [1.75, 1.25])),
        ("{3, 1, 3, 2, 4}", 1, 2, (9, [0.75, 0.75])),
    ],
)
def test_captured_typed_loop_keeps_runtime_index_and_angle_values(
    tmp_path: Path,
    collection: str,
    skipped: int,
    stop: int,
    expected: tuple[int, list[float]],
) -> None:
    path = tmp_path / "captured_typed_loop.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        f"uint[5] total = 1; uint[3] skipped = {skipped}; "
        f"for uint[3] i in {collection} {{ if (i == skipped) {{ continue; }} "
        f"total = total + uint[5](i); if (i == {stop}) {{ break; }} rx(i * 0.25) q; }} "
        "uint[3] quport_local_0 = 0;",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    for circuit in (loaded, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == expected


def test_direct_typed_loop_uses_same_values_for_branches_and_angles(
    tmp_path: Path,
) -> None:
    path = tmp_path / "direct_typed_loop.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "for uint[2] i in [0:3] { if (i == 1) { continue; } "
        "if (i == 3) { break; } rx(i * 0.25) q; }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    for circuit in (loaded, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.0, 0.5])


def test_portable_unsigned_loop_keeps_wide_values_and_strides(
    tmp_path: Path,
) -> None:
    from qiskit.circuit import ForLoopOp

    from quport.pipeline import _translate_to_basis

    wide = 2**64 + 1
    probe = QuantumCircuit(1)
    try:
        probe.append(ForLoopOp((wide,), None, QuantumCircuit(1)), [0])
    except TypeError as error:
        if not any(
            message in str(error)
            for message in ("too large to convert to C long", "int too big to convert")
        ):
            raise
        supports_wide_indexset = False
    else:
        supports_wide_indexset = True
    cases = [
        (f"{{{wide}}}", wide, wide, [0.5]),
        (f"[{wide}:{wide + 2}]", wide + 1, wide + 2, [0.5]),
        (f"[0:{wide}:{wide}]", wide, wide, [0.5]),
        (f"[{wide}:-{wide}:0]", wide, 0, [0.5]),
        (f"{{0, {wide}, 1, {wide}}}", wide, wide, [0.5, 0.5]),
    ]
    path = tmp_path / "wide_unsigned_loop.qasm"
    for collection, selected, final, angles in cases:
        path.write_text(
            'OPENQASM 3.0; include "stdgates.inc"; qubit q; uint[65] total = 0; '
            f"for uint[65] i in {collection} {{ total = i; "
            f"if (i == {selected}) {{ rx(0.5) q; }} }}",
            encoding="utf-8",
        )
        if not supports_wide_indexset:
            with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
                _load_qasm_circuit(path)
            continue
        loaded = _load_qasm_circuit(path)
        compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
        path.write_text(qasm3_text(compiled), encoding="utf-8")
        for circuit in (loaded, compiled, _load_qasm_circuit(path)):
            assert _run_typed_loop(circuit) == (final, angles), collection


def test_unsigned_compound_arithmetic_keeps_width_and_loop_scope(
    tmp_path: Path,
) -> None:
    path = tmp_path / "compound_arithmetic.qasm"
    path.write_text(
        "OPENQASM 3.0; uint[3] total = 6; "
        "for uint[3] i in {3, 1, 3} { total += i; total *= uint[3](2); "
        "total -= 1; total /= uint[3](2); }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        total = next(var for var in circuit.iter_declared_vars() if var.name == "total")
        (body,) = circuit.data[-1].operation.blocks
        updates = [
            item.operation.rvalue
            for item in body.data
            if item.operation.name == "store" and item.operation.lvalue == total
        ]
        assert [value.op for value in updates] == [
            expr.Binary.Op.ADD,
            expr.Binary.Op.MUL,
            expr.Binary.Op.SUB,
            expr.Binary.Op.DIV,
        ]
        assert all(
            value.left == total and value.type == types.Uint(3) for value in updates
        )
        assert _run_typed_loop(circuit) == (2, [])


def test_unsigned_negation_keeps_the_operand_width_and_loop_binding(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "unsigned_negation.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "uint[4] seed = 3; uint[4] total = -seed; "
        "if (total == 13) { rx(0.5) q; } "
        "for uint[4] i in [0:3] { "
        "if (-i == 15) { rx(0.75) q; } total = -i; }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    seed = loaded.data[0].operation.lvalue
    assignment = loaded.data[1].operation
    assert assignment.rvalue == expr.sub(0, seed)
    assert assignment.lvalue.type == types.Uint(4)
    compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (13, [0.5, 0.75])


def test_negation_of_unsigned_arithmetic_wraps_before_assignment(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "negated_unsigned_expression.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "uint[4] seed = 15; uint[5] total = -(seed + uint[4](2)); "
        "if (total == 15) { rx(0.25) q; } "
        "for uint[4] i in [1:2] { total = -(-(i + uint[4](3))); "
        "if (total == 5) { rx(0.5) q; } }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (5, [0.25, 0.5])


@pytest.mark.parametrize(
    ("operand", "expected"),
    [
        ("{source} >> 2", 13),
        ("{source} << 1", 8),
        ("{source} ^ uint[4](15)", 13),
        ("{source} & uint[4](7)", 12),
        ("{source} | uint[4](1)", 3),
        ("~{source}", 13),
        ("data + {source}", 2),
        ("-(data + {source})", 14),
    ],
)
def test_unsigned_negation_of_computed_values_retains_its_width(
    tmp_path: Path, operand: str, expected: int
) -> None:
    path = tmp_path / "negated_uint_bitwise.qasm"
    ordinary = operand.format(source="seed")
    loop = operand.format(source="item")
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; uint[4] seed = 12; '
        'bit[4] data = "0010"; '
        f"uint[5] total = -({ordinary}); if (total == {expected}) {{ rx(0.25) q; }} "
        f"for uint[4] item in {{12}} {{ total = -({loop}); "
        f"if (total == {expected}) {{ rx(0.5) q; }} }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (expected, [0.25, 0.5])


@pytest.mark.parametrize(
    "operand",
    [
        "data",
        "data[0]",
        "data[0:2]",
        '"101"',
        "(-data)",
        "data >> 1",
        'data ^ "101"',
        "~data",
    ],
)
def test_unsigned_negation_keeps_bit_arrays_distinct(
    tmp_path: Path, operand: str
) -> None:
    path = tmp_path / "invalid_bit_negation.qasm"
    path.write_text(
        f"OPENQASM 3.0; bit[3] data; uint[3] total = -{operand};",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    "update", ["total /= divisor;", "total = uint[6](total) / divisor;"]
)
def test_unsigned_division_promotes_before_a_lossless_assignment(
    tmp_path: Path, update: str
) -> None:
    path = tmp_path / "promoted_unsigned_division.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "uint[3] total = 7; uint[8] divisor = 10; "
        f"if (true) {{ {update} uint[5] total = 23; {update} "
        "if (total == 2) { rx(0.5) q; } }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        outer, divisor = circuit.iter_declared_vars()
        (branch,) = circuit.data[-1].operation.blocks
        (shadow,) = branch.iter_declared_vars()
        for position, target in ((0, outer), (2, shadow)):
            store = branch.data[position].operation
            assert store.lvalue == target
            result = store.rvalue
            assert isinstance(result, expr.Cast) and result.type == target.type
            quotient = result.operand
            assert (
                isinstance(quotient, expr.Binary) and quotient.op is expr.Binary.Op.DIV
            )
            assert quotient.type == quotient.left.type == types.Uint(8)
            assert quotient.right == divisor
            assert tuple(expr.iter_vars(quotient.left)) == (target,)
        assert _run_typed_loop(circuit) == (0, [0.5])


def test_unsigned_constant_remainder_keeps_width_in_classical_expressions(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "unsigned_remainder.qasm"
    wide = 2**65 + 3
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        "uint[8] total = ~(uint[2](3) % uint[8](5)); "
        "bit[1] picked = (uint[4](7) % uint[3](5))[1]; "
        f"uint[67] wide = uint[67]({wide}) % uint[67]({2**66+1}); "
        "if (total == 252) { rx(0.125) q; } "
        "if (bool(picked)) { rx(0.25) q; } "
        f"if (wide == {wide}) {{ rx(0.375) q; }} "
        "switch (uint[4](7) % uint[3](5)) { case 2 { rx(0.5) q; } }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (252, [0.125, 0.25, 0.375, 0.5])


@pytest.mark.parametrize(
    "statement",
    [
        "uint[4] value = uint[4](7) % uint[3](0);",
        "input uint[3] divisor; uint[4] value = uint[4](7) % divisor;",
        "input uint[4] dividend; uint[4] value = dividend % uint[3](2);",
        "uint[4] value = bit[4](uint[4](7)) % uint[3](2);",
    ],
)
def test_unsigned_remainder_requires_sized_constants_and_nonzero_divisor(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "invalid_unsigned_remainder.qasm"
    path.write_text(f"OPENQASM 3.1; {statement}", encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_sized_constant_integer_powers_preserve_result_widths(tmp_path: Path) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "sized_integer_powers.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        "uint[7] total = ~(uint[2](3) ** uint[6](2)); "
        "bit[1] sign = (int[4](-2) ** int[3](3))[3]; "
        "uint[67] wide = uint[67](2) ** uint[7](65); "
        f"uint[67] reduced = uint[67](3) ** uint[66]({2**65 + 1}); "
        "uint[1025] explicit = uint[1025](3) ** uint[2](2); "
        "if (total == 54) { rx(0.125) q; } "
        "if (bool(sign)) { rx(0.25) q; } "
        f"if (wide == {2**65}) {{ rx(0.375) q; }} "
        "if (reduced == 3) { rx(0.5) q; } "
        "if (explicit == 9) { rx(0.625) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (54, [0.125, 0.25, 0.375, 0.5, 0.625])


@pytest.mark.parametrize(
    "statement",
    [
        "input uint[3] exponent; uint[4] value = uint[4](2) ** exponent;",
        "input uint[4] base; uint[4] value = base ** uint[3](2);",
        "uint[4] value = bit[4](uint[4](2)) ** uint[3](2);",
        "x q[int[3](3) ** int[3](2)];",
        "x q[int[4](2) ** int[3](-1)];",
    ],
)
def test_sized_integer_powers_require_bounded_constant_integer_operands(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "invalid_sized_integer_powers.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[16] q; ' + statement,
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_unsigned_right_shift_keeps_high_bits_before_lossless_assignment(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shifted_unsigned_assignment.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "uint[8] wide = 230; uint[3] total = wide >> 5; "
        "if (true) { if (total == 7) { rx(0.5) q; } "
        "uint[5] total = 0; total = wide >> (uint[4](1) + uint[4](2)); "
        "if (total == 28) { rx(1.5) q; } }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        wide, outer = circuit.iter_declared_vars()
        (branch,) = circuit.data[-1].operation.blocks
        (shadow,) = branch.iter_declared_vars()
        for target, store in (
            (outer, circuit.data[1].operation),
            (shadow, branch.data[2].operation),
        ):
            assert store.lvalue == target
            result = store.rvalue
            assert isinstance(result, expr.Cast) and result.type == target.type
            shift = result.operand
            assert (
                isinstance(shift, expr.Binary)
                and shift.op is expr.Binary.Op.SHIFT_RIGHT
            )
            assert shift.type == wide.type == types.Uint(8)
            assert shift.left == wide
        assert _run_typed_loop(circuit) == (7, [0.5, 1.5])


@pytest.mark.parametrize(
    "update",
    [
        "total += wide;",
        "total = wide / uint[3](2);",
        "total = wide >> 4;",
        "total = wide >> total;",
    ],
)
def test_unsigned_assignment_still_requires_an_explicit_lossy_cast(
    tmp_path: Path, update: str
) -> None:
    path = tmp_path / "unproven_unsigned_assignment.qasm"
    path.write_text(
        "OPENQASM 3.0; uint[3] total = 7; uint[8] wide = 230; " + update,
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    "statement",
    [
        "bit[3] r; r += 1;",
        "bool flag = false; flag *= true;",
        "for uint[2] i in [0:2] { if (i == 1) { i += 1; } }",
        "uint[3] total = 5; total %= 2;",
    ],
)
def test_compound_arithmetic_rejects_unrepresentable_assignments(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "invalid_compound_arithmetic.qasm"
    path.write_text("OPENQASM 3.0; " + statement, encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("target", ["i", "i[0]"])
def test_live_typed_loop_index_remains_read_only(tmp_path: Path, target: str) -> None:
    path = tmp_path / "readonly_loop_index.qasm"
    path.write_text(
        f"OPENQASM 3.0; for uint[2] i in [0:2] {{ if (i == 1) {{ {target} = 1; }} }}",
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("iteration_set", "count", "body_size"),
    [("[0:1048575]", 1048576, 3), ("[2:1:0]", 0, 2)],
)
def test_captured_typed_loop_keeps_large_and_empty_ranges_compact(
    tmp_path: Path, iteration_set: str, count: int, body_size: int
) -> None:
    path = tmp_path / "captured_typed_range.qasm"
    path.write_text(
        "OPENQASM 3.0; uint[21] mode = 0; "
        f"for uint[21] i in {iteration_set} {{ if (i == mode) {{ continue; }} }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    for circuit in (loaded, _load_qasm_circuit(path)):
        values, _, body = circuit.data[-1].operation.params
        assert isinstance(values, range) and len(values) == count
        assert len(body.data) == body_size


@pytest.mark.parametrize(("start", "step", "end"), [(1, 1000000, 2), (3, -1000000, 1)])
def test_captured_singleton_typed_range_does_not_use_an_out_of_width_stride(
    tmp_path: Path, start: int, step: int, end: int
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "captured_singleton_range.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; uint[2] total = 0; '
        f"for uint[2] i in [{start}:{step}:{end}] {{ total = i; rx(i * 0.125) q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        assert tuple(var.name for var in circuit.iter_declared_vars()) == ("total",)
        indexset, _, _ = circuit.data[-1].operation.params
        assert isinstance(indexset, range) and indexset.step == step
        assert tuple(indexset) == (start,)
        assert _run_typed_loop(circuit) == (start, [start * 0.125])


def test_assignments_keep_execution_order_around_a_conditional_break(
    tmp_path: Path,
) -> None:
    circuit = QuantumCircuit(1, 2)
    done, stop = circuit.clbits
    with circuit.while_loop((done, False)):
        circuit.store(stop, expr.logic_not(done))
        with circuit.if_test((stop, True)):
            circuit.store(done, True)
            circuit.x(0)
            circuit.break_loop()
        circuit.h(0)
    source = qasm3_text(circuit)
    path = tmp_path / "assignments_before_exit.qasm"
    path.write_text(source, encoding="utf-8")

    loaded = _load_qasm_circuit(path)
    (body,) = loaded.data[0].operation.blocks
    (branch,) = body.data[1].operation.blocks
    assert [instruction.operation.name for instruction in body.data] == [
        "store",
        "if_else",
        "h",
    ]
    assert [instruction.operation.name for instruction in branch.data] == [
        "store",
        "x",
        "break_loop",
    ]
    assert qasm3_text(loaded) == source


@pytest.mark.parametrize("exit_statement", ["break", "continue"])
def test_standalone_writes_keep_order_around_a_loop_exit_after_dag_round_trip(
    tmp_path: Path, exit_statement: str
) -> None:
    path = tmp_path / "standalone_writes_around_exit.qasm"
    path.write_text(
        "OPENQASM 3.0; bit leave; "
        "for int i in [0:1] { bool flag; flag = false; flag = true; "
        f"if (leave) {{ {exit_statement}; }} flag = false; }}",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        (body,) = circuit.data[0].operation.blocks
        (flag,) = body.iter_declared_vars()
        replayed = dag_to_circuit(circuit_to_dag(body))
        first, second, jump, last = (item.operation for item in replayed.data)
        assert (first.name, second.name, jump.name, last.name) == (
            "store",
            "store",
            "if_else",
            "store",
        )
        assert tuple(jump.iter_captured_vars()) == (flag,)
        assert [item.rvalue.value for item in (first, second, last)] == [
            False,
            True,
            False,
        ]


def test_branch_local_writes_keep_order_around_a_nested_loop_exit(
    tmp_path: Path,
) -> None:
    path = tmp_path / "branch_local_writes_around_exit.qasm"
    path.write_text(
        "OPENQASM 3.0; bit enable; bit leave; bit result; "
        "for int i in [0:1] { if (enable) { bool flag; flag = false; "
        "flag = true; if (leave) { break; } flag = false; result = flag; } }",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(path)

    (body,) = circuit.data[0].operation.blocks
    (branch,) = body.data[0].operation.blocks
    (flag,) = branch.iter_declared_vars()
    replayed = dag_to_circuit(circuit_to_dag(branch))
    first, second, jump, last, result = (item.operation for item in replayed.data)
    assert [item.rvalue.value for item in (first, second, last)] == [False, True, False]
    assert jump.name == "if_else" and tuple(jump.iter_captured_vars()) == (flag,)
    assert result.rvalue == flag


@pytest.mark.parametrize(
    ("unit", "written_duration", "written_unit"),
    [("ns", 1000, "ns"), ("ps", 1, "ns"), ("dt", 1000, "dt")],
)
def test_qasm_duration_parameters_require_binding_before_export(
    tmp_path: Path, unit: str, written_duration: int, written_unit: str
) -> None:
    delay = Parameter("wait")
    circuit = QuantumCircuit(1)
    circuit.delay(2 * delay, 0, unit=unit)

    with pytest.raises(ValueError, match="Bind the duration parameters before export"):
        qasm3_text(circuit)

    path = tmp_path / "bound_duration.qasm"
    path.write_text(
        qasm3_text(circuit.assign_parameters({delay: 500})), encoding="utf-8"
    )
    operation = _load_qasm_circuit(path).data[0].operation
    assert operation.params == [written_duration]
    assert operation.unit == written_unit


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
    ("statement", "indices"),
    [
        ("x q[-5 / 2];", [8]),
        ("x q[5 / -2];", [8]),
        ("x q[-5 % 2];", [9]),
        ("x q[5 % -2];", [1]),
        ("x q[2 ** 3];", [8]),
        ("x q[int[3](-5 / 2)];", [8]),
        ("x q[-5 / 2: 5 % -2: -3 / 2];", [8, 9]),
        ("x q[{-5 / 2, 7 % 4, (2 ** 3) - 1}];", [8, 3, 7]),
    ],
)
def test_untyped_integer_wire_selectors_preserve_exact_values(
    tmp_path: Path, statement: str, indices: list[int]
) -> None:
    path = tmp_path / "integer_wire_operands.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[10] q; ' + statement,
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        assert [
            circuit.find_bit(item.qubits[0]).index for item in circuit.data
        ] == indices


@pytest.mark.parametrize(
    "index", ["1 / 0", "7 % 0", "2 ** -1", "2 ** 99999999", "5.0 / 2", "i / 2"]
)
def test_integer_wire_arithmetic_requires_a_bounded_constant(
    tmp_path: Path, index: str
) -> None:
    path = tmp_path / "invalid_integer_wire_operands.qasm"
    source = 'OPENQASM 3.1; include "stdgates.inc"; qubit[10] q; '
    if index.startswith("i"):
        source += "input uint[4] i; "
    path.write_text(source + f"x q[{index}];", encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("statement", "qubits", "clbits"),
    [
        ("x q[uint[2](3) + uint[2](1)];", [0], []),
        ("x q[int[3](-1) * int[3](2) + int[3](1)];", [3], []),
        ("x q[-(int[3](2) - int[3](1))];", [3], []),
        ("x q[int[2](1) + int[3](1)];", [2], []),
        ("x q[int[3](2) + int[2](1)];", [3], []),
        ("x q[int[2](-2) * int[3](2)];", [0], []),
        ("x q[int[3](-1) + uint[2](2)];", [1], []),
        ("x q[uint[2](0) - int[3](1)];", [3], []),
        ("x q[(uint[2](3) + uint[2](2)) * int[4](-2)];", [2], []),
        ("x q[uint[4](7) % uint[3](5)];", [2], []),
        ("x q[uint[3](5) ** uint[2](2)];", [1], []),
        ("x q[(uint[2](3) ** uint[4](2)) % uint[4](7)];", [2], []),
        ("x q[int[3](-2) ** int[4](3) + int[4](7)];", [3], []),
        ("x q[int[4](-2) ** uint[2](3) + int[4](7)];", [3], []),
        ("x q[(uint[2](3) + uint[2](2)) % uint[3](2)];", [1], []),
        (f"x q[uint[66]({2**65+2}) % uint[66]({2**65})];", [2], []),
        ("x q[uint[3](2) % (uint[66](1) << 65)];", [2], []),
        ("x q[int[4](-5) / int[3](2)];", [2], []),
        ("x q[int[4](5) / int[3](-2)];", [2], []),
        ("x q[int[4](-5) / int[3](-2)];", [2], []),
        ("x q[int[4](-5) % uint[3](2)];", [3], []),
        ("x q[int[4](5) % int[3](-2)];", [1], []),
        (f"x q[int[68](-{2**66+3}) % int[4](4)];", [1], []),
        ("x q[int[3](true)];", [1], []),
        ("x q[int[1](false)];", [0], []),
        ("x q[int[3](uint[2](1) < uint[2](2))];", [1], []),
        ("x q[int[3](0.125 - 1.75)];", [3], []),
        ("x q[int[3](-4.9)];", [0], []),
        ("x q[uint[2](-0.9)];", [0], []),
        ("x q[-uint[4](15)];", [1], []),
        ("x q[(uint[65](1) << 64) >> 64];", [1], []),
        ("x q[int[2]((uint[65](1) << 64) >> 64)];", [1], []),
        ("x q[uint[2](uint[3](5)[0])];", [1], []),
        ("x q[uint[2](uint[3](5)[uint[2](1)])];", [0], []),
        ("x q[uint[2](uint[3](5)[0]) + uint[2](1)];", [2], []),
        ("x q[uint[2]((int[4](1) - int[4](3))[3])];", [1], []),
        ("x q[uint[2]((uint[67](1) << 65)[65])];", [1], []),
        ("c[uint[2](uint[3](5)[0])] = measure q[0];", [0], [1]),
        ("x q[int[2](uint[2](2) + uint[2](1))];", [3], []),
        ("let wire = q[uint[2](3) + uint[2](2)]; x wire;", [1], []),
        ("c[uint[2](0) - uint[2](1)] = measure q[1];", [1], [3]),
        ("c[int[3](1) - int[3](3)] = measure q[int[2](-1) + int[2](1)];", [0], [2]),
        ("c[uint[2](2.0)] = measure q[uint[2](1.0)];", [1], [2]),
        ("c[uint[3](2.9)] = measure q[int[3](-1.9)];", [3], [2]),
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


@pytest.mark.parametrize("modifier", ["ctrl", "negctrl"])
@pytest.mark.parametrize(
    "count",
    [
        "uint[2](3) + uint[2](2)",
        "int[3](2) - int[3](1)",
        "int[3](2) - int[2](1)",
        "uint[2](2) - int[3](1)",
        "int[4](5) % int[3](-2)",
        "uint[8](17) % uint[4](4)",
        "uint[3](5) ** uint[2](2)",
        "uint[2](uint[3](5)[0])",
        "(-5 / 2) + 3",
        "7 % 3",
    ],
)
def test_typed_control_counts_are_evaluated_before_selecting_operand_roles(
    tmp_path: Path, modifier: str, count: str
) -> None:
    path = tmp_path / "typed_control_count.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[3] q; '
        f"{modifier}({count}) @ x q[2], q[0];",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    expected = np.zeros((8, 8))
    for basis in range(8):
        active = bool(basis & 4) == (modifier == "ctrl")
        expected[basis ^ int(active), basis] = 1

    for circuit in (loaded, _load_qasm_circuit(path)):
        np.testing.assert_allclose(Operator(circuit).data, expected, atol=1e-15)


@pytest.mark.parametrize(
    "statement",
    [
        "ctrl(uint[2](3) + uint[2](1)) @ x q[0];",
        "ctrl(int[3](1) - int[3](1)) @ x q[0];",
        "negctrl(uint[2](c)) @ x q[0], q[1];",
        "ctrl(float[64](1.0)) @ x q[0], q[1];",
        "ctrl(uint[2](uint[3](5)[3])) @ x q[0], q[1];",
        "ctrl(uint[2](uint[3](5)[c])) @ x q[0], q[1];",
        "ctrl(uint[2](uint[3](c)[0])) @ x q[0], q[1];",
    ],
)
def test_typed_control_counts_require_a_positive_compile_time_integer(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "invalid_typed_control_count.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[2] q; bit[2] c; ' + statement,
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    ("statement", "diagonal"),
    [
        ("pow(int[2](uint[2](3))) @ s q[0];", [1, -1j, 1, -1j]),
        ("pow(int[3](-2) + int[3](1)) @ s q[0];", [1, -1j, 1, -1j]),
        ("pow(uint[2](3) ** uint[2](2)) @ s q[0];", [1, 1j, 1, 1j]),
        (
            "pow(uint[2](3) + uint[2](3)) @ gphase(0.125);",
            [exp(0.25j)] * 4,
        ),
        (
            "negctrl(uint[2](3) + uint[2](2)) @ ctrl(int[3](1)) @ "
            "pow(uint[2](3) + uint[2](3)) @ gphase(0.125) q[1], q[0];",
            [1, exp(0.25j), 1, 1],
        ),
        (
            "pow(float[64](0.5)) @ s q[0];",
            [1, exp(0.25j * pi), 1, exp(0.25j * pi)],
        ),
        (
            "pow(float[64](int[4](-2))) @ s q[0];",
            [1, -1, 1, -1],
        ),
        (
            "pow(float[64](float[64](1.0 / 3.0))) @ gphase(pi/2);",
            [exp(1j * pi / 6)] * 4,
        ),
        ("negctrl @ pow(float[64](0.5)) @ gphase(pi) q[0];", [1j, 1, 1j, 1]),
        (
            "pow((uint[2](3) + uint[2](3)) / float[64](4)) @ s q[0];",
            [1, exp(0.25j * pi), 1, exp(0.25j * pi)],
        ),
        (
            "negctrl @ pow(1.0 - float[64](0.25)) @ gphase(pi) q[0];",
            [exp(0.75j * pi), 1, exp(0.75j * pi), 1],
        ),
        (
            "pow(-(float[64](0.25) - 1.0)) @ gphase(pi/2);",
            [exp(0.375j * pi)] * 4,
        ),
    ],
)
def test_typed_gate_powers_round_trip_with_authored_signedness(
    tmp_path: Path, statement: str, diagonal: list[complex]
) -> None:
    path = tmp_path / "typed_gate_power.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[2] q; ' + statement,
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        np.testing.assert_allclose(
            Operator(circuit).data, np.diag(diagonal), rtol=1e-15, atol=1e-15
        )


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
    "statement",
    [
        "x q[2:0];",
        "reset q[0:-1:2];",
        "barrier q[2:0];",
    ],
)
def test_direct_quantum_operand_rejects_empty_view(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "empty_quantum_operand.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[3] q; bit[3] c; ' + statement,
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="must select at least one wire"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("target, operand", [("2:0", "0:1"), ("0:1", "2:0")])
def test_measurement_with_only_one_empty_view_is_rejected(
    tmp_path: Path, target: str, operand: str
) -> None:
    path = tmp_path / "mismatched_empty_measurement.qasm"
    path.write_text(
        f"OPENQASM 3.1; qubit[3] q; bit[3] c; c[{target}] = measure q[{operand}];",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="register size error"):
        _load_qasm_circuit(path)


def test_operandless_barrier_still_covers_the_register(tmp_path: Path) -> None:
    path = tmp_path / "operandless_barrier.qasm"
    path.write_text("OPENQASM 3.1; qubit[3] q; barrier;", encoding="utf-8")
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        (barrier,) = circuit.data
        assert barrier.operation.name == "barrier"
        assert barrier.qubits == tuple(circuit.qubits)


@pytest.mark.parametrize(
    "write_index",
    [
        "int[3](1) - int[3](2)",
        "-int[3](1)",
        "int[2](0) - int[3](1)",
        "int[3](-1) * (uint[2](3) + uint[2](2))",
    ],
)
def test_signed_constant_indices_use_the_order_of_a_classical_alias(
    tmp_path: Path, write_index: str
) -> None:
    path = tmp_path / "signed_alias_indices.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] flags = "1000"; '
        "let view = flags[{3, 1}]; "
        f"view[{write_index}] = true; "
        "if (view[int[2](-1) + int[2](1)]) { rx(0.25) q; } "
        "if (flags == 10) { rx(0.5) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        assert circuit.data[1].operation.lvalue == expr.lift(circuit.clbits[1])
        assert _run_typed_loop(circuit) == (None, [0.25, 0.5])


def test_unsigned_loop_values_widen_for_signed_comparison_and_indexing(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "widened_signed_loop.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] flags = "0000"; '
        "for uint[2] index in [0:3] { "
        "if (int[4](index) > int[4](1)) { rx(index * 0.25) q; } "
        "if (int[2](index) < int[2](0)) { rx(index * 0.5) q; } "
        "if (int[4](index) < int[4](2)) { flags[{3,1}][int[8](index)] = true; } } "
        "if (flags == 10) { rx(1.75) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        flags, view = circuit.cregs
        assert list(view) == [flags[3], flags[1]]
        assert _run_typed_loop(circuit) == (None, [0.5, 1.0, 0.75, 1.5, 1.75])


def test_nested_same_width_signed_cast_keeps_a_live_alias_pattern(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nested_runtime_signed_cast.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[3] flags = "001"; '
        "let view = flags[{2,1,0}]; "
        "if (int[3](int[3](view)) == int[3](-4)) { rx(0.25) q; } "
        "if (int[3](int[3](view)) > int[3](0)) { rx(4) q; } "
        "if (bit(int[1](int[1](view[2])))) { rx(0.5) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.25, 0.5])


def test_signed_widening_preserves_negative_runtime_values_and_indices(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "signed_widening.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] flags; '
        'for uint[2] raw in [0:3] { flags = "0000"; '
        "if (int[5](int[3](int[2](raw))) < int[5](0)) { rx(raw * 0.25) q; } "
        "flags[{3,1}][int[8](int[2](raw))] = true; "
        "if (flags == 8) { rx(1.25) q; } if (flags == 2) { rx(1.5) q; } }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        flags, view = circuit.cregs
        assert list(view) == [flags[3], flags[1]]
        assert _run_typed_loop(circuit) == (None, [1.25, 1.5, 0.5, 1.25, 0.75, 1.5])


def test_mixed_width_signed_comparisons_preserve_order_and_equality(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "mixed_width_signed_comparisons.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        'bit[2] small = "01"; bit[4] large = "0000"; '
        "let view = small[{1,0}]; "
        "if (int[2](view) == int[65](-2)) { rx(0.125) q; } "
        "if (int[2](view) < int[4](large)) { rx(0.25) q; } "
        "if (int[4](large) > int[2](view)) { rx(0.375) q; } "
        "if (int[2](view) >= int[4](large)) { rx(8) q; } "
        'large = "1110"; '
        "if (int[4](large) == int[2](view)) { rx(0.5) q; } "
        'small = "10"; '
        "if (int[2](view) >= int[4](large)) { rx(0.625) q; } "
        "if (int[2](view) != int[4](large)) { rx(0.75) q; } "
        "if (int[4](large) <= int[2](view)) { rx(0.875) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (
            None,
            [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875],
        )


def test_signed_constants_from_arithmetic_compare_with_live_values(
    tmp_path: Path,
) -> None:
    path = tmp_path / "signed_arithmetic_comparisons.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[3] flags = "111"; '
        "if (-(int[3](2) - int[3](1)) == int[3](flags)) { rx(0.125) q; } "
        "if (int[3](-2) + int[3](1) < int[4](1) * int[4](2)) { rx(0.25) q; } "
        "if (int[3](-2) + int[3](1) == int[5](-1)) { rx(0.375) q; } "
        "if (int[3](-3) + uint[2](2) == int[3](flags)) { rx(0.5) q; } "
        "if (uint[2](1) - int[4](3) < int[3](flags)) { rx(0.625) q; } "
        "if (int[3](-1) * int[3](-1) < int[4](-1)) { rx(8) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    path.write_text(qasm3_text(original), encoding="utf-8")

    for circuit in (original, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.125, 0.25, 0.375, 0.5, 0.625])


def test_casts_preserve_signed_constant_arithmetic_results(tmp_path: Path) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "cast_signed_arithmetic.qasm"
    negative = "int[3](1) - int[4](4)"
    exact_wide = f"int[65](-{2**64}) + int[2](1)"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        f"bool enabled = bool({negative}); "
        "bit scalar = bit(int[1](0) + int[1](-1)); "
        f"bit[4] pattern = bit[4]({negative}); "
        f"uint[4] encoded = uint[4]({negative}); "
        "uint[5] widened = uint[5](int[3](2) * int[4](3)); "
        f"uint[65] wide = uint[65]({exact_wide}); "
        "if (enabled) { rx(0.125) q; } if (scalar) { rx(0.25) q; } "
        "if (bool(int[3](1) - int[4](1))) { rx(8) q; } "
        'if (pattern == "1101") { rx(0.375) q; } '
        "if (encoded == 13) { rx(0.5) q; } if (widened == 6) { rx(0.625) q; } "
        f"if (wide == {2**64+1}) {{ rx(0.75) q; }}",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (
            None,
            [0.125, 0.25, 0.375, 0.5, 0.625, 0.75],
        )


@pytest.mark.parametrize(
    "statement",
    [
        "bit[3] out = bit[3](int[3](1) - int[4](4));",
        "uint[5] out = uint[5](int[3](1) - int[4](4));",
        "uint[2] out = uint[2](int[3](1) + int[4](3));",
        "if (bool((int[2](1) + int[2](1)) + int[4](-1))) { x q; }",
        "bit[3] flags; if (bool(int[3](flags) + int[3](1))) { x q; }",
    ],
)
def test_casts_of_signed_arithmetic_check_width_and_constness(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "unproven_cast_signed_arithmetic.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; ' + statement,
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_wider_signed_comparisons_promote_narrow_unsigned_values(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "signed_unsigned_comparisons.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        'bit[4] flags = "1111"; let view = flags[{3,2,1,0}]; uint[3] narrow = 7; '
        "if (int[4](view) < narrow) { rx(0.125) q; } "
        "if (narrow > int[4](view)) { rx(0.25) q; } "
        "if (int[4](view) >= narrow) { rx(8) q; } "
        'flags = "1110"; '
        "if (int[4](view) == uint[3](7)) { rx(0.375) q; } "
        "if (narrow != int[4](view)) { rx(8) q; } "
        "if (int[4](view) > (narrow ^ uint[3](2))) { rx(0.5) q; } "
        "if ((narrow ^ uint[3](2)) <= int[4](view)) { rx(0.625) q; } "
        "if (int[65](-2) + int[65](1) < narrow) { rx(0.75) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (
            None,
            [0.125, 0.25, 0.375, 0.5, 0.625, 0.75],
        )


@pytest.mark.parametrize("other", ["uint[5](7)", "bits"])
def test_signed_comparison_requires_a_losslessly_promotable_unsigned_operand(
    tmp_path: Path, other: str
) -> None:
    path = tmp_path / "signed_unsigned_unproven.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] flags; bit[3] bits; '
        f"if (int[4](flags) < {other}) {{ x q; }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_boolean_to_signed_cast_preserves_comparisons_and_alias_indices(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "boolean_signed_casts.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; '
        'bool enabled = false; bit[4] flags = "0000"; let view = flags[{3,1}]; '
        "view[int[8](enabled)] = true; "
        "if (int[3](!enabled) == int[3](1)) { rx(0.125) q; } "
        "if (view[int[5](bool(enabled))]) { rx(0.25) q; } "
        "enabled = true; flags[{3,1}][int[8](enabled && !false)] = true; "
        "if (int[3](enabled) == int[3](1)) { rx(0.375) q; } "
        "if (flags == 10) { rx(0.5) q; } "
        "if (int[4](enabled) <= int[3](0)) { rx(8) q; }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.125, 0.25, 0.375, 0.5])


@pytest.mark.parametrize(
    "statement",
    [
        "x q[int[1](true)];",
        "bool enabled = true; if (int[1](enabled) == int[1](0)) { x q[0]; }",
        "bit enabled = true; if (int[3](enabled) == int[3](1)) { x q[0]; }",
        "bit[2] flags; if (int[3](flags[0]) == int[3](1)) { x q[0]; }",
    ],
)
def test_signed_cast_requires_a_representable_boolean_or_width_matching_bit(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "invalid_boolean_signed_cast.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[2] q; ' + statement,
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_float_to_integer_casts_preserve_classical_indices_and_case_labels(
    tmp_path: Path,
) -> None:
    from quport.pipeline import _translate_to_basis

    path = tmp_path / "float_integer_casts.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit q; bit[4] flags; '
        "let view = flags[{3,0,2,1}]; "
        "flags[{3,0,2,1}][uint[3](2.9)] = true; "
        "view[int[3](-1.9)] = true; "
        "if (view[uint[3](2.9)]) { rx(0.125) q; } "
        "if (int[3](-1.9) == int[3](-1)) { rx(0.25) q; } "
        "switch (int[4](flags)) { case int[4](6.9) { rx(0.5) q; } }",
        encoding="utf-8",
    )
    original = _load_qasm_circuit(path)
    compiled = _translate_to_basis(original, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (original, compiled, _load_qasm_circuit(path)):
        stores = [
            item.operation for item in circuit.data if item.operation.name == "store"
        ]
        assert len(stores) == 2
        assert {store.lvalue for store in stores} == {
            expr.lift(circuit.clbits[1]),
            expr.lift(circuit.clbits[2]),
        }
        assert _run_typed_loop(circuit) == (None, [0.125, 0.25, 0.5])


@pytest.mark.parametrize(
    "statement",
    [
        "x q[uint[2](5.0)];",
        "x q[int[3](-5.1)];",
        "x q[int[3](1e400)];",
        "if (flags[uint[2](5.0)]) { x q[0]; }",
    ],
)
def test_float_to_integer_index_cast_requires_a_finite_in_range_result(
    tmp_path: Path, statement: str
) -> None:
    path = tmp_path / "invalid_float_integer_cast.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[4] q; bit[4] flags; ' + statement,
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


@pytest.mark.parametrize(
    "index",
    [
        "int[2](1) + int[2](1)",
        "-int[2](-2)",
        "int[2](1) + int[3](3)",
        "(int[2](1) + int[2](1)) + int[3](-1)",
        "int[2](selector) + int[2](0)",
        "int[3](3) + uint[2](3)",
        "(int[3](3) + uint[2](2)) + int[6](-4)",
        "int[3](0) + selector",
        "int[3](-1) + uint[3](2)",
        "uint[4](2) + int[3](-1)",
        "int[3](1) / int[3](0)",
        "int[3](1) % int[3](0)",
        "int[3](-4) / int[3](-1)",
        "int[3](-4) % int[3](-1)",
    ],
)
def test_signed_index_arithmetic_checks_each_intermediate_width(
    tmp_path: Path, index: str
) -> None:
    path = tmp_path / "unproven_signed_index.qasm"
    path.write_text(
        "OPENQASM 3.1; qubit q; bit[8] flags; uint[2] selector = 0; "
        f"let view = flags[7:-1:0]; view[{index}] = true;",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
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


def test_classical_array_aliases_keep_shared_storage_through_mapping_and_reload(
    tmp_path: Path,
) -> None:
    from quport.config import MultiQPUConfig
    from quport.pipeline import map_and_transpile

    path = tmp_path / "shared_classical_bits.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[2] q; '
        'bit gate_on = 1; bit[3] data = "100"; uint[1] index = 0; '
        "if (gate_on) { let forward = data[{1, 2}]; let reverse = data[{2, 1}]; "
        "forward = reverse; if (data == 2) { rx(0.25) q[0]; } "
        "reverse[index] = bool(forward[0]); if (data == 6) { rx(0.5) q[1]; } }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=2,
        comm_qubits_per_qpu=0,
        basis_gates=("rx", "cx"),
        optimization_level=0,
    )
    mapped = map_and_transpile(loaded, config, seed=0).mapped_circuit

    for original in (loaded, mapped):
        path.write_text(qasm3_text(original), encoding="utf-8")
        replayed = _load_qasm_circuit(path)
        for circuit in (original, replayed):
            assert _run_typed_loop(circuit) == (None, [0.25, 0.5])
            assert circuit.num_clbits == 4
            data, forward, reverse = circuit.cregs
            assert list(data) == circuit.clbits[1:]
            assert list(forward) == [data[1], data[2]]
            assert list(reverse) == [data[2], data[1]]
            (body,) = circuit.data[-1].operation.blocks
            swap = body.data[0].operation
            assert swap.name == "store"
            assert swap.lvalue == expr.lift(forward)
            assert swap.rvalue == expr.lift(reverse)


@pytest.mark.parametrize(
    "marked, whole_store", [(False, False), (True, False), (True, True)]
)
def test_generated_backing_marker_keeps_only_original_register_views(
    tmp_path: Path, marked: bool, whole_store: bool
) -> None:
    path = tmp_path / "generated_backing.qasm"
    marker = "// quport: classical bit backing\n" if marked else ""
    assignment = 'quport_classical_bits_2 = "001";\n' if whole_store else ""
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit[1] q;\n'
        f"{marker}bit[3] quport_classical_bits_2;\n"
        "let view = quport_classical_bits_2[{2}];\n"
        f"{assignment}view = measure q;",
        encoding="utf-8",
    )
    circuit = _load_qasm_circuit(path)
    assert [register.name for register in circuit.cregs] == (
        ["view"] if marked and not whole_store else ["quport_classical_bits_2", "view"]
    )
    assert circuit.num_clbits == 3
    assert list(circuit.cregs[-1]) == [circuit.clbits[2]]
    assert circuit.data[-1].clbits == (circuit.clbits[2],)
    if whole_store:
        store = circuit.data[0].operation
        assert store.name == "store" and store.lvalue == expr.lift(circuit.cregs[0])


def test_qubit_array_aliases_round_trip_as_ordered_views(tmp_path: Path) -> None:
    from quport.config import MultiQPUConfig
    from quport.pipeline import map_and_transpile

    path = tmp_path / "qubit_array_aliases.qasm"
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; qubit[2] a; qubit[3] b; '
        "bit[4] result; let front = b[2:-1:1]; let tail = a[{1, 0}]; "
        "let joined = front ++ tail; let selected = joined[{3, 0, 2, 1}]; "
        "x selected; cx selected[0:1], selected[2:3]; result = measure selected;",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    replayed = _load_qasm_circuit(path)

    order = [0, 4, 1, 3]
    controls = {(0, 1), (4, 3)}

    def operands(circuit: QuantumCircuit, name: str) -> list[tuple[int, ...]]:
        return [
            tuple(circuit.find_bit(bit).index for bit in (*item.qubits, *item.clbits))
            for item in circuit.data
            if item.operation.name == name
        ]

    for circuit in (loaded, replayed):
        assert [register.name for register in circuit.qregs] == ["a", "b"]
        assert operands(circuit, "x") == [(wire,) for wire in order]
        assert operands(circuit, "cx") == [(0, 1), (4, 3)]
        assert operands(circuit, "measure") == list(zip(order, range(4), strict=True))

    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=5,
        comm_qubits_per_qpu=0,
        basis_gates=("x", "cx"),
        optimization_level=0,
    )
    mapped = map_and_transpile(loaded, config, seed=0).mapped_circuit
    assert mapped.layout is not None
    physical = mapped.layout.final_index_layout()
    path.write_text(qasm3_text(mapped), encoding="utf-8")

    for circuit in (mapped, _load_qasm_circuit(path)):
        assert sorted(operands(circuit, "x")) == sorted(
            (physical[wire],) for wire in order
        )
        assert set(operands(circuit, "cx")) == {
            (physical[control], physical[target]) for control, target in controls
        }
        assert sorted(operands(circuit, "measure"), key=lambda pair: pair[1]) == [
            (physical[wire], index) for index, wire in enumerate(order)
        ]


@pytest.mark.parametrize("view", ["q[{1, 1}]", "q[0:1] ++ q[1:2]"])
def test_qubit_array_alias_still_rejects_duplicate_wires(
    tmp_path: Path, view: str
) -> None:
    path = tmp_path / "repeated_qubits.qasm"
    path.write_text(
        f"OPENQASM 3.1; qubit[3] q; let duplicate = {view};",
        encoding="utf-8",
    )

    with pytest.raises(
        typer.BadParameter, match="Register bits must not be duplicated"
    ):
        _load_qasm_circuit(path)


@pytest.mark.parametrize("kind", ["bit", "qubit"])
@pytest.mark.parametrize("view", ["2:0", "0:-1:2"])
def test_register_alias_rejects_empty_slice(
    tmp_path: Path, kind: str, view: str
) -> None:
    path = tmp_path / "empty_register_alias.qasm"
    path.write_text(
        f"OPENQASM 3.1; {kind}[3] source; let empty = source[{view}];",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="must select at least one wire"):
        _load_qasm_circuit(path)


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


def test_whole_bit_register_comparison_can_widen_an_unsized_literal(
    tmp_path: Path,
) -> None:
    path = tmp_path / "widened_register_comparison.qasm"
    path.write_text(
        "OPENQASM 3.0; bit[3] data; qubit q; if (data < 10) { reset q; }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    for circuit in (loaded, _load_qasm_circuit(path)):
        condition = circuit.data[0].operation.condition
        assert (
            isinstance(condition, expr.Binary) and condition.op is expr.Binary.Op.LESS
        )
        assert condition.left.type == condition.right.type == types.Uint(4)
        assert condition.right.value == 10
        assert tuple(expr.iter_vars(condition.left)) == (expr.lift(circuit.cregs[0]),)


@pytest.mark.parametrize(
    ("operator", "diagnostic"),
    [("<", "unhandled binary"), ("==", "conditions must be")],
)
def test_sized_loop_comparison_requires_fit_without_an_explicit_cast(
    tmp_path: Path, operator: str, diagnostic: str
) -> None:
    path = tmp_path / "untyped_loop_comparison.qasm"
    path.write_text(
        f"OPENQASM 3.0; qubit q; for uint[2] i in [0:3] "
        f"{{ if (i {operator} 4) {{ reset q; }} }}",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match=diagnostic):
        _load_qasm_circuit(path)


def test_wide_unsized_comparisons_preserve_live_unsigned_values(
    tmp_path: Path,
) -> None:
    from quport.config import MultiQPUConfig
    from quport.pipeline import map_and_transpile

    upper = 2**53 + 1
    path = tmp_path / "wide_unsigned_comparisons.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        f"uint[53] total = {upper - 2}; if (total < {upper}) {{ rx(0.5) q; }} "
        f"if ({upper} < total) {{ rx(16) q; }} "
        "for uint[2] i in [0:3] { if (i < uint[3](4)) { rx(i * 0.25) q; } }",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    config = MultiQPUConfig(
        n_qpus=1,
        compute_qubits_per_qpu=1,
        comm_qubits_per_qpu=0,
        basis_gates=("rx", "cx"),
        optimization_level=0,
    )
    mapped = map_and_transpile(loaded, config, seed=0).mapped_circuit
    path.write_text(qasm3_text(mapped), encoding="utf-8")

    for circuit in (loaded, mapped, _load_qasm_circuit(path)):
        condition = next(
            item.operation.condition
            for item in circuit.data
            if item.operation.name == "if_else"
        )
        assert isinstance(condition, expr.Binary)
        assert condition.op is expr.Binary.Op.LESS
        runtime, literal = condition.left, condition.right
        assert runtime.type == literal.type == types.Uint(54)
        assert isinstance(runtime, expr.Cast) and runtime.operand.type == types.Uint(53)
        assert isinstance(literal, expr.Value) and literal.value == upper
        assert _run_typed_loop(circuit) == (upper - 2, [0.5, 0.0, 0.25, 0.5, 0.75])


@pytest.mark.parametrize("typed_literal", [False, True])
def test_unsigned_comparison_preserves_integer_beyond_sdk_word(
    tmp_path: Path, typed_literal: bool
) -> None:
    from quport.pipeline import _translate_to_basis

    boundary = 2**64
    literal = str(boundary + 1)
    if typed_literal:
        literal = f"uint[65]({literal})"
    path = tmp_path / "exact_wide_unsigned_literal.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "uint[65] total = uint[65](1) << 64; "
        f"uint[65] above = {boundary + 1}; "
        f"if (total < {literal}) {{ rx(0.5) q; }} "
        f"if ({literal} == total) {{ rx(16) q; }} "
        f"if (above == {literal}) {{ rx(0.75) q; }} "
        f"if ({boundary} < {boundary + 1}) {{ rx(0.25) q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    compiled = _translate_to_basis(loaded, ("rx", "cx"), seed=0)
    path.write_text(qasm3_text(compiled), encoding="utf-8")

    for circuit in (loaded, compiled, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (boundary, [0.5, 0.75, 0.25])


def test_wide_bitstring_preserves_low_and_leading_bits(tmp_path: Path) -> None:
    payload = 2**64 + 1
    bitstring = f'"{payload:066b}"'
    path = tmp_path / "wide_bitstring.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        f"uint[66] total = {bitstring}; "
        f"if (total == {payload}) {{ rx(0.5) q; }} "
        f"if ({bitstring}[0]) {{ rx(0.25) q; }} "
        f"if ({bitstring}[65]) {{ rx(16) q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    for circuit in (loaded, _load_qasm_circuit(path)):
        assert circuit.data[0].operation.rvalue.type == types.Uint(66)
        assert _run_typed_loop(circuit) == (payload, [0.5, 0.25])


@pytest.mark.parametrize(
    ("update", "expected"),
    [
        ("total += {literal};", 1),
        ("total = {literal} ^ total;", 1),
        ("total = total ^ {literal};", 1),
        ("total >>= {literal};", 0),
    ],
)
def test_wide_implicit_binary_literals_round_trip_exactly(
    tmp_path: Path, update: str, expected: int
) -> None:
    payload = 2**64 + 1
    path = tmp_path / "wide_binary_update.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "uint[65] total = uint[65](1) << 64; "
        f"if (true) {{ {update.format(literal=payload)} }} "
        f"if (total == {expected}) {{ rx(0.5) q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    for circuit in (loaded, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (expected, [0.5])


def test_wide_binary_literal_still_needs_to_fit_the_operand(tmp_path: Path) -> None:
    path = tmp_path / "invalid_wide_binary_update.qasm"
    path.write_text(
        f"OPENQASM 3.0; uint[65] total = 0; total += {2**65 + 1};",
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match="Unable to parse OpenQASM 3"):
        _load_qasm_circuit(path)


def test_bool_cast_of_large_nonzero_integer_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "wide_bool_cast.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        f"bool enabled = bool({2**1100 + 1}); if (enabled) {{ rx(0.5) q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    for circuit in (loaded, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (None, [0.5])


def test_wide_signed_comparison_keeps_adjacent_negative_values(
    tmp_path: Path,
) -> None:
    boundary = 2**64
    path = tmp_path / "exact_wide_signed_literal.qasm"
    path.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit q; '
        "uint[65] total = uint[65](1) << 64; "
        f"if (int[65](total) < {-boundary + 1}) {{ rx(0.5) q; }} "
        f"if (int[65](total) == int[65]({-boundary})) {{ rx(0.25) q; }} "
        f"if (int[65](total) == int[65]({-boundary + 1})) {{ rx(16) q; }}",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    for circuit in (loaded, _load_qasm_circuit(path)):
        assert _run_typed_loop(circuit) == (boundary, [0.5, 0.25])


@pytest.mark.parametrize(
    ("statement", "width"), [("if", 65), ("while", 65), ("if", 1101)]
)
def test_legacy_wide_register_condition_keeps_the_exact_integer(
    tmp_path: Path,
    statement: str,
    width: int,
) -> None:
    limit = 2 ** (width - 1) + 1
    register = ClassicalRegister(width, "data")
    library = QuantumCircuit(1)
    library.add_register(register)
    control = library.if_test if statement == "if" else library.while_loop
    with control((register, limit)):
        library.reset(0)

    path = tmp_path / "wide_register_condition.qasm"
    path.write_text(
        f"OPENQASM 3.0; bit[{width}] data; qubit q; "
        f"{statement} (data == {limit}) {{ reset q; }}",
        encoding="utf-8",
    )
    authored = _load_qasm_circuit(path)

    for circuit in (library, authored):
        source = qasm3_text(circuit)
        assert f"{statement} (data == {limit})" in source
        path.write_text(source, encoding="utf-8")
        reloaded = _load_qasm_circuit(path)
        (restored_register,) = reloaded.cregs
        assert reloaded.data[0].operation.condition == (restored_register, limit)
        assert circuit.data[0].operation.condition == (register, limit)


@pytest.mark.parametrize(
    ("index", "bit"),
    [
        ("uint[2](3) + uint[2](1)", 3),
        ("(uint[4](1) << 3) >> 3", 2),
        ("int[2]((uint[65](1) << 64) >> 64)", 2),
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


def test_wide_constant_shift_outside_an_unsigned_value_is_rejected(
    tmp_path: Path,
) -> None:
    path = tmp_path / "out_of_bounds_wide_index.qasm"
    path.write_text(
        "OPENQASM 3.0; qubit q; uint[65] value = 1; "
        "if (value[uint[65](1) << 64]) { reset q; }",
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


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("kind", ["constant", "symbolic", "controlled"])
def test_phase_powers_beyond_float_range_round_trip(
    tmp_path: Path, kind: str, sign: int
) -> None:
    exponent = sign * ((1 << 1024) + 1)
    power = str(exponent) if sign > 0 else f"int[1026]({exponent})"
    symbolic = kind != "constant"
    controlled = kind == "controlled"
    declaration = "input float[64] theta; " if symbolic else ""
    angle = "theta" if symbolic else "pi/2"
    control, operand = ("negctrl @ ", " q") if controlled else ("", "")
    path = tmp_path / "wide_integer_phase_power.qasm"
    path.write_text(
        f"OPENQASM 3.0; {declaration}qubit q; "
        f"pow({power}) @ {control}gphase({angle}){operand};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")

    # The low bit determines the wrapped quarter-turn. When binding a tiny
    # angle the high bit gives a finite scale even though the power is too wide.
    expected = exp(sign * 2.0**-50 * 1j) if symbolic else sign * 1j
    matrix = np.diag([expected, 1 if controlled else expected])
    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": ulp(0.0)}) if symbolic else circuit
        assert Operator(bound).data == pytest.approx(
            matrix, rel=0, abs=1e-30 if symbolic else 1e-15
        )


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


@pytest.mark.parametrize("division_first", [False, True])
@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize("factor", [10**20, 10**20 + 16384])
def test_oversized_literal_product_keeps_its_place_in_a_phase_chain(
    tmp_path: Path, division_first: bool, wired: bool, factor: int
) -> None:
    from fractions import Fraction

    theta = float.fromhex("0x0.0000000000003p-1022")
    product = _DeferredPhaseProduct(float(factor))
    division = _DeferredPhaseDivision(2)
    if division_first:
        expression = f"(theta / 2) * {factor}"
        rounded = (theta / 2) * float(factor)
        operations = (division, product)
    else:
        expression = f"(theta * {factor}) / 2"
        rounded = (theta * float(factor)) / 2
        operations = (product, division)
    control, operand = ("negctrl @ ", " q") if wired else ("", "")
    path = tmp_path / "oversized_phase_chain.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; "
        f"pow(1e300) @ {control}gphase({expression}){operand};",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    scalar = exp(1j * float(Fraction(rounded) * int(1e300)))
    expected = np.diag([scalar, 1 if wired else scalar])

    for circuit in (loaded, _load_qasm_circuit(path)):
        (instruction,) = circuit.data
        assert instruction.operation.operations == operations
        bound = circuit.assign_parameters({"theta": theta})
        assert Operator(bound).data == pytest.approx(expected, rel=0, abs=5e-16)


@pytest.mark.parametrize("factor", [10**20 - 1, 10**20 + 1])
def test_oversized_phase_chain_does_not_round_an_inexact_integer_literal(
    tmp_path: Path, factor: int
) -> None:
    path = tmp_path / "inexact_phase_chain.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit q; "
        f"ctrl @ gphase((theta / 2) * {factor}) q;",
        encoding="utf-8",
    )

    with pytest.raises(typer.BadParameter):
        _load_qasm_circuit(path)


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


@pytest.mark.parametrize(
    ("inner", "outer", "argument", "theta", "selected", "angle"),
    [
        ("ctrl", "ctrl", "a * 0.1", 0.5, 3, 0.05),
        ("negctrl", "negctrl", "a / 3", 0.5, 0, 0.5 / 3),
        ("ctrl", "ctrl", "a * 1e20", 5e-21, 3, 0.5),
    ],
)
def test_outer_control_preserves_a_deferred_wired_phase_inside_a_gate(
    tmp_path: Path,
    inner: str,
    outer: str,
    argument: str,
    theta: float,
    selected: int,
    angle: float,
) -> None:
    path = tmp_path / "nested_controlled_phase.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit[2] q; "
        f"gate g(a) t {{ {inner} @ gphase({argument}) t; }} "
        f"{outer} @ g(theta) q[0], q[1];",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    expected = np.eye(4, dtype=complex)
    expected[selected, selected] = exp(1j * angle)

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": theta})
        assert Operator(bound).data == pytest.approx(expected, rel=0, abs=5e-16)


@pytest.mark.parametrize(
    ("width", "outer", "inner", "expression", "value", "selected", "angle"),
    [
        (4, "ctrl(3)", "ctrl", "a * 0.5", "2e-16", 15, 1e-16),
        (4, "negctrl(3)", "ctrl", "a * 0.5", "-2e-16", 8, -1e-16),
        (5, "ctrl(2) @ negctrl(2)", "negctrl", "a / 2", "2e-16", 3, 1e-16),
        (6, "ctrl(5)", "ctrl", "a * 0.5", "2e-16", 63, 1e-16),
        (6, "negctrl(5)", "negctrl", "a * 0.5", "2e-16", 0, 1e-16),
    ],
)
def test_outer_controls_preserve_a_bound_tiny_phase_inside_a_gate(
    tmp_path: Path,
    width: int,
    outer: str,
    inner: str,
    expression: str,
    value: str,
    selected: int,
    angle: float,
) -> None:
    from quport.compiler import compile_distributed
    from quport.config import MultiQPUConfig

    operands = ", ".join(f"q[{wire}]" for wire in range(width))
    path = tmp_path / "bound_nested_control.qasm"
    path.write_text(
        f"OPENQASM 3.1; qubit[{width}] q; "
        f"gate g(a) t {{ {inner} @ gphase({expression}) t; }} "
        f"{outer} @ g({value}) {operands};",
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
        compiled = compile_distributed(circuit, config, seed=0).physical_circuit
        for candidate in (circuit, compiled):
            np.testing.assert_allclose(
                Operator(candidate).data, expected, atol=2e-30, rtol=0
            )


def test_nested_controlled_phase_uses_authored_operand_order(tmp_path: Path) -> None:
    path = tmp_path / "permuted_nested_controls.qasm"
    path.write_text(
        "OPENQASM 3.1; input float[64] theta; qubit[4] q; "
        "gate inner(a) x,y { negctrl @ ctrl @ gphase(a * 0.1) y,x; } "
        "gate g(a) x,y { inner(a) x,y; } "
        "ctrl @ negctrl @ g(theta) q[3],q[1],q[0],q[2];",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    expected = np.eye(16, dtype=complex)
    # The closed controls are q[3] and q[0]. Both other bits must be zero.
    expected[9, 9] = exp(0.05j)

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": 0.5})
        assert Operator(bound).data == pytest.approx(expected, rel=0, abs=3e-15)


@pytest.mark.parametrize("inverse", [False, True])
def test_controlled_composite_keeps_the_order_of_a_wired_phase_and_x(
    tmp_path: Path, inverse: bool
) -> None:
    path = tmp_path / "control_phase_and_x.qasm"
    modifier = "inv @ " if inverse else ""
    path.write_text(
        'OPENQASM 3.1; include "stdgates.inc"; input float[64] theta; qubit[2] q; '
        "gate g(a) t { ctrl @ gphase(a * 0.1) t; x t; } "
        f"ctrl @ {modifier}g(theta) q[0], q[1];",
        encoding="utf-8",
    )
    loaded = _load_qasm_circuit(path)
    path.write_text(qasm3_text(loaded), encoding="utf-8")
    expected = np.diag([1, 0, 1, 0]).astype(complex)
    expected[3, 1] = exp(-0.05j) if inverse else 1
    expected[1, 3] = 1 if inverse else exp(0.05j)

    for circuit in (loaded, _load_qasm_circuit(path)):
        bound = circuit.assign_parameters({"theta": 0.5})
        assert Operator(bound).data == pytest.approx(expected, rel=0, abs=5e-16)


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
